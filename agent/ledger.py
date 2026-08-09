"""Ledger loading, FX, auditor adjustments, metric computation."""
from __future__ import annotations

import csv
import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from agent.categories import (
    CAPEX,
    CONSULTING,
    FINANCING,
    INSURANCE,
    INTEREST,
    OPEX,
    OTHER,
    PAYROLL,
    RENT,
    REVENUE,
    TAX,
    UTILITIES,
    classify_row,
)
from agent.documents import TXN_ID_RE, is_interim_auditor_text, party_match

_EUR_FX_WARNED: set[str] = set()

# Shared with pipeline.py — auditor CP substring used to bind reclass rows to ledger txns.
RECLASS_CP_PREFIX_LEN = 15

# Plausible EURUSD band — reject same-day mixed-currency noise (not FX settlements).
_EURUSD_MIN = 0.70
_EURUSD_MAX = 1.50
_FX_PAIR_TOL = 0.01  # 1% agreement across inferred pairs


def reset_run_fx_warnings() -> None:
    _EUR_FX_WARNED.clear()


def eur_1to1_warning_count() -> int:
    return len(_EUR_FX_WARNED)


def eur_1to1_accounts() -> list[str]:
    return sorted(_EUR_FX_WARNED)


def counterparty_prefix_match(auditor_cp: str, ledger_cp: str) -> bool:
    needle = (auditor_cp or "").lower()[:RECLASS_CP_PREFIX_LEN]
    return bool(needle) and needle in (ledger_cp or "").lower()


@dataclass
class Txn:
    txn_id: str
    date: str
    account_id: str
    counterparty: str
    description: str
    amount: float  # signed original
    currency: str
    amount_usd: float = 0.0
    category: str = OTHER
    excluded: bool = False
    related: bool = False


@dataclass
class AuditorAdjustments:
    reclass: dict[str, str] = field(default_factory=dict)  # txn_id or key -> new category
    reclass_by_cp_amt: list[tuple[str, float, str, str]] = field(default_factory=list)
    # (counterparty_substr, amount, from_cat, to_cat)
    exclude_txns: set[str] = field(default_factory=set)
    add_expenses: list[tuple[str, float, str]] = field(default_factory=list)
    # (label, amount_usd, category)
    fx_rates: list[tuple[str, float]] = field(default_factory=list)  # (counterparty, usd_per_eur_or_rate)
    fx_pairs: list[tuple[float, float]] = field(default_factory=list)  # (eur_amount, usd_amount)
    considered_kept: set[str] = field(default_factory=set)  # txn ids where original kept


def load_ledger(path: Path) -> list[dict]:
    rows = []
    with path.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if not r.get("txn_id") or not r.get("amount"):
                continue
            rows.append(r)
    return rows


def parse_auditor_adjustments(text: str) -> AuditorAdjustments:
    adj = AuditorAdjustments()
    if not text:
        return adj

    interim = is_interim_auditor_text(text)

    for m in re.finditer(
        rf"Операция\s+({TXN_ID_RE.pattern}).{{0,200}}?(?:исключена из ковенантного периода|относится к услугам, оказанным в период с 20\d{{2}})",
        text,
        re.S | re.I,
    ):
        adj.exclude_txns.add(m.group(1))

    for m in re.finditer(
        rf"Операция\s+({TXN_ID_RE.pattern}),?\s+датированная.{{0,80}}?исключена из ковенантного периода",
        text,
        re.S | re.I,
    ):
        adj.exclude_txns.add(m.group(1))

    # EN exclusion variants
    for m in re.finditer(
        rf"(?:Transaction|Txn)\s+({TXN_ID_RE.pattern}).{{0,160}}?(?:excluded from (?:the )?covenant period|outside the covenant period)",
        text,
        re.S | re.I,
    ):
        adj.exclude_txns.add(m.group(1))

    if interim:
        return adj

    for m in re.finditer(
        rf"Операция\s+({TXN_ID_RE.pattern}),?\s+первоначально учтённ\w*\s+как\s+([^($,\n]+?)(?:\s*\([^)]*\))?,?\s+переклассифицирована для целей соблюдения ковенантов как\s+([^.]+)\.",
        text,
        re.I,
    ):
        tid, _src, dst = m.group(1), m.group(2).strip(), m.group(3).strip()
        adj.reclass[tid] = _norm_cat(dst)

    # RU paraphrases: переквалифицирована / реклассифицирована; учтена / отражена
    for m in re.finditer(
        rf"Операция\s+({TXN_ID_RE.pattern}).{{0,240}}?"
        rf"первоначально\s+(?:учтённ\w*|отраж[её]нн\w*|записанн\w*|класс\w*)\s+как\s+([^($,\n]+?)"
        rf"(?:\s*\([^)]*\))?,?\s+"
        rf"(?:переклассифицирована|переквалифицирована|реклассифицирована)"
        rf"(?:\s+для целей соблюдения ковенантов)?\s+как\s+([^.]+)\.",
        text,
        re.S | re.I,
    ):
        tid, _src, dst = m.group(1), m.group(2).strip(), m.group(3).strip()
        if tid not in adj.reclass:
            adj.reclass[tid] = _norm_cat(dst)

    for m in re.finditer(
        rf"(?:Transaction|Txn)\s+({TXN_ID_RE.pattern}).{{0,240}}?"
        rf"originally\s+(?:recorded|booked|classified|recognised|recognized)\s+as\s+([^.;]+?)"
        rf".{{0,60}}?reclassified(?:\s+for covenant purposes)?\s+as\s+([^.]+)\.",
        text,
        re.S | re.I,
    ):
        tid, _src, dst = m.group(1), m.group(2).strip(), m.group(3).strip()
        if tid not in adj.reclass:
            adj.reclass[tid] = _norm_cat(dst)

    for m in re.finditer(
        r"Сумма в размере \$([\d,]+(?:\.\d{2})?), выплаченная контрагенту ([^,]+), первоначально учтённ\w* как ([^,]+), переклассифицирована для целей соблюдения ковенантов как ([^.]+)\.",
        text,
        re.I,
    ):
        amt = float(m.group(1).replace(",", ""))
        cp = m.group(2).strip()
        src = _norm_cat(m.group(3))
        dst = _norm_cat(m.group(4))
        adj.reclass_by_cp_amt.append((cp, amt, src, dst))

    for m in re.finditer(
        r"Сумма\s+(?:в размере|составляет(?:\s+около)?)\s+\$([\d,]+(?:\.\d{2})?)"
        r",?\s+(?:выплаченн\w*\s+(?:контрагенту|в пользу)|в пользу)\s+([^,]+)"
        r",?\s+первоначально\s+(?:учтённ\w*|отраж[её]нн\w*|записанн\w*)\s+как\s+([^,]+)"
        r",?\s+(?:переклассифицирована|переквалифицирована|реклассифицирована)"
        r"(?:\s+для целей соблюдения ковенантов)?\s+как\s+([^.]+)\.",
        text,
        re.I,
    ):
        amt = float(m.group(1).replace(",", ""))
        cp = m.group(2).strip()
        src = _norm_cat(m.group(3))
        dst = _norm_cat(m.group(4))
        key = (cp, amt, src, dst)
        if key not in adj.reclass_by_cp_amt:
            adj.reclass_by_cp_amt.append(key)

    for m in re.finditer(
        r"(?:Amount|Sum)(?:\s+of|\s+in the amount of)?\s+\$([\d,]+(?:\.\d{2})?)"
        r".{0,50}?(?:paid to|in favour of|in favor of)\s+([^,]+)"
        r".{0,80}?originally\s+(?:recorded|booked|classified)\s+as\s+([^,]+)"
        r".{0,80}?reclassified(?:\s+for covenant purposes)?\s+as\s+([^.]+)\.",
        text,
        re.I | re.S,
    ):
        amt = float(m.group(1).replace(",", ""))
        cp = m.group(2).strip()
        src = _norm_cat(m.group(3))
        dst = _norm_cat(m.group(4))
        key = (cp, amt, src, dst)
        if key not in adj.reclass_by_cp_amt:
            adj.reclass_by_cp_amt.append(key)

    for m in re.finditer(
        rf"Операция\s+({TXN_ID_RE.pattern}).{{0,300}}?первоначальная классификация\s*\(([^)]+)\)\s*сохраняется",
        text,
        re.S | re.I,
    ):
        adj.considered_kept.add(m.group(1))
        adj.reclass.pop(m.group(1), None)

    for m in re.finditer(
        r"совокупное обязательство по программе выходных пособий в размере \$([\d,]+(?:\.\d{2})?)",
        text,
        re.I,
    ):
        adj.add_expenses.append(("severance_program", -float(m.group(1).replace(",", "")), PAYROLL))

    for m in re.finditer(
        rf"Операция\s+({TXN_ID_RE.pattern})(?:\s*\(([^)]+)\))?.{{0,160}}?не отражена в выгрузке реестра;\s*фактическая сумма операции составляет \$([\d,]+(?:\.\d{{2}})?)\s*\((расход|приход)\)",
        text,
        re.S | re.I,
    ):
        tid = m.group(1)
        counterparty = (m.group(2) or "").lower()
        amt = float(m.group(3).replace(",", ""))
        sign = -1 if "расход" in m.group(4).lower() else 1
        snippet = m.group(0).lower()
        cat = _offledger_cat(snippet, counterparty)
        adj.add_expenses.append((tid, sign * amt, cat))

    for m in re.finditer(
        rf"Операция\s+({TXN_ID_RE.pattern})(?:\s*\(([^)]+)\))?.{{0,200}}?"
        rf"(?:не отражена в выгрузке реестра|отсутствует в выгрузке(?: реестра)?|"
        rf"not reflected in the (?:ledger )?extract)"
        rf".{{0,100}}?"
        rf"(?:фактическая сумма(?: операции)?|сумма(?: операции)?)\s+"
        rf"(?:составляет(?:\s+около)?|в размере)\s+\$([\d,]+(?:\.\d{{2}})?)"
        rf"\s*\((расход|приход|expense|income|outflow|inflow)\)",
        text,
        re.S | re.I,
    ):
        tid = m.group(1)
        if any(label == tid for label, _a, _c in adj.add_expenses):
            continue
        counterparty = (m.group(2) or "").lower()
        amt = float(m.group(3).replace(",", ""))
        kind = m.group(4).lower()
        sign = -1 if kind in {"расход", "expense", "outflow"} else 1
        snippet = m.group(0).lower()
        adj.add_expenses.append((tid, sign * amt, _offledger_cat(snippet, counterparty)))

    for m in re.finditer(
        rf"(?:Transaction|Txn)\s+({TXN_ID_RE.pattern})(?:\s*\(([^)]+)\))?.{{0,200}}?"
        rf"(?:not reflected|missing from)\s+(?:the\s+)?(?:ledger|register)\s+extract"
        rf".{{0,100}}?(?:actual\s+)?(?:amount|sum)\s+(?:is|of|equals|totalling)\s+"
        rf"\$([\d,]+(?:\.\d{{2}})?)\s*\((expense|income|outflow|inflow)\)",
        text,
        re.S | re.I,
    ):
        tid = m.group(1)
        if any(label == tid for label, _a, _c in adj.add_expenses):
            continue
        counterparty = (m.group(2) or "").lower()
        amt = float(m.group(3).replace(",", ""))
        kind = m.group(4).lower()
        sign = -1 if kind in {"expense", "outflow"} else 1
        snippet = m.group(0).lower()
        adj.add_expenses.append((tid, sign * amt, _offledger_cat(snippet, counterparty)))

    for m in re.finditer(
        r"счёт на сумму\s+([\d,]+\.\d{2})\s*EUR\s+урегулирован платежом в долларах США в размере \$([\d,]+\.\d{2})",
        text,
        re.I,
    ):
        eur = float(m.group(1).replace(",", ""))
        usd = float(m.group(2).replace(",", ""))
        adj.fx_pairs.append((eur, usd))

    # EN FX disclosure
    for m in re.finditer(
        r"([\d,]+\.\d{2})\s*EUR\s+(?:settled|paid|converted).*?\$([\d,]+\.\d{2})",
        text,
        re.I | re.S,
    ):
        eur = float(m.group(1).replace(",", ""))
        usd = float(m.group(2).replace(",", ""))
        if (eur, usd) not in adj.fx_pairs:
            adj.fx_pairs.append((eur, usd))

    # 1 EUR = $1.14 / 1 EUR = 1.14 USD (auditor covenant FX table)
    for m in re.finditer(
        r"1\s*EUR\s*=\s*\$?\s*([\d]+(?:[.,]\d+)?)\s*(?:USD)?",
        text,
        re.I,
    ):
        raw = m.group(1).replace(",", ".")
        try:
            rate = float(raw)
        except ValueError:
            continue
        if _EURUSD_MIN <= rate <= _EURUSD_MAX:
            adj.fx_rates.append(("", rate))

    # EUR/USD = 1.16 · USD per EUR 1.16 · курс 1.16 · exchange rate
    for m in re.finditer(
        r"(?:EUR\s*/\s*USD|EURUSD|USD\s+per\s+EUR|EUR\s+per\s+USD|"
        r"курс(?:\s+обмена)?(?:\s+EUR)?(?:\s*/\s*USD)?|"
        r"обменн\w*\s+курс|exchange\s+rate(?:\s+of)?(?:\s+EUR(?:\s*/\s*USD)?)?)"
        r"\s*(?:=|:|is|of|составляет)?\s*"
        r"([\d]+(?:[.,]\d+)?)",
        text,
        re.I,
    ):
        raw = m.group(1).replace(",", ".")
        try:
            rate = float(raw)
        except ValueError:
            continue
        head = m.group(0).lower()
        # EUR per USD would be the inverse; skip if clearly inverted without a pair
        if "eur per usd" in head and rate > 0:
            rate = 1.0 / rate
        if _EURUSD_MIN <= rate <= _EURUSD_MAX:
            adj.fx_rates.append(("", rate))

    # Settlement pair: 72,146.75 EUR … $83,690.23 (broader than the invoice template)
    for m in re.finditer(
        r"([\d][\d\s,]*(?:\.\d{2})?)\s*EUR.{0,80}?\$\s*([\d][\d\s,]*(?:\.\d{2})?)",
        text,
        re.I | re.S,
    ):
        eur = parse_money_loose(m.group(1))
        usd = parse_money_loose(m.group(2))
        if eur and usd and _plausible_eurusd(usd / eur):
            pair = (eur, usd)
            if pair not in adj.fx_pairs:
                adj.fx_pairs.append(pair)

    seen_exp: set[tuple] = set()
    uniq = []
    for label, amount, cat in adj.add_expenses:
        key = (label, round(float(amount), 2), cat)
        if key in seen_exp:
            continue
        seen_exp.add(key)
        uniq.append((label, amount, cat))
    adj.add_expenses = uniq

    if not interim and _mentions_reclass(text) and not adj.reclass and not adj.reclass_by_cp_amt:
        warnings.warn(
            "Auditor/treasury text discusses reclassification but no adjustment was parsed "
            "(paraphrase not matched) — not applying a silent no-op",
            stacklevel=2,
        )
    return adj


def _offledger_cat(snippet: str, counterparty: str) -> str:
    blob = (snippet + " " + counterparty).lower()
    if any(w in blob for w in ["personnel", "payroll", "персонал", "труд", "зарплат", "severance"]):
        return PAYROLL
    if any(w in blob for w in ["tax", "revenue committee", "налог", "фнс", "state revenue"]):
        return TAX
    if any(w in blob for w in ["utility", "electric", "коммунал"]):
        return UTILITIES
    return OTHER


def _mentions_reclass(text: str) -> bool:
    low = (text or "").lower()
    if re.search(r"переклассификац\w*\s+за\s+ковенантн\w*\s+период\s+не\s+требов", low):
        return False
    if re.search(r"no reclassifications?\s+(?:were\s+)?(?:required|needed)", low):
        return False
    if "переклассификаций за ковенантный период не требовалось" in low:
        return False
    return bool(re.search(r"перекласс|переквалиф|рекласс|reclassif", low))


def _norm_cat(raw: str) -> str:
    r = raw.strip().strip("«»\"'").lower()
    mapping = [
        (REVENUE, ["выручк", "revenue"]),
        (CAPEX, ["капитальн", "capex", "capital"]),
        (OPEX, ["операционн", "operating"]),
        (RENT, ["арендн", "rent", "lease"]),
        (PAYROLL, ["оплату труда", "оплата труда", "персонал", "payroll"]),
        (UTILITIES, ["коммунальн", "utilit"]),
        (TAX, ["налог", "tax"]),
        (INSURANCE, ["страхов", "insurance"]),
        (INTEREST, ["процентн", "interest"]),
        (CONSULTING, ["консультац", "advisory", "consult"]),
        (FINANCING, ["финансирован", "financ"]),
    ]
    for cat, keys in mapping:
        if any(k in r for k in keys):
            return cat
    return raw.strip()


def parse_money_loose(raw: str) -> Optional[float]:
    if raw is None:
        return None
    s = str(raw).replace("\u00a0", " ").replace(" ", "").replace(",", "")
    try:
        return float(s)
    except ValueError:
        return None


def _plausible_eurusd(rate: float) -> bool:
    return _EURUSD_MIN <= rate <= _EURUSD_MAX


def resolve_fx_rate(adj: AuditorAdjustments) -> tuple[float, bool]:
    """Return (usd_per_eur, documented). Never silently invent a market rate."""
    if adj.fx_pairs:
        eur, usd = adj.fx_pairs[0]
        if eur:
            return usd / eur, True
    if adj.fx_rates:
        return adj.fx_rates[0][1], True
    return 1.0, False


def infer_fx_from_ledger(rows: list[dict], account_id: str) -> Optional[float]:
    """Infer EURUSD from same-day / same-counterparty EUR vs USD pairs.

    Applied only when ≥2 pairs agree within 1% and each ratio is in a
    plausible EURUSD band. Public set has no such cluster — 1:1 stays.
    """
    acc_rows = [r for r in rows if r.get("account_id") == account_id and r.get("amount")]
    rates: list[float] = []
    seen_pairs: set[tuple] = set()

    def consider(eur_amt: float, usd_amt: float, *, date: str, cp: str) -> None:
        if eur_amt <= 0 or usd_amt <= 0:
            return
        key = (round(eur_amt, 2), round(usd_amt, 2), date, cp)
        if key in seen_pairs:
            return
        rate = usd_amt / eur_amt
        if _plausible_eurusd(rate):
            seen_pairs.add(key)
            rates.append(rate)

    # Same day + same counterparty
    by_day_cp: dict[tuple[str, str], list[dict]] = {}
    by_day: dict[str, list[dict]] = {}
    by_cp: dict[str, list[dict]] = {}
    for r in acc_rows:
        by_day_cp.setdefault((r.get("date") or "", (r.get("counterparty") or "").lower()), []).append(r)
        by_day.setdefault(r.get("date") or "", []).append(r)
        by_cp.setdefault((r.get("counterparty") or "").lower(), []).append(r)

    def harvest(groups: dict) -> None:
        for gkey, vs in groups.items():
            eurs = [v for v in vs if v.get("currency") == "EUR"]
            usds = [v for v in vs if v.get("currency") == "USD"]
            if len(eurs) == 1 and len(usds) == 1:
                date = eurs[0].get("date") or ""
                cp = (eurs[0].get("counterparty") or "").lower()
                consider(
                    abs(float(eurs[0]["amount"])),
                    abs(float(usds[0]["amount"])),
                    date=date,
                    cp=cp,
                )

    harvest(by_day_cp)
    if len(rates) < 2:
        harvest(by_cp)
    if len(rates) < 2:
        harvest(by_day)

    if len(rates) < 2:
        return None
    rates.sort()
    # Require a cluster of 2+ within 1% of each other (not just any 2 globally)
    for i, a in enumerate(rates):
        cluster = [a]
        for b in rates[i + 1 :]:
            if abs(b - a) / a <= _FX_PAIR_TOL:
                cluster.append(b)
        if len(cluster) >= 2:
            return sum(cluster) / len(cluster)
    return None


def build_txns(
    rows: list[dict],
    account_id: str,
    related_parties: list[str],
    adj: AuditorAdjustments,
    *,
    year_end: str = "2025-12-31",
    default_eur_usd: Optional[float] = None,
) -> list[Txn]:
    documented_fx = False
    inferred_fx: Optional[float] = None
    if adj.fx_pairs or adj.fx_rates:
        fx, documented_fx = resolve_fx_rate(adj)
    elif default_eur_usd is not None:
        fx = default_eur_usd
        documented_fx = False
        warnings.warn(
            f"Using caller-supplied EUR/USD={fx} without auditor FX disclosure "
            f"for account {account_id}",
            stacklevel=2,
        )
    else:
        inferred_fx = infer_fx_from_ledger(rows, account_id)
        if inferred_fx is not None:
            fx = inferred_fx
            warnings.warn(
                f"Account {account_id}: inferred EUR/USD={fx:.6f} from ≥2 matching "
                f"same-day/same-counterparty ledger pairs (within 1%). "
                f"Not a documented auditor rate.",
                stacklevel=2,
            )
        else:
            fx = 1.0

    eur_rows = [r for r in rows if r["account_id"] == account_id and r.get("currency") == "EUR"]
    if (
        eur_rows
        and not documented_fx
        and inferred_fx is None
        and default_eur_usd is None
        and account_id not in _EUR_FX_WARNED
    ):
        _EUR_FX_WARNED.add(account_id)
        warnings.warn(
            f"EUR 1:1 FALLBACK — account {account_id}: {len(eur_rows)} EUR row(s), "
            f"no auditor FX pair/rate and no high-confidence ledger inference "
            f"(need ≥2 same-day/same-CP pairs agreeing within 1% in band "
            f"{_EURUSD_MIN}-{_EURUSD_MAX}). Treating EUR as USD 1:1 "
            f"(not inventing 1.15). Accounts this run: see run summary.",
            stacklevel=2,
        )

    txns: list[Txn] = []
    for r in rows:
        if r["account_id"] != account_id:
            continue
        amt = float(r["amount"])
        cur = r["currency"]
        amount_usd = amt * fx if cur == "EUR" else amt
        # match fx pair by absolute eur amount
        if cur == "EUR" and adj.fx_pairs:
            for eur, usd in adj.fx_pairs:
                if abs(abs(amt) - eur) < 0.02:
                    amount_usd = usd if amt > 0 else -usd
                    break

        cat = classify_row(r["description"], amt)
        tid = r["txn_id"]
        if tid in adj.reclass:
            cat = adj.reclass[tid]
        for cp, a, _src, dst in adj.reclass_by_cp_amt:
            # Auditor amounts are in USD — match converted USD or raw when already USD
            if not counterparty_prefix_match(cp, r["counterparty"]):
                continue
            if abs(abs(amount_usd) - a) < 0.02 or abs(abs(amt) - a) < 0.02:
                cat = dst
            elif cur == "EUR" and fx and abs(abs(amt) * fx - a) < 0.05:
                cat = dst

        t = Txn(
            txn_id=tid,
            date=r["date"],
            account_id=account_id,
            counterparty=r["counterparty"],
            description=r["description"],
            amount=amt,
            currency=cur,
            amount_usd=amount_usd,
            category=cat,
            excluded=tid in adj.exclude_txns,
            related=party_match(r["counterparty"], related_parties),
        )
        txns.append(t)

    # synthetic off-ledger
    for label, amount, cat in adj.add_expenses:
        txns.append(
            Txn(
                txn_id=label if label.startswith("TXN-") else f"OFF-{label}",
                date=year_end,
                account_id=account_id,
                counterparty="OFF-LEDGER",
                description=label,
                amount=amount,
                currency="USD",
                amount_usd=amount,
                category=cat if cat != OTHER else classify_row(label, amount),
                excluded=False,
                related=False,
            )
        )
    return txns


def sum_cat(txns: list[Txn], category: str, expenses: bool | None = None) -> float:
    total = 0.0
    for t in txns:
        if t.excluded:
            continue
        if t.category != category:
            continue
        if expenses is True and t.amount_usd >= 0:
            continue
        if expenses is False and t.amount_usd <= 0:
            continue
        total += abs(t.amount_usd) if expenses else t.amount_usd
    return total


def sum_net_expense(txns: list[Txn], category: str) -> float:
    """Net expense outflow for a category (credits reduce the total)."""
    total = 0.0
    for t in txns:
        if t.excluded or t.category != category:
            continue
        if t.amount_usd < 0:
            total += abs(t.amount_usd)
        elif t.amount_usd > 0:
            total -= abs(t.amount_usd)
    return max(total, 0.0)


def covenant_opex(txns: list[Txn]) -> float:
    """Operating expenses for covenant EBITDA / capital-intensity denominators."""
    return sum_net_expense(txns, OPEX)


def covenant_rent(txns: list[Txn]) -> float:
    return sum_net_expense(txns, RENT)


def sum_related_payments(txns: list[Txn]) -> tuple[float, list[Txn]]:
    items = []
    total = 0.0
    for t in txns:
        if t.excluded or not t.related:
            continue
        if t.amount_usd >= 0:
            continue
        total += abs(t.amount_usd)
        items.append(t)
    return total, items


def ebitda(txns: list[Txn]) -> float:
    rev = sum(t.amount_usd for t in txns if not t.excluded and t.category == REVENUE and t.amount_usd > 0)
    opex = covenant_opex(txns)
    return rev - opex
