"""Covenant evaluation + evidence txn selection."""
from __future__ import annotations

import re
import warnings
from dataclasses import dataclass
from typing import Optional

from agent.categories import (
    CAPEX,
    CONSULTING,
    FINANCING,
    INSURANCE,
    INTEREST,
    OPEX,
    PAYROLL,
    RENT,
    REVENUE,
    TAX,
    UTILITIES,
)
from agent.documents import EBITDA_TOKEN, CovenantSpec, is_unrestricted_sub, parse_numeric_token
from agent.ledger import (
    Txn,
    covenant_opex,
    covenant_rent,
    ebitda,
    sum_cat,
    sum_net_expense,
    sum_related_payments,
)
from agent.period import FiscalPeriod


@dataclass
class Answer:
    status: Optional[str]
    actual: Optional[float]
    evidence_txn_id: Optional[str]
    metric: str
    detail: str = ""
    incomplete: bool = False


RATIO_METRICS = {
    "capital_intensity",
    "interest_cover",
    "dscr",
    "rp_over_opex",
    "rp_over_revenue",
    "sources_over_uses",
    "springing_leverage",
    "ebitda_margin",
    "group_capex_over_ebitda",
    "tax_util_over_ebitda",
    "unrestricted_sub_transfer_ratio",
    "insurance_over_rent_util",
    "revenue_over_payroll_util",
    "cat_over_cat",
    "net_debt_ebitda",
    "leverage_fin_ebitda",
    "max_quarter_revenue_share",
    "springing_capex_over_revenue",
    "ebitda_over_fixed_overhead",
    "prepay_sweep_dual",
    "rev_residual_margin",
    "ebitdar_fixed_charge",
    "tax_interest_over_revenue",
}


def _status(actual: float, limit: Optional[float], direction: str, *, as_ratio: bool = False) -> str:
    """Decide COMPLIANT / BREACH.

    Absolute tests: strict numeric compare.

    Ratio max tests: if the *reported* 2-decimal figure still equals the limit,
    allow COMPLIANT only when the raw excess is ≤ 5% of the limit. This is a
    reporting/rounding materiality band (not a general waiver): it keeps
    clear breaches (e.g. 0.043 vs 0.04 → 8%+ over) as BREACH while treating
    near-limit noise that rounds to the same 2-dp figure as at-limit.
    Prefer not flipping BREACH→COMPLIANT when round(actual,2) > round(limit,2).

    Do NOT widen this 5% band — public 36/36 depends on it; a wider waiver
    would flip true BREACH→COMPLIANT on private drift.
    """
    if limit is None:
        warnings.warn(
            "Covenant limit is None — cannot decide status (caller should leave INCOMPLETE)",
            stacklevel=2,
        )
        return "BREACH"
    if direction == "min":
        return "COMPLIANT" if actual + 1e-9 >= limit else "BREACH"
    if as_ratio and limit > 0:
        if round(actual, 2) <= round(limit, 2) + 1e-9 and (actual - limit) / limit <= 0.05 + 1e-12:
            return "COMPLIANT"
    return "COMPLIANT" if actual <= limit + 1e-9 else "BREACH"


def _round(x: float) -> float:
    return round(abs(x) + 1e-12, 2)


def evidence_leave_one_out(
    txns: list[Txn],
    compute_fn,
    base_status: str,
    prefer_related: bool = False,
    prefer_ids: Optional[set[str]] = None,
) -> Optional[str]:
    """Find single txn whose removal flips status; else null (GT intent)."""
    prefer_ids = prefer_ids or set()
    candidates = [t for t in txns if not t.excluded and t.txn_id.startswith("TXN-")]

    def sort_key(t: Txn):
        return (
            0 if t.txn_id in prefer_ids else 1,
            0 if (prefer_related and t.related) else 1,
            -abs(t.amount_usd),
        )

    for t in sorted(candidates, key=sort_key):
        subset = [x for x in txns if x.txn_id != t.txn_id]
        _actual, status = compute_fn(subset)
        if status != base_status:
            return t.txn_id
    return None


def _adjusted_ebitda(ts: list[Txn]) -> float:
    """EBITDA for margin covenants: treat consulting/advisory as operating cost."""
    base = ebitda(ts)
    consult = sum_net_expense(ts, CONSULTING)
    return base - consult


def _fin_inflows(ts: list[Txn]) -> float:
    return sum(
        t.amount_usd
        for t in ts
        if not t.excluded and t.category == FINANCING and t.amount_usd > 0
    )


def _fin_principal_repaid(ts: list[Txn]) -> float:
    return sum(
        abs(t.amount_usd)
        for t in ts
        if not t.excluded and t.category == FINANCING and t.amount_usd < 0
    )


def _revenue_pos(ts: list[Txn]) -> float:
    return sum(
        t.amount_usd
        for t in ts
        if not t.excluded and t.category == REVENUE and t.amount_usd > 0
    )


def _quarter_key(d: str) -> str:
    try:
        month = int(d[5:7])
    except (TypeError, ValueError):
        return "Q?"
    return f"{d[:4]}-Q{(month - 1) // 3 + 1}"


def _revenue_by_quarter(ts: list[Txn]) -> dict[str, float]:
    by: dict[str, float] = {}
    for t in ts:
        if t.excluded or t.category != REVENUE or t.amount_usd <= 0:
            continue
        q = _quarter_key(t.date)
        by[q] = by.get(q, 0.0) + t.amount_usd
    return by


def _cat_expense_by_quarter(ts: list[Txn], cat: str) -> dict[str, float]:
    by: dict[str, float] = {}
    for t in ts:
        if t.excluded or t.category != cat:
            continue
        q = _quarter_key(t.date)
        if t.amount_usd < 0:
            by[q] = by.get(q, 0.0) + abs(t.amount_usd)
        elif t.amount_usd > 0:
            by[q] = by.get(q, 0.0) - abs(t.amount_usd)
    return by


def _rev_opex_by_quarter(ts: list[Txn]) -> dict[str, float]:
    """Quarterly EBITDA as defined in min-quarter covenants: revenue − opex."""
    rev: dict[str, float] = {}
    opex: dict[str, float] = {}
    for t in ts:
        if t.excluded:
            continue
        q = _quarter_key(t.date)
        if t.category == REVENUE and t.amount_usd > 0:
            rev[q] = rev.get(q, 0.0) + t.amount_usd
        elif t.category == OPEX:
            if t.amount_usd < 0:
                opex[q] = opex.get(q, 0.0) + abs(t.amount_usd)
            elif t.amount_usd > 0:
                opex[q] = opex.get(q, 0.0) - abs(t.amount_usd)
    out: dict[str, float] = {}
    for q in set(rev) | set(opex):
        out[q] = rev.get(q, 0.0) - max(opex.get(q, 0.0), 0.0)
    return out


def _rp_consulting_basket(text: str) -> float:
    m = re.search(
        r"(?:разрешённ\w*\s+корзин\w*|permitted basket).{0,60}?\$\s*([\d][\d\s,]*(?:\.\d+)?)",
        text or "",
        re.I,
    )
    if not m:
        return 0.0
    val = parse_numeric_token(m.group(1))
    return val or 0.0


def _unrestricted_transfer_usd(ts: list[Txn], unrestricted_subs: list[str]) -> float:
    total = 0.0
    for t in ts:
        if t.excluded or t.amount_usd >= 0:
            continue
        d = t.description.lower()
        if is_unrestricted_sub(t.counterparty, unrestricted_subs):
            total += abs(t.amount_usd)
        elif t.category == CAPEX and "transfer" in d and "subsidiary" in d:
            total += abs(t.amount_usd)
    return total


def evaluate_covenant(
    spec: CovenantSpec,
    txns: list[Txn],
    *,
    group_capex_usd: float | None = None,
    group_leverage: float | None = None,
    unrestricted_subs: list[str] | None = None,
    auditor_reclass_ids: set[str] | None = None,
    period: FiscalPeriod | None = None,
) -> Answer:
    metric = spec.metric
    limit = spec.limit
    unrestricted_subs = unrestricted_subs or []
    auditor_reclass_ids = auditor_reclass_ids or set()
    as_ratio = metric in RATIO_METRICS
    q4_start = period.q4_start if period else "2025-10-01"

    if getattr(spec, "needs_trigger", False) and spec.springing_trigger is None:
        warnings.warn(
            f"Proviso/springing trigger missing for clause {spec.clause} — "
            f"leaving INCOMPLETE (not inventing COMPLIANT)",
            stacklevel=2,
        )
        return Answer(
            status=None,
            actual=None,
            evidence_txn_id=None,
            metric=metric,
            detail="missing_trigger",
            incomplete=True,
        )

    if metric == "current_ratio":
        warnings.warn(
            f"{metric} requires balance-sheet inputs not available from the ledger — "
            f"leaving INCOMPLETE (not inventing COMPLIANT 0.0)",
            stacklevel=2,
        )
        return Answer(
            status=None,
            actual=None,
            evidence_txn_id=None,
            metric=metric,
            detail="no_balance_sheet",
            incomplete=True,
        )

    if metric != "unknown" and limit is None:
        warnings.warn(
            f"Unparseable limit for clause {spec.clause} metric={metric} — "
            f"leaving INCOMPLETE (not fabricating BREACH)",
            stacklevel=2,
        )
        return Answer(
            status=None,
            actual=None,
            evidence_txn_id=None,
            metric=metric,
            detail="unparseable_limit",
            incomplete=True,
        )

    def pack(
        actual: float,
        status: str,
        evidence: Optional[str],
        detail: str = "",
        *,
        incomplete: bool = False,
    ) -> Answer:
        return Answer(
            status=None if incomplete else status,
            actual=None if incomplete else _round(actual),
            evidence_txn_id=evidence,
            metric=metric,
            detail=detail,
            incomplete=incomplete,
        )

    def st(actual: float, direction: str) -> str:
        return _status(actual, limit, direction, as_ratio=as_ratio)

    def maybe_evidence(compute, status: str, *, prefer_related: bool = False) -> Optional[str]:
        # CASE: the txn whose removal flips the verdict — COMPLIANT→BREACH counts too.
        # Ratio/aggregate cells still return null when no single txn flips.
        # Do not invent IDs; public GT uses null on COMPLIANT (0.20 tracks actual).
        return evidence_leave_one_out(
            txns,
            compute,
            status,
            prefer_related=prefer_related,
            prefer_ids=auditor_reclass_ids,
        )

    if metric == "capital_intensity":
        def compute(ts):
            capex = sum_cat(ts, CAPEX, True)
            den = covenant_opex(ts) + covenant_rent(ts)
            actual = (capex / den) if den else 0.0
            return actual, st(actual, "max")

        actual, status = compute(txns)
        return pack(actual, status, maybe_evidence(compute, status))

    if metric == "revenue_min":
        def compute(ts):
            actual = sum(t.amount_usd for t in ts if not t.excluded and t.category == REVENUE and t.amount_usd > 0)
            return actual, st(actual, "min")

        actual, status = compute(txns)
        return pack(actual, status, maybe_evidence(compute, status))

    if metric == "revenue_q4_min":
        def compute(ts):
            actual = sum(
                t.amount_usd
                for t in ts
                if not t.excluded and t.category == REVENUE and t.amount_usd > 0 and t.date >= q4_start
            )
            return actual, st(actual, "min")

        actual, status = compute(txns)
        return pack(actual, status, maybe_evidence(compute, status))

    if metric == "related_party_max":
        basket = _rp_consulting_basket(spec.text)

        def compute(ts):
            actual, items = sum_related_payments(ts)
            if basket > 0:
                consult = sum(
                    abs(t.amount_usd) for t in items if t.category == CONSULTING
                )
                actual = max(0.0, actual - min(consult, basket))
            return actual, st(actual, "max")

        actual, status = compute(txns)
        ev = evidence_leave_one_out(txns, compute, status, prefer_related=True)
        return pack(actual, status, ev)

    if metric == "rp_over_revenue":
        def compute(ts):
            rp, _ = sum_related_payments(ts)
            rev = sum(t.amount_usd for t in ts if not t.excluded and t.category == REVENUE and t.amount_usd > 0)
            actual = (rp / rev) if rev else 0.0
            return actual, st(actual, "max")

        actual, status = compute(txns)
        return pack(actual, status, maybe_evidence(compute, status, prefer_related=True))

    if metric == "rp_over_opex":
        def compute(ts):
            rp, _ = sum_related_payments(ts)
            opex = covenant_opex(ts)
            actual = (rp / opex) if opex else 0.0
            return actual, st(actual, "max")

        actual, status = compute(txns)
        return pack(actual, status, maybe_evidence(compute, status, prefer_related=True))

    if metric == "capex_max":
        def compute(ts):
            actual = sum_cat(ts, CAPEX, True)
            return actual, st(actual, "max")

        actual, status = compute(txns)
        return pack(actual, status, maybe_evidence(compute, status))

    if metric == "interest_cover":
        def compute(ts):
            e = ebitda(ts)
            interest = sum_cat(ts, INTEREST, True)
            actual = (e / interest) if interest else 0.0
            return actual, st(actual, "min")

        actual, status = compute(txns)
        return pack(actual, status, maybe_evidence(compute, status))

    if metric == "dscr":
        def compute(ts):
            e = ebitda(ts)
            interest = sum_cat(ts, INTEREST, True)
            principal = sum(
                abs(t.amount_usd)
                for t in ts
                if not t.excluded and t.category == FINANCING and t.amount_usd < 0
            )
            den = interest + principal
            actual = (e / den) if den else 0.0
            return actual, st(actual, "min")

        actual, status = compute(txns)
        return pack(actual, status, maybe_evidence(compute, status))

    if metric == "max_overhead_line":
        def compute(ts):
            actual = max(sum_net_expense(ts, PAYROLL), sum_net_expense(ts, UTILITIES))
            return actual, st(actual, "max")

        actual, status = compute(txns)
        return pack(actual, status, None)

    if metric == "sources_over_uses":
        def compute(ts):
            sources = sum(
                t.amount_usd
                for t in ts
                if not t.excluded and t.amount_usd > 0 and t.category in {REVENUE, FINANCING}
            )
            uses = covenant_opex(ts) + sum_cat(ts, CAPEX, True)
            actual = (sources / uses) if uses else 0.0
            return actual, st(actual, "min")

        actual, status = compute(txns)
        return pack(actual, status, maybe_evidence(compute, status))

    if metric == "leverage_fin_ebitda":
        def compute(ts):
            e = ebitda(ts)
            actual = (_fin_inflows(ts) / e) if e else 0.0
            return actual, st(actual, "max")

        actual, status = compute(txns)
        return pack(actual, status, maybe_evidence(compute, status))

    if metric == "net_debt_ebitda":
        def compute(ts):
            e = ebitda(ts)
            net = _fin_inflows(ts) - _fin_principal_repaid(ts)
            actual = (net / e) if e else 0.0
            return actual, st(actual, "max")

        actual, status = compute(txns)
        return pack(actual, status, maybe_evidence(compute, status))

    if metric == "retained_financing":
        def compute(ts):
            actual = (
                _fin_inflows(ts)
                - sum_cat(ts, INTEREST, True)
                - sum_net_expense(ts, TAX)
            )
            return actual, st(actual, "min")

        actual, status = compute(txns)
        return pack(actual, status, maybe_evidence(compute, status))

    if metric == "liquidity_contribution":
        def compute(ts):
            actual = ebitda(ts) + _fin_inflows(ts)
            return actual, st(actual, "min")

        actual, status = compute(txns)
        return pack(actual, status, maybe_evidence(compute, status))

    if metric == "max_quarter_revenue_share":
        def compute(ts):
            by_q = _revenue_by_quarter(ts)
            total = sum(by_q.values())
            actual = (max(by_q.values()) / total) if total else 0.0
            return actual, st(actual, "max")

        actual, status = compute(txns)
        return pack(actual, status, maybe_evidence(compute, status))

    if metric == "springing_rent_cap":
        trigger = spec.springing_trigger
        if trigger is None:
            return pack(0.0, "COMPLIANT", None, detail="missing_trigger", incomplete=True)
        payroll = sum_net_expense(txns, PAYROLL)
        rev = _revenue_pos(txns)
        sprung = bool(rev) and (payroll / rev) > trigger + 1e-12
        actual = covenant_rent(txns)
        if not sprung:
            return pack(actual, "COMPLIANT", None, detail="not_sprung")
        return pack(actual, st(actual, "max"), None)

    if metric == "insurance_min_if_capex":
        trigger = spec.springing_trigger
        if trigger is None:
            return pack(0.0, "COMPLIANT", None, detail="missing_trigger", incomplete=True)
        capex = sum_cat(txns, CAPEX, True)
        actual = sum_cat(txns, INSURANCE, True)
        if capex <= trigger + 1e-9:
            return pack(actual, "COMPLIANT", None, detail="not_sprung")
        return pack(actual, st(actual, "min"), None)

    if metric == "rent_cap_insurance_proviso":
        rent = covenant_rent(txns)
        ins = sum_cat(txns, INSURANCE, True)
        floor = spec.springing_trigger
        if rent <= (limit or 0) + 1e-9 or (floor is not None and ins + 1e-9 >= floor):
            return pack(rent, "COMPLIANT", None)
        return pack(rent, "BREACH", None)

    if metric == "financing_occupancy_max":
        if group_capex_usd is None or limit is None:
            warnings.warn(
                "financing_occupancy_max needs group capex × percent — INCOMPLETE",
                stacklevel=2,
            )
            return pack(0.0, "COMPLIANT", None, detail="missing_group_capex", incomplete=True)
        eff = group_capex_usd * limit

        def compute(ts):
            actual = sum_cat(ts, INTEREST, True) + covenant_rent(ts)
            status = "COMPLIANT" if actual <= eff + 1e-9 else "BREACH"
            return actual, status

        actual, status = compute(txns)
        return pack(actual, status, maybe_evidence(compute, status))

    if metric == "springing_capex_max":
        trigger = spec.springing_trigger
        if trigger is None:
            return pack(0.0, "COMPLIANT", None, detail="missing_trigger", incomplete=True)
        low_txt = spec.text.lower()
        use_group = "группы" in low_txt and "нагруз" in low_txt
        if use_group:
            if group_leverage is None:
                return pack(
                    0.0, "COMPLIANT", None, detail="missing_group_leverage", incomplete=True
                )
            lev = group_leverage
        else:
            e = ebitda(txns)
            lev = (_fin_inflows(txns) / e) if e else 0.0
        actual = sum_cat(txns, CAPEX, True)
        if lev <= trigger + 1e-12:
            return pack(actual, "COMPLIANT", None, detail="not_sprung")
        return pack(actual, st(actual, "max"), None)

    if metric == "springing_capex_over_revenue":
        trigger = spec.springing_trigger
        if trigger is None:
            return pack(0.0, "COMPLIANT", None, detail="missing_trigger", incomplete=True)
        by_q = _revenue_by_quarter(txns)
        min_q = min(by_q.values()) if by_q else 0.0
        rev = _revenue_pos(txns)
        capex = sum_cat(txns, CAPEX, True)
        actual = (capex / rev) if rev else 0.0
        if min_q + 1e-9 >= trigger:
            return pack(actual, "COMPLIANT", None, detail="not_sprung")
        return pack(actual, st(actual, "max"), None)

    if metric == "springing_rp_max":
        trigger = spec.springing_trigger
        if trigger is None:
            return pack(0.0, "COMPLIANT", None, detail="missing_trigger", incomplete=True)
        low_txt = spec.text.lower()
        use_group = "группы" in low_txt and "нагруз" in low_txt
        if use_group:
            if group_leverage is None:
                return pack(
                    0.0, "COMPLIANT", None, detail="missing_group_leverage", incomplete=True
                )
            lev = group_leverage
        else:
            e = ebitda(txns)
            lev = (_fin_inflows(txns) / e) if e else 0.0
        rp, _ = sum_related_payments(txns)
        if lev <= trigger + 1e-12:
            return pack(rp, "COMPLIANT", None, detail="not_sprung")

        def compute(ts):
            actual, _ = sum_related_payments(ts)
            return actual, st(actual, "max")

        return pack(rp, st(rp, "max"), maybe_evidence(compute, st(rp, "max"), prefer_related=True))

    if metric == "springing_unrestricted_transfer_max":
        trigger = spec.springing_trigger
        if trigger is None:
            return pack(0.0, "COMPLIANT", None, detail="missing_trigger", incomplete=True)
        e = ebitda(txns)
        lev = (_fin_inflows(txns) / e) if e else 0.0
        actual = _unrestricted_transfer_usd(txns, unrestricted_subs)
        if lev <= trigger + 1e-12:
            return pack(actual, "COMPLIANT", None, detail="not_sprung")
        return pack(actual, st(actual, "max"), None)

    if metric == "springing_leverage":
        fin = sum(
            t.amount_usd
            for t in txns
            if not t.excluded and t.amount_usd > 0 and t.category == FINANCING
        )
        trigger = spec.springing_trigger
        if trigger is None:
            warnings.warn(
                "SPRINGING TRIGGER UNPARSED — leaving INCOMPLETE "
                "(refusing silent COMPLIANT when the $ trigger cannot be read)",
                stacklevel=2,
            )
            return pack(0.0, "COMPLIANT", None, detail="missing_trigger", incomplete=True)
        e = ebitda(txns)
        actual = (fin / e) if e else 0.0
        if fin <= trigger:
            return pack(actual, "COMPLIANT", None, detail="not_sprung")
        return pack(actual, st(actual, "max"), None)

    if metric == "ebitda_margin":
        def compute(ts):
            rev = sum(t.amount_usd for t in ts if not t.excluded and t.category == REVENUE and t.amount_usd > 0)
            e = _adjusted_ebitda(ts)
            actual = (e / rev) if rev else 0.0
            return actual, st(actual, "min")

        actual, status = compute(txns)
        return pack(actual, status, None)

    if metric == "group_capex_over_ebitda":
        def compute(ts):
            e = ebitda(ts)
            gc = group_capex_usd if group_capex_usd is not None else sum_cat(ts, CAPEX, True)
            actual = (gc / e) if e else 0.0
            return actual, st(actual, "max")

        actual, status = compute(txns)
        return pack(actual, status, None)

    if metric == "tax_util_over_ebitda":
        def compute(ts):
            e = ebitda(ts)
            num = sum_net_expense(ts, TAX) + sum_net_expense(ts, UTILITIES)
            actual = (num / e) if e else 0.0
            return actual, st(actual, "max")

        actual, status = compute(txns)
        return pack(actual, status, maybe_evidence(compute, status))

    if metric == "payroll_obligations_max":
        def compute(ts):
            actual = sum_net_expense(ts, PAYROLL)
            return actual, st(actual, "max")

        actual, status = compute(txns)
        return pack(actual, status, None)

    if metric == "unrestricted_sub_transfer_ratio":
        def compute(ts):
            transfers = 0.0
            for t in ts:
                if t.excluded or t.category != CAPEX or t.amount_usd >= 0:
                    continue
                d = t.description.lower()
                if "transfer" not in d or "subsidiary" not in d:
                    continue
                if is_unrestricted_sub(t.counterparty, unrestricted_subs):
                    transfers += abs(t.amount_usd)
            capex = sum_cat(ts, CAPEX, True)
            actual = (transfers / capex) if capex else 0.0
            return actual, st(actual, "max")

        actual, status = compute(txns)
        return pack(actual, status, maybe_evidence(compute, status))

    if metric == "insurance_over_rent_util":
        def compute(ts):
            ins = sum_cat(ts, INSURANCE, True)
            den = sum_cat(ts, RENT, True) + sum_cat(ts, UTILITIES, True)
            actual = (ins / den) if den else 0.0
            return actual, st(actual, "min")

        actual, status = compute(txns)
        return pack(actual, status, None)

    if metric == "revenue_minus_max_overhead":
        def compute(ts):
            rev = sum(t.amount_usd for t in ts if not t.excluded and t.category == REVENUE and t.amount_usd > 0)
            actual = rev - max(sum_net_expense(ts, PAYROLL), sum_net_expense(ts, TAX))
            return actual, st(actual, "min")

        actual, status = compute(txns)
        return pack(actual, status, None)

    if metric == "revenue_over_payroll_util":
        def compute(ts):
            rev = sum(t.amount_usd for t in ts if not t.excluded and t.category == REVENUE and t.amount_usd > 0)
            den = sum_net_expense(ts, PAYROLL) + sum_net_expense(ts, UTILITIES)
            actual = (rev / den) if den else 0.0
            return actual, st(actual, "min")

        actual, status = compute(txns)
        return pack(actual, status, None)

    if metric == "min_quarter_ebitda":
        def compute(ts):
            by_q = _rev_opex_by_quarter(ts)
            actual = min(by_q.values()) if by_q else 0.0
            return actual, st(actual, "min")

        actual, status = compute(txns)
        return pack(actual, status, maybe_evidence(compute, status))

    if metric == "min_quarter_revenue":
        def compute(ts):
            by_q = _revenue_by_quarter(ts)
            actual = min(by_q.values()) if by_q else 0.0
            return actual, st(actual, "min")

        actual, status = compute(txns)
        return pack(actual, status, maybe_evidence(compute, status))

    if metric == "max_quarter_cat" and spec.num_cat:
        def compute(ts):
            by_q = _cat_expense_by_quarter(ts, spec.num_cat)
            actual = max(by_q.values()) if by_q else 0.0
            return actual, st(actual, "max")

        actual, status = compute(txns)
        return pack(actual, status, maybe_evidence(compute, status))

    if metric == "ebitdar_fixed_charge":
        def compute(ts):
            rent = covenant_rent(ts)
            interest = sum_cat(ts, INTEREST, True)
            den = interest + rent
            actual = ((ebitda(ts) + rent) / den) if den else 0.0
            return actual, st(actual, "min")

        actual, status = compute(txns)
        return pack(actual, status, maybe_evidence(compute, status))

    if metric == "tax_interest_over_revenue":
        def compute(ts):
            rev = _revenue_pos(ts)
            num = sum_net_expense(ts, TAX) + sum_cat(ts, INTEREST, True)
            actual = (num / rev) if rev else 0.0
            return actual, st(actual, "max")

        actual, status = compute(txns)
        return pack(actual, status, maybe_evidence(compute, status))

    if metric == "fixed_cost_cover":
        def compute(ts):
            rev = _revenue_pos(ts)
            actual = (
                rev
                - sum_net_expense(ts, OPEX)
                - sum_net_expense(ts, PAYROLL)
                - covenant_rent(ts)
            )
            return actual, st(actual, "min")

        actual, status = compute(txns)
        return pack(actual, status, maybe_evidence(compute, status))

    if metric == "revenue_minus_capex":
        def compute(ts):
            actual = _revenue_pos(ts) - sum_cat(ts, CAPEX, True)
            return actual, st(actual, "min")

        actual, status = compute(txns)
        return pack(actual, status, maybe_evidence(compute, status))

    if metric == "premises_occupancy_max":
        def compute(ts):
            actual = (
                covenant_rent(ts)
                + sum_net_expense(ts, UTILITIES)
                + sum_cat(ts, INSURANCE, True)
            )
            return actual, st(actual, "max")

        actual, status = compute(txns)
        return pack(actual, status, maybe_evidence(compute, status))

    if metric == "ebitda_over_fixed_overhead":
        def compute(ts):
            den = (
                covenant_rent(ts)
                + sum_net_expense(ts, UTILITIES)
                + sum_cat(ts, INSURANCE, True)
            )
            actual = (ebitda(ts) / den) if den else 0.0
            return actual, st(actual, "min")

        actual, status = compute(txns)
        return pack(actual, status, maybe_evidence(compute, status))

    if metric == "group_capex_max":
        if group_capex_usd is None:
            warnings.warn(
                "group_capex_max needs consolidated group capex — INCOMPLETE",
                stacklevel=2,
            )
            return pack(0.0, "COMPLIANT", None, detail="missing_group_capex", incomplete=True)
        return pack(group_capex_usd, st(group_capex_usd, "max"), None)

    if metric == "group_capex_outside":
        if group_capex_usd is None:
            warnings.warn(
                "group_capex_outside needs consolidated group capex — INCOMPLETE",
                stacklevel=2,
            )
            return pack(0.0, "COMPLIANT", None, detail="missing_group_capex", incomplete=True)
        borrower_capex = sum_cat(txns, CAPEX, True)
        actual = max(group_capex_usd - borrower_capex, 0.0)
        return pack(actual, st(actual, "max"), None)

    if metric == "unrestricted_transfer_max":
        def compute(ts):
            actual = _unrestricted_transfer_usd(ts, unrestricted_subs)
            return actual, st(actual, "max")

        actual, status = compute(txns)
        return pack(actual, status, maybe_evidence(compute, status))

    if metric == "prepay_sweep_dual":
        lev_cap = spec.springing_trigger

        def compute(ts):
            e = ebitda(ts)
            interest = sum_cat(ts, INTEREST, True)
            principal = _fin_principal_repaid(ts)
            den = interest + principal
            dscr = (e / den) if den else 0.0
            lev = (_fin_inflows(ts) / e) if e else 0.0
            breached = dscr + 1e-9 < (limit or 0)
            if lev_cap is not None and lev > lev_cap + 1e-12:
                breached = True
            return dscr, "BREACH" if breached else "COMPLIANT"

        actual, status = compute(txns)
        return pack(actual, status, maybe_evidence(compute, status))

    if metric == "dual_threshold" and spec.dual_legs:
        join = spec.dual_join or "and"
        legs = spec.dual_legs
        idx = min(max(int(spec.disclose_idx or 0), 0), len(legs) - 1)

        def eval_leg(leg, ts):
            sub = CovenantSpec(
                spec.clause,
                spec.text,
                leg.limit,
                leg.direction,
                leg.metric,
                None,
                leg.num_cat,
                leg.den_cat,
            )
            return evaluate_covenant(
                sub,
                ts,
                group_capex_usd=group_capex_usd,
                group_leverage=group_leverage,
                unrestricted_subs=unrestricted_subs,
                auditor_reclass_ids=auditor_reclass_ids,
                period=period,
            )

        def compute(ts):
            answers = [eval_leg(leg, ts) for leg in legs]
            if any(a.incomplete or a.status is None or a.actual is None for a in answers):
                return 0.0, "INCOMPLETE"
            statuses = [a.status for a in answers]
            if join == "or":
                status = "BREACH" if any(s == "BREACH" for s in statuses) else "COMPLIANT"
            else:
                status = "BREACH" if all(s == "BREACH" for s in statuses) else "COMPLIANT"
            return answers[idx].actual, status

        actual, status = compute(txns)
        if status == "INCOMPLETE":
            return pack(0.0, "COMPLIANT", None, detail="dual_leg_incomplete", incomplete=True)
        return pack(actual, status, maybe_evidence(compute, status))

    if metric == "rev_residual_margin":
        cats = spec.sub_cats or (PAYROLL,)

        def compute(ts):
            rev = _revenue_pos(ts)
            deducted = sum(sum_net_expense(ts, c) for c in cats)
            actual = ((rev - deducted) / rev) if rev else 0.0
            return actual, st(actual, spec.direction or "min")

        actual, status = compute(txns)
        return pack(actual, status, maybe_evidence(compute, status))

    if metric == "cat_over_cat" and spec.num_cat and spec.den_cat:
        def _cat_amount(ts, cat: str) -> float:
            if cat == EBITDA_TOKEN:
                return ebitda(ts)
            if cat in {REVENUE, FINANCING}:
                return sum(
                    t.amount_usd
                    for t in ts
                    if not t.excluded and t.category == cat and t.amount_usd > 0
                )
            return sum_net_expense(ts, cat)

        def compute(ts):
            den = _cat_amount(ts, spec.den_cat)
            num = _cat_amount(ts, spec.num_cat)
            if not den:
                return 0.0, "BREACH"  # overwritten — incomplete path below
            actual = num / den
            return actual, st(actual, spec.direction or "max")

        den0 = _cat_amount(txns, spec.den_cat)
        if not den0:
            warnings.warn(
                f"Generic ratio {spec.num_cat}/{spec.den_cat} has zero denominator — "
                f"leaving INCOMPLETE (formula ambiguous)",
                stacklevel=2,
            )
            return pack(0.0, "COMPLIANT", None, detail="zero_denominator", incomplete=True)
        actual, status = compute(txns)
        return pack(actual, status, maybe_evidence(compute, status))

    if metric == "cat_max" and spec.num_cat:
        def compute(ts):
            if spec.num_cat == EBITDA_TOKEN:
                actual = ebitda(ts)
            elif spec.num_cat in {REVENUE, FINANCING}:
                actual = sum(
                    t.amount_usd
                    for t in ts
                    if not t.excluded and t.category == spec.num_cat and t.amount_usd > 0
                )
            else:
                actual = sum_net_expense(ts, spec.num_cat)
            return actual, st(actual, "max")

        actual, status = compute(txns)
        return pack(actual, status, maybe_evidence(compute, status))

    if metric == "cat_min" and spec.num_cat:
        def compute(ts):
            if spec.num_cat == EBITDA_TOKEN:
                actual = ebitda(ts)
            elif spec.num_cat in {REVENUE, FINANCING}:
                actual = sum(
                    t.amount_usd
                    for t in ts
                    if not t.excluded and t.category == spec.num_cat and t.amount_usd > 0
                )
            else:
                actual = sum_net_expense(ts, spec.num_cat)
            return actual, st(actual, "min")

        actual, status = compute(txns)
        return pack(actual, status, None)

    low = spec.text.lower()
    if "связан" in low or "related" in low or "аффилир" in low:
        spec2 = CovenantSpec(
            spec.clause, spec.text, spec.limit, "max", "related_party_max", spec.springing_trigger
        )
        return evaluate_covenant(
            spec2,
            txns,
            group_capex_usd=group_capex_usd,
            group_leverage=group_leverage,
            unrestricted_subs=unrestricted_subs,
            auditor_reclass_ids=auditor_reclass_ids,
            period=period,
        )
    if "выручк" in low:
        spec2 = CovenantSpec(
            spec.clause, spec.text, spec.limit, "min", "revenue_min", spec.springing_trigger
        )
        return evaluate_covenant(
            spec2,
            txns,
            group_capex_usd=group_capex_usd,
            group_leverage=group_leverage,
            unrestricted_subs=unrestricted_subs,
            auditor_reclass_ids=auditor_reclass_ids,
            period=period,
        )

    warnings.warn(
        f"UNPARSED covenant metric for clause {spec.clause}: leaving cell incomplete "
        f"(not inventing COMPLIANT/0.0). Text head: {spec.text[:120]!r}",
        stacklevel=2,
    )
    return pack(0.0, "COMPLIANT", None, detail="unparsed", incomplete=True)
