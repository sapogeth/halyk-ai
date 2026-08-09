"""PDF extraction via pdf-inspector + document indexing."""
from __future__ import annotations

import json
import re
import sys
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import pdf_inspector

from agent.categories import (
    CAPEX,
    CONSULTING,
    FINANCING,
    INSURANCE,
    INTEREST,
    MARKETING,
    OPEX,
    PAYROLL,
    RENT,
    REVENUE,
    TAX,
    UTILITIES,
)
from agent.ocr import load_or_run_ocr, needs_ocr

EBITDA_TOKEN = "__ebitda__"

# Scenario-prefixed txn ids:
#   TXN-P1-0039 / TXN-T2-0001  (public)
#   TXN-KC-CAP-29              (private: scenario + category + seq)
# Middle token must start with a letter so noise rows like TXN-9001-0036 are ignored.
TXN_RE = re.compile(r"^TXN-([A-Za-z][A-Za-z0-9]*)-")
TXN_ID_RE = re.compile(r"TXN-[A-Za-z][A-Za-z0-9]*(?:-[A-Z]{2,6})?-\d+")
# Public ACC-7801; private also TELE-4471 (same 3–6 digit account).
ACC_RE = re.compile(r"(?:ACC|TELE)-\d{3,6}")
OWNERSHIP_RE = re.compile(
    r"\|([^|]+)\|([0-9]+(?:\.[0-9]+)?)%\s*\|",
)
THRESHOLD_RE = re.compile(
    r"([0-9]+(?:\.[0-9]+)?)%\s+(?:и более|or more|and above)",
    re.I,
)
# Narrative KYC rows (no ownership table): «X» classified as affiliated / related.
AFFILIATE_RU_RE = re.compile(
    r"Контрагент\s+[«\"“]([^»\"”]+)[»\"”]\s+классифицирован\w*\s+как\s+"
    r"(?:АФФИЛИРОВАНН\w+(?:\s+ЛИЦО)?|связанн\w+\s+сторон\w+)",
    re.I,
)
AFFILIATE_EN_RE = re.compile(
    r"Counterparty\s+[«\"“]([^»\"”]+)[»\"”]\s+(?:is\s+)?classified\s+as\s+(?:an?\s+)?"
    r"(?:AFFILIATED(?:\s+PERSON)?|related\s+party)",
    re.I,
)

# Interim / non-final auditor language (RU + EN)
_INTERIM_MARKERS = (
    "не являются окончательными",
    "не является окончательн",
    "поставленные на промежуточном этапе",
    "промежуточная ведомость",
    "промежуточной ведомости",
    "предварительные вопросы",
    "предварительную позицию",
    "draft working paper",
    "interim worksheet",
    "interim findings",
    "for discussion only",
)


def is_interim_auditor_text(text: str) -> bool:
    """True when the auditor note is explicitly non-final / interim.

    Final AUP reports often *mention* interim stages they replace — those must
    NOT be treated as interim. Prefer explicit final-override language.
    """
    if not text:
        return False
    low = text.lower()
    head = low[:2000]

    # Negated "final position" banners on interim drafts (often line-broken):
    # "НЕ\n\n## ЯВЛЯЕТСЯ ОКОНЧАТЕЛЬНОЙ ПОЗИЦИЕЙ"
    negated_final = bool(
        re.search(
            r"не\s*(?:\n|#|\*|\s)*является\s+окончательн\w*\s+позици",
            low,
        )
    )

    # Strong final signals win — unless explicitly negated on an interim draft
    if not negated_final:
        if "выводы по классификации" in low and (
            "согласованных процедур" in low or "agreed-upon" in low
        ):
            # Interim sheets use "предварительные вопросы", not "выводы"
            if "предварительн" not in head and "промежуточная ведомость" not in head:
                return False
        if re.search(r"(?<!не\s)являются окончательной позицией", low) or (
            "окончательной позицией аудитора" in low and not negated_final
        ):
            if "промежуточная ведомость" not in head and "предварительн" not in head:
                return False
        if "заменяет любые промежуточные" in low:
            return False

    # Explicit non-final self-description
    if any(m in low for m in _INTERIM_MARKERS):
        return True
    if negated_final:
        return True
    if "промежуточн" in head and ("ведомост" in head or "рабочий документ" in head):
        # Finals that only narrate interim+closing stages in scope
        if "завершающего" in head and "окончательн" in low and "ведомость" not in head:
            return False
        return True
    if "ведомость содержит вопросы по классификации" in low:
        return True
    if ("not final" in low or "non-final" in low or "preliminary findings" in low) and any(
        k in low for k in ("auditor", "аудитор", "ведомост", "worksheet", "working paper", "классификац")
    ):
        return True
    return False


def is_obsolete_document(md: str) -> bool:
    """Current vs superseded facility: RU stamp + EN prior-year banners."""
    head = (md or "")[:1200]
    up = head.upper()
    return (
        "НЕДЕЙСТВУЮЩАЯ" in head
        or "НЕ ДЕЙСТВУЕТ" in head
        or "OBSOLETE" in up
        or "SUPERSEDED" in up
        or "NOT OPERATIVE" in up
        or "PRIOR-YEAR" in up
        or "PRIOR YEAR AGREEMENT" in up
    )


def _classify_kind(doc: Document) -> str:
    t = doc.markdown
    head = t[:1200]
    low = t.lower()
    if (
        "ДОГОВОР БАНКОВСКОГО ЗАЙМА" in t
        or "loan agreement" in low[:2500]
        or "credit agreement" in low[:1200]
        or re.search(r"(?:article|section)\s+v\b.{0,80}financial covenants", low)
    ):
        return "loan"
    # Title/header only — FS notes often cite the KYC dossier later and must not win.
    if re.search(r"Досье\s+[«\"]Знай своего клиента", head):
        return "kyc"
    if re.search(r"(?:know your customer|kyc dossier)", head, re.I) and re.search(
        r"(?:ACC|TELE)-\d", head
    ):
        return "kyc"

    # Interim self-description first (before AUP keyword match — drafts cite the AUP title)
    if is_interim_auditor_text(t) and (
        "классификац" in low
        or "ведомост" in low
        or "worksheet" in low
        or "переклассифицир" in low
        or "предварительн" in low
        or "промежуточн" in low
    ):
        return "auditor_interim"

    # AUP / final classification reports
    if ("отчёт о выполнении согласованных процедур" in low or "agreed-upon procedures" in low) and (
        "классификац" in low or "выводы по классификации" in low
    ):
        return "auditor_aup"
    if "отчёте о выполнении согласованных процедур" in t and "Выводы по классификации" in t:
        return "auditor_aup"

    if "ДОПОЛНЕНИЕ О СОБЛЮДЕНИИ КОВЕНАНТОВ" in t or "Примечания к финансовой отчётности" in t:
        if "Audit" in head or "аудитор" in low or "Auditor" in head:
            return "auditor_final"
    return "other"


@dataclass
class Document:
    path: Path
    markdown: str
    pdf_type: str
    accounts: list[str] = field(default_factory=list)
    obsolete: bool = False
    kind: str = "other"  # loan, kyc, auditor_final, auditor_interim, noise, company


@dataclass
class DualLeg:
    """One numeric test inside a dual AND/OR default / sweep covenant."""

    metric: str
    limit: Optional[float] = None
    direction: str = "max"
    num_cat: Optional[str] = None
    den_cat: Optional[str] = None


@dataclass
class CovenantSpec:
    clause: str
    text: str
    limit: Optional[float] = None
    direction: str = "max"  # max | min
    metric: str = "unknown"
    springing_trigger: Optional[float] = None  # $ threshold that activates the test
    num_cat: Optional[str] = None  # for generic cat_over_cat / cat_max / cat_min
    den_cat: Optional[str] = None
    needs_trigger: bool = False  # proviso/springing language without a parsed $ trigger
    dual_join: Optional[str] = None  # and | or
    dual_legs: list = field(default_factory=list)
    disclose_idx: int = 0  # which dual leg's actual the clause says to report
    sub_cats: tuple = ()  # categories deducted in residual-margin tests


@dataclass
class BorrowerPack:
    scenario_id: str
    account_id: str
    company: str = ""
    loan_text: str = ""
    covenants: dict[str, CovenantSpec] = field(default_factory=dict)
    kyc_text: str = ""
    related_parties: list[str] = field(default_factory=list)
    ownership_threshold: float = 20.0
    unrestricted_subs: list[str] = field(default_factory=list)
    auditor_final: str = ""
    auditor_interim: str = ""
    group_text: str = ""
    group_capex_usd: Optional[float] = None
    group_leverage: Optional[float] = None
    docs: list[Document] = field(default_factory=list)


def _loan_year(md: str) -> int:
    """Newest explicit facility / covenant year in a loan extract."""
    years: list[int] = []
    for pat in (
        r"от 1 января (\d{4})",
        r"заключ[её]н[ао]?\s+1 января (\d{4})",
        r"(?:dated|as of)\s+(?:1\s+)?January\s+(\d{4})",
        r"1 January (\d{4})",
        r"period from (\d{4})-01-01",
        r"период(?:а|ом)? с (\d{4})-01-01",
    ):
        years.extend(int(y) for y in re.findall(pat, md, re.I))
    return max(years) if years else 0


def _extract_one(pdf: Path) -> tuple[str, str, list]:
    result = pdf_inspector.process_pdf(str(pdf))
    md = result.markdown or ""
    pdf_type = getattr(result, "pdf_type", "unknown") or "unknown"
    pages = list(getattr(result, "pages_needing_ocr", None) or [])
    return md, pdf_type, pages


def _write_extract_meta(
    meta_path: Path,
    *,
    pdf_type: str,
    md: str,
    pages_needing_ocr: list,
    ocr_used: bool = False,
) -> None:
    meta_path.write_text(
        json.dumps(
            {
                "pdf_type": pdf_type,
                "chars": len(md),
                "empty": not bool(md.strip()),
                "pages_needing_ocr": pages_needing_ocr,
                "ocr_used": ocr_used,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def extract_pdfs(docs_dir: Path, cache_dir: Path) -> tuple[list[Document], int]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    index_path = cache_dir / "extract_index.json"
    docs: list[Document] = []
    index = []
    empty_count = 0
    pdfs = sorted(docs_dir.glob("*.pdf"))
    total = len(pdfs)
    for i, pdf in enumerate(pdfs, 1):
        print(f"PDF extract {i}/{total}: {pdf.name}", file=sys.stderr, flush=True)
        md_path = cache_dir / f"{pdf.stem}.md"
        meta_path = cache_dir / f"{pdf.stem}.meta.json"
        from_cache = False
        pages_needing_ocr: list = []
        ocr_used = False
        ocr_from_cache = False
        if md_path.exists() and meta_path.exists():
            md = md_path.read_text(encoding="utf-8")
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            pdf_type = meta.get("pdf_type", "unknown")
            pages_needing_ocr = list(meta.get("pages_needing_ocr") or [])
            from_cache = True
            # Empty cache is NOT success forever — re-extract once.
            if not md.strip():
                warnings.warn(
                    f"Empty cached extract for {pdf.name}; re-extracting",
                    stacklevel=2,
                )
                md, pdf_type, pages_needing_ocr = _extract_one(pdf)
                md_path.write_text(md, encoding="utf-8")
                _write_extract_meta(
                    meta_path,
                    pdf_type=pdf_type,
                    md=md,
                    pages_needing_ocr=pages_needing_ocr,
                )
                from_cache = False
        else:
            md, pdf_type, pages_needing_ocr = _extract_one(pdf)
            md_path.write_text(md, encoding="utf-8")
            _write_extract_meta(
                meta_path,
                pdf_type=pdf_type,
                md=md,
                pages_needing_ocr=pages_needing_ocr,
            )

        native_empty = not bool(md.strip())
        if needs_ocr(md, pdf_type, pages_needing_ocr):
            ocr_md, ocr_from_cache = load_or_run_ocr(pdf, cache_dir)
            # Downstream parsers see OCR text only when native extract is empty.
            if native_empty and ocr_md.strip():
                md = ocr_md
                ocr_used = True
                _write_extract_meta(
                    meta_path,
                    pdf_type=pdf_type,
                    md=md,
                    pages_needing_ocr=pages_needing_ocr,
                    ocr_used=True,
                )

        if not md.strip():
            empty_count += 1
            warnings.warn(
                f"EMPTY PDF EXTRACT: {pdf.name} (pdf_type={pdf_type}, "
                f"pages_needing_ocr={pages_needing_ocr}). "
                f"Native extract empty; OCR fallback produced no usable text "
                f"(tesseract optional — see README).",
                stacklevel=2,
            )

        doc = Document(
            path=pdf,
            markdown=md,
            pdf_type=pdf_type,
            accounts=sorted(set(ACC_RE.findall(md))),
            obsolete=is_obsolete_document(md),
        )
        doc.kind = _classify_kind(doc)
        docs.append(doc)
        index.append(
            {
                "file": pdf.name,
                "pdf_type": pdf_type,
                "kind": doc.kind,
                "accounts": doc.accounts,
                "obsolete": doc.obsolete,
                "chars": len(md),
                "from_cache": from_cache,
                "empty": not bool(md.strip()),
                "ocr_used": ocr_used,
                "ocr_from_cache": ocr_from_cache,
                "pages_needing_ocr": pages_needing_ocr,
            }
        )
    if empty_count:
        warnings.warn(
            f"{empty_count} PDF(s) produced empty markdown — see extract_index.json",
            stacklevel=2,
        )
    index_path.write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")
    return docs, empty_count


def scenario_from_txn_id(txn_id: str) -> Optional[str]:
    """Extract letter-led scenario_id from TXN-<scenario>-… (not TXN-9001-…)."""
    m = TXN_RE.match((txn_id or "").strip())
    return m.group(1) if m else None


def build_account_map(
    ledger_rows: list[dict],
    known_scenarios: Optional[set[str]] = None,
) -> dict[str, str]:
    """account_id → scenario_id from txn_id prefix.

    Supports P1/B4/T1/T2 and any letter-led ``TXN-<PREFIX>-<digits>`` pattern.
    If ``known_scenarios`` is provided (from submission_template), only those
    prefixes are retained — noise numeric-prefix accounts are ignored.
    """
    mapping: dict[str, str] = {}
    for r in ledger_rows:
        sid = scenario_from_txn_id(r.get("txn_id") or "")
        if not sid:
            continue
        if known_scenarios is not None and sid not in known_scenarios:
            continue
        mapping[r["account_id"]] = sid
    return mapping


def parse_numeric_token(raw: str) -> Optional[float]:
    """Parse a number without globally deleting commas.

    Thousands separators only: ``1,234.56`` / ``1 234.56``.
    Decimal comma (``1,5`` / ``1,50``) stays 1.5 — never ``15``.
    Unparseable → None (caller must not invent a limit).
    """
    if raw is None:
        return None
    s = str(raw).strip().replace("\u00a0", " ")
    s = re.sub(r"\s+", "", s)
    if not s:
        return None
    if re.fullmatch(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?", s):
        return float(s.replace(",", ""))
    if re.fullmatch(r"\d+(?:\.\d+)?", s):
        return float(s)
    if re.fullmatch(r"\d+,\d{1,2}", s):
        return float(s.replace(",", "."))
    return None


def parse_money(text: str) -> Optional[float]:
    m = re.search(r"\$?\s*([\d][\d\s,]*(?:\.\d+)?)", text.replace("\u00a0", " "))
    if not m:
        return None
    return parse_numeric_token(m.group(1))


_CAT_HINTS: list[tuple[str, tuple[str, ...]]] = [
    (REVENUE, ("выручк", "реализац", "revenue", "sales proceeds")),
    (CAPEX, ("капитальн", "capex", "ppe", "основн средств", "fixed assets", "capital expenditure")),
    (OPEX, ("операционн", "opex", "operating expense", "operating cost")),
    (RENT, ("арендн", "арендн", "rent", "lease payment")),
    (PAYROLL, ("оплату труда", "оплата труда", "payroll", "персонал", "зарплат", "severance", "выходн")),
    (TAX, ("налог", "tax")),
    (UTILITIES, ("коммунал", "utilit")),
    (INSURANCE, ("страхов", "insurance")),
    (INTEREST, ("процентн", "interest expense", "interest cost", "interest cover")),
    (MARKETING, ("маркетинг", "реклам", "marketing", "advertis")),
    (CONSULTING, ("консультац", "advisory", "consult")),
    (FINANCING, ("поступлений по финансированию", "финансирован", "drawdown", "financing proceeds")),
    (EBITDA_TOKEN, ("ebitda", "ебитда")),
]


def _infer_direction(low: str) -> str:
    """max vs min from inequality language (не превышать / не ниже / at least / not exceed)."""
    min_keys = (
        "не менее",
        "не ниже",
        "minimum",
        "минимальн",
        "at least",
        "no less than",
        "не допускать снижения",
        "ниже величины",
        "not less than",
    )
    max_keys = (
        "не превыша",
        "не более",
        "не выше",
        "maximum",
        "максимальн",
        "not exceed",
        "must not exceed",
        "shall not exceed",
        "ceiling",
        "не вправе допускать, чтобы",
    )
    min_hit = any(k in low for k in min_keys)
    max_hit = any(k in low for k in max_keys)
    if min_hit and not max_hit:
        return "min"
    if max_hit and not min_hit:
        return "max"
    if min_hit and max_hit:
        if any(k in low for k in ("не менее", "не ниже", "at least", "минимальн", "ниже величины", "no less than")):
            return "min"
        return "max"
    return "max"


def _category_hits(low: str) -> list[tuple[int, str]]:
    hits: list[tuple[int, str]] = []
    seen: set[str] = set()
    for cat, keys in _CAT_HINTS:
        best: Optional[int] = None
        for key in keys:
            idx = low.find(key)
            if idx >= 0 and (best is None or idx < best):
                best = idx
        if best is not None and cat not in seen:
            hits.append((best, cat))
            seen.add(cat)
    hits.sort()
    return hits


def _has_springing_proviso(low: str) -> bool:
    if "springing" in low:
        return True
    if "применяется только при условии" in low:
        return True
    if re.search(r"only (?:applies|applicable|tested)\b.{0,100}(?:if|when|provided)", low):
        return True
    if re.search(
        r"(?:при условии|provided that|only if).{0,120}(?:превыш|exceed|greater than|above)",
        low,
    ):
        return True
    return False


def _try_generic_metric(
    text: str,
    low: str,
    *,
    ratios: list[float],
    dollars: list[float],
    percents: list[float],
    direction: str,
) -> tuple[str, Optional[float], str, Optional[str], Optional[str]]:
    """Map novel two-noun + limit wording onto cat_over_cat / cat_max / cat_min.

    Unknown / balance-sheet-only formulas stay unknown → INCOMPLETE downstream.
    """
    hits = _category_hits(low)
    cats = [c for _, c in hits]
    limit: Optional[float] = None
    if ratios:
        limit = ratios[0]
    elif percents:
        limit = percents[0]
    elif dollars:
        limit = dollars[0]

    # Explicit "ratio of X to Y" / "отношение X к Y"
    num_cat = den_cat = None
    m = re.search(
        r"(?:отношен\w*|коэффициент)\s+(.+?)\s+к\s+(.+?)(?:\s+(?:не|должен|величин|за период)|[,.;]|$)",
        low,
    )
    if not m:
        m = re.search(r"ratio of\s+(.+?)\s+to\s+(.+?)(?:\s|$|,|\.)", low)
    if m:
        left_hits = _category_hits(m.group(1))
        right_hits = _category_hits(m.group(2))
        if left_hits and right_hits:
            num_cat, den_cat = left_hits[0][1], right_hits[0][1]

    if num_cat is None and len(cats) >= 2 and (ratios or percents):
        num_cat, den_cat = cats[0], cats[1]

    if num_cat and den_cat and num_cat != den_cat and (ratios or percents or limit is not None):
        return "cat_over_cat", limit if (ratios or percents) else None, direction, num_cat, den_cat

    # Single category vs revenue as a % or x
    if percents and any(c == REVENUE for c in cats) and len([c for c in cats if c != REVENUE]) == 1:
        other = next(c for c in cats if c != REVENUE)
        return "cat_over_cat", percents[0], direction, other, REVENUE

    if len(cats) == 1 and dollars:
        cat = cats[0]
        if cat == EBITDA_TOKEN:
            return "unknown", None, direction, None, None
        if direction == "min":
            return "cat_min", dollars[0], "min", cat, None
        return "cat_max", dollars[0], "max", cat, None

    return "unknown", None, direction, None, None


def _clean_loan_text(loan_text: str) -> str:
    body = loan_text.replace("\xa0", " ")
    body = re.sub(r"</?u>", "", body)
    return re.sub(r"\*+", "", body)


def _covenant_article_body(loan_text: str, articles: tuple[str, ...], stop: tuple[str, ...]) -> str:
    art = "|".join(re.escape(a) for a in articles)
    nxt = "|".join(re.escape(s) for s in stop)
    m = re.search(
        rf"(?:##\s*)?(?:Статья|Article|Section|Раздел)\s*(?:{art})\b[^\n]{{0,80}}?"
        rf"(?:Финансовые ковенанты|Financial Covenants)?\s*(.+?)"
        rf"(?:\n##\s*(?:Статья|Article|Section|Раздел)\s*(?:{nxt})\b|\n##\s*Статья 7)",
        loan_text,
        re.S | re.I,
    )
    return m.group(1) if m else ""


def _split_clauses(body: str, article: int, nums: tuple[int, ...] = (1, 2, 3, 4)) -> dict[str, str]:
    out: dict[str, str] = {}
    for n in nums:
        clause = f"{article}.{n}"
        pat = re.compile(
            rf"(?:Пункт|Clause|Section)\s+{re.escape(clause)}(?!\d)\s*(.+?)"
            rf"(?=(?:Пункт|Clause|Section)\s+{article}\.|$)",
            re.S | re.I,
        )
        m = pat.search(body)
        out[clause] = m.group(1).strip() if m else ""
    return out


def _clause_numbers(text: str) -> tuple[list[float], list[float], list[float]]:
    ratios: list[float] = []
    for raw in re.findall(r"([\d][\d\s,.]*)\s*x\b", text, re.I):
        val = parse_numeric_token(raw)
        if val is not None:
            ratios.append(val)
    dollars: list[float] = []
    for raw in re.findall(r"\$\s*([\d][\d\s,]*(?:\.\d+)?)", text):
        val = parse_numeric_token(raw)
        if val is not None:
            dollars.append(val)
    percents: list[float] = []
    for raw in re.findall(r"([\d][\d\s,.]*)\s*%", text):
        val = parse_numeric_token(raw)
        if val is not None and 0 < val <= 100:
            percents.append(val / 100.0)
    for raw in re.findall(r"([\d][\d\s,.]*)\s*процент", text, re.I):
        val = parse_numeric_token(raw)
        if val is not None and 0 < val <= 100:
            percents.append(val / 100.0)
    return ratios, dollars, percents


_DUAL_AND_MARKERS = (
    "одновременно",
    "оба следующих",
    "оба порога",
    "если и только если",
    "ни одно из условий по отдельности",
    "двойной поддерживающ",
    "двойное условие",
    "if and only if",
    "both of the following",
    "both thresholds",
    "neither condition alone",
)
_DUAL_OR_MARKERS = (
    "либо",
    "любого из следующих",
    "любого одного",
    "any of the following",
    "either of the following",
    "достаточно для",
)


def _dual_join_from_text(low: str) -> Optional[str]:
    and_hit = any(k in low for k in _DUAL_AND_MARKERS)
    or_hit = any(k in low for k in _DUAL_OR_MARKERS)
    if and_hit and not or_hit:
        return "and"
    if or_hit and not and_hit:
        return "or"
    if and_hit and or_hit:
        if any(k in low for k in ("одновременно", "оба", "if and only if", "both threshold", "both of the")):
            return "and"
        return "or"
    return None


def _split_lettered_legs(text: str) -> list[str]:
    parts = re.split(r"\(([aаbб])\)\s*", text, flags=re.I)
    legs: list[str] = []
    i = 1
    while i + 1 < len(parts):
        letter = parts[i].lower()
        body = parts[i + 1].strip()
        if letter in "aаbб" and body:
            body = re.split(
                r"(?:Во избежание|For the avoidance|Ни одно из|отчётным показателем|"
                r"раскрывает|disclose|Наступления любого)",
                body,
                maxsplit=1,
                flags=re.I,
            )[0].strip()
            legs.append(body)
        i += 2
    return legs[:2]


def _leg_direction(low: str) -> str:
    if re.search(r"(?:составляет\s+)?менее\b|ниже\b|less than|below\b|at least|не менее|не ниже", low):
        return "min"
    if re.search(r"превыш|exceed|greater than|above|не превыша", low):
        return "max"
    return _infer_direction(low)


def _infer_leg_from_fragment(frag: str) -> Optional[DualLeg]:
    if not frag or len(frag) < 8:
        return None
    low = frag.lower()
    ratios, dollars, percents = _clause_numbers(frag)
    direction = _leg_direction(low)
    num_cat = den_cat = None
    metric: Optional[str] = None
    limit: Optional[float] = None

    if (
        re.search(r"(?:общего|совокупн\w*|total)\s+долг", low)
        or "долговой нагрузк" in low
        or "net leverage" in low
        or ("leverage" in low and ("ebitda" in low or "ебитда" in low))
    ) and ("ebitda" in low or "ебитда" in low):
        metric = "leverage_fin_ebitda"
        limit = ratios[0] if ratios else None
        direction = "max"
    elif (
        re.search(r"ebitda.{0,40}процентн", low)
        or "interest cover" in low
        or "покрытия процентов" in low
        or re.search(r"\bicr\b", low)
    ):
        metric = "interest_cover"
        limit = ratios[0] if ratios else None
        direction = "min"
    elif "dscr" in low or "обслуживания долга" in low or "debt service coverage" in low:
        metric = "dscr"
        limit = ratios[0] if ratios else None
        direction = "min"
    elif ("капитальн" in low or "capex" in low) and dollars:
        metric = "cat_max"
        num_cat = CAPEX
        limit = dollars[0]
        direction = "max"
    else:
        g_metric, g_limit, g_dir, num_cat, den_cat = _try_generic_metric(
            frag, low, ratios=ratios, dollars=dollars, percents=percents, direction=direction
        )
        if g_metric == "unknown":
            return None
        metric = g_metric
        limit = g_limit
        direction = g_dir

    if metric is None or limit is None:
        return None
    return DualLeg(metric=metric, limit=limit, direction=direction, num_cat=num_cat, den_cat=den_cat)


def _disclose_leg_index(low: str, legs: list[DualLeg]) -> int:
    snippet = None
    m = re.search(r"раскрывает\s+(.+?)\s+в качестве проверяемого", low)
    if m:
        snippet = m.group(1)
    else:
        m = re.search(
            r"отчётным показателем.{0,120}?(?:являются|является|is)\s+(.+?)(?:\.|$)",
            low,
        )
        if m:
            snippet = m.group(1)
    if not snippet:
        return 0
    probe = _infer_leg_from_fragment(snippet)
    if probe:
        for i, leg in enumerate(legs):
            if leg.metric == probe.metric and (not probe.num_cat or probe.num_cat == leg.num_cat):
                return i
    s = snippet.lower()
    if "капитальн" in s or "capex" in s:
        for i, leg in enumerate(legs):
            if leg.num_cat == CAPEX or leg.metric in {"cat_max", "capex_max"}:
                return i
    if "долг" in s or "leverage" in s or "нагрузк" in s:
        for i, leg in enumerate(legs):
            if leg.metric in {"leverage_fin_ebitda", "net_debt_ebitda"}:
                return i
    if "процент" in s or "icr" in s or "interest cover" in s:
        for i, leg in enumerate(legs):
            if leg.metric == "interest_cover":
                return i
    if "dscr" in s or "обслуживания долга" in s:
        for i, leg in enumerate(legs):
            if leg.metric == "dscr":
                return i
    return 0


def _try_parse_dual_threshold(text: str, low: str) -> Optional[tuple[str, list[DualLeg], int]]:
    """AND/OR two-leg default test. Cash-sweep OR stays on prepay_sweep_dual."""
    if (
        "досрочного погашения" in low
        or "excess cash flow" in low
        or "свободного денежного потока" in low
    ):
        return None
    join = _dual_join_from_text(low)
    if join is None:
        return None
    frags = _split_lettered_legs(text)
    if len(frags) < 2:
        return None
    legs: list[DualLeg] = []
    for frag in frags:
        leg = _infer_leg_from_fragment(frag)
        if leg is None:
            return None
        legs.append(leg)
    return join, legs, _disclose_leg_index(low, legs)


def parse_covenants(loan_text: str) -> dict[str, CovenantSpec]:
    # Prefer Article/Section 6 / Статья 6 body so 6.3 is not truncated by
    # later "Пункт 25.1" / TOC "Article V | Financial Covenants".
    cleaned = _clean_loan_text(loan_text)
    body6 = _covenant_article_body(cleaned, ("6", "VI", "6.0"), ("7", "VII"))
    if not body6:
        m = re.search(r"## Статья 6[^\n]*\s*(.+?)\n## Статья 7", cleaned, re.S | re.I)
        body6 = m.group(1) if m else cleaned
    body5 = _covenant_article_body(cleaned, ("5", "V"), ("6", "VI", "7", "VII"))

    specs: dict[str, CovenantSpec] = {}
    for clause, text in _split_clauses(body6, 6).items():
        specs[clause] = _infer_covenant(clause, text)
    for clause, text in _split_clauses(body5 or cleaned, 5).items():
        specs[clause] = _infer_covenant(clause, text)
    return specs


def _infer_covenant(clause: str, text: str) -> CovenantSpec:
    low = text.lower()
    # Ratios like 0.42x / 2.00x / 1,5x — do NOT strip every comma first
    # (Russian 1,5x must stay 1.5, not become 15x).
    ratios: list[float] = []
    for raw in re.findall(r"([\d][\d\s,.]*)\s*x\b", text, re.I):
        val = parse_numeric_token(raw)
        if val is not None:
            ratios.append(val)
    dollars: list[float] = []
    for raw in re.findall(r"\$\s*([\d][\d\s,]*(?:\.\d+)?)", text):
        val = parse_numeric_token(raw)
        if val is not None:
            dollars.append(val)
    percents: list[float] = []
    for raw in re.findall(r"([\d][\d\s,.]*)\s*%", text):
        val = parse_numeric_token(raw)
        if val is not None and 0 < val <= 100:
            percents.append(val / 100.0)
    for raw in re.findall(r"([\d][\d\s,.]*)\s*процент", text, re.I):
        val = parse_numeric_token(raw)
        if val is not None and 0 < val <= 100:
            percents.append(val / 100.0)
    direction = _infer_direction(low)
    num_cat: Optional[str] = None
    den_cat: Optional[str] = None

    metric = "unknown"
    dual_parsed = None
    sub_cats: tuple = ()
    if (
        "retained financing" in low
        or (
            "финансирован" in low
            and "уплаченные проценты" in low
            and "налог" in low
            and ("поступлен" in low or "proceeds" in low)
        )
    ):
        metric = "retained_financing"
    elif (
        "springing property rental" in low
        or (
            "арендн" in low
            and "применяется только" in low
            and ("оплату труда" in low or "payroll" in low or "% of revenue" in low)
        )
    ):
        metric = "springing_rent_cap"
    elif (
        "insurance cover linked" in low
        or (
            "страховые премии" in low
            and "капитальн" in low
            and ("если" in low or "if " in low)
            and ("не менее" in low or "at least" in low)
        )
    ):
        metric = "insurance_min_if_capex"
    elif "liquidity contribution" in low or "вклад в ликвидность" in low:
        metric = "liquidity_contribution"
    elif (
        "insurance proviso" in low
        or (
            "арендн" in low
            and "страховые премии" in low
            and ("не влечёт" in low or "само по себе" in low)
        )
    ):
        metric = "rent_cap_insurance_proviso"
    elif (
        "financing and occupancy" in low
        or "финансирование и содержание" in low
        or (
            "процентных расходов" in low
            and "арендных платежей" in low
            and "разрешённой величины" in low
        )
    ):
        metric = "financing_occupancy_max"
    elif (
        "условный лимит капиталоёмкост" in low
        or ("капитальных затрат к выручке" in low and "квартал" in low)
        or (
            "если" in low
            and "выручк" in low
            and "квартал" in low
            and ("капитальн" in low or "капиталоёмк" in low)
            and (ratios or percents)
        )
    ):
        metric = "springing_capex_over_revenue"
    elif (
        "quarterly revenue concentration" in low
        or ("any single fiscal quarter" in low and "revenue" in low)
        or (
            "выручк" in low
            and "квартал" in low
            and ("concentration" in low or "0.30" in text or (ratios and "целом" in low))
        )
    ):
        metric = "max_quarter_revenue_share"
    elif (
        ("percentage of revenue" in low or "процентов совокупной выручки" in low
         or "процентов выручки" in low)
        and ("капитальн" in low or "capital expenditure" in low or "вложения" in low)
    ):
        metric = "cat_over_cat"
        num_cat, den_cat = CAPEX, REVENUE
    elif (
        "условный лимит капитальных затрат" in low
        or ("условный лимит капитальных" in low)
        or ("если" in low and "капитальн" in low and "долговой нагрузки" in low)
    ):
        metric = "springing_capex_max"
    elif "условный лимит распределен" in low or (
        "нагрузка группы" in low and ("аффилирован" in low or "ограниченные платежи" in low)
    ):
        metric = "springing_rp_max"
    elif (
        "springing limitation on transfers" in low
        or (
            "unrestricted subsidiar" in low
            and ("transfer" in low or "sell" in low or "dispose" in low)
            and dollars
        )
    ):
        metric = "springing_unrestricted_transfer_max"
    elif "capital intensity" in low or "капиталоёмкост" in low:
        # Public P1: capex / (opex + rent). Private wording may define capex / revenue.
        if re.search(r"к\s+выручк", low) or "to revenue" in low:
            metric = "cat_over_cat"
            num_cat, den_cat = CAPEX, REVENUE
        else:
            metric = "capital_intensity"
    elif (
        "досрочного погашения" in low
        or "excess cash flow" in low
        or "свободного денежного потока" in low
    ):
        metric = "prepay_sweep_dual"
    elif (dual_parsed := _try_parse_dual_threshold(text, low)):
        metric = "dual_threshold"
    elif (
        "dscr" in low
        or "debt service coverage" in low
        or "debt-service coverage" in low
        or "покрытия долгового обслуживания" in low
        or "покрытие обслуживания долга" in low
        or "обслуживания долга" in low
    ):
        metric = "dscr"
    elif (
        "покрытия процентов" in low
        or "покрытие процентов" in low
        or "покрытия процентных" in low
        or "interest cover" in low
        or "interest coverage" in low
        or "times interest earned" in low
        or re.search(r"\bicr\b", low)
    ):
        metric = "interest_cover"
    elif "current ratio" in low or "текущей ликвидности" in low:
        metric = "current_ratio"
    elif (
        ("net debt" in low or "чистый долг" in low or "чистого долга" in low
         or "scheduled principal" in low)
        and ("ebitda" in low or "ебитда" in low)
    ):
        metric = "net_debt_ebitda"
    elif (
        (
            "чистой долговой" in low
            or "долговой нагрузки" in low
            or "net leverage" in low
            or "leverage ratio" in low
        )
        and ("ebitda" in low or "ебитда" in low)
        and "springing" not in low
    ):
        metric = "leverage_fin_ebitda"
    elif ("cover of applications" in low or "applications by sources" in low) or (
        "поступлений по финансированию" in low and "операционных и капитальных" in low
    ):
        metric = "sources_over_uses"
    elif "springing" in low or ("leverage" in low and "финансирован" in low):
        metric = "springing_leverage"
    elif (
        "на уровне группы" in low
        and ("капитальн" in low or "capex" in low)
        and dollars
        and not ratios
        and "за пределами" not in low
        and "outside the borrower" not in low
        and "ebitda" not in low
        and "ебитда" not in low
    ):
        # Consolidated group capex $ ceiling (not borrower ledger; not "outside borrower").
        metric = "group_capex_max"
    elif "капитальных затрат группы" in low or "группы к ebitda" in low:
        if (
            "за пределами" in low
            or "вне заёмщик" in low
            or "outside the borrower" in low
            or (dollars and not ratios and "ebitda" not in low and "ебитда" not in low)
        ):
            metric = "group_capex_outside"
        else:
            metric = "group_capex_over_ebitda"
    elif "неограниченным дочерн" in low or ("переданных" in low and "дочерн" in low):
        if dollars and not ratios and not percents:
            metric = "unrestricted_transfer_max"
        else:
            metric = "unrestricted_sub_transfer_ratio"
    elif "налогов и коммунальных" in low or "налоговой и коммунальной" in low:
        metric = "tax_util_over_ebitda"
    elif "совокупн" in low and "обязательств" in low and "персонал" in low:
        metric = "payroll_obligations_max"
    elif (
        "содержание помещений" in low
        and dollars
        and not ratios
        and not re.search(r"отношени[ея]", low)
        and "страховое покрытие" not in low
    ) or (
        "арендн" in low
        and "коммунал" in low
        and "страхов" in low
        and dollars
        and not ratios
        and ("совокупн" in low or "occupancy" in low)
        and not re.search(r"отношени[ея]", low)
        and "страховое покрытие" not in low
    ):
        metric = "premises_occupancy_max"
    elif "fixed overhead cover" in low or (
        "отношение" in low
        and ("ebitda" in low or "ебитда" in low)
        and "overhead" in low
    ):
        metric = "ebitda_over_fixed_overhead"
    elif "страховых премий" in low or "страховое покрытие" in low:
        metric = "insurance_over_rent_util"
    elif (
        ("квартальн" in low or "любой финансовый квартал" in low)
        and ("ebitda" in low or "ебитда" in low)
        and ("минимальн" in low or "не допускать снижения" in low or "ниже $" in low or "ниже величины" in low)
    ):
        metric = "min_quarter_ebitda"
    elif (
        ("квартальн" in low or "любой финансовый квартал" in low)
        and ("выручк" in low or "revenue" in low)
        and (
            "минимальн" in low
            or "не допускать снижения" in low
            or "не ниже" in low
            or "не менее" in low
        )
        and "ebitda" not in low
        and "ебитда" not in low
        and "четвёрт" not in low
        and "четверт" not in low
        and "q4" not in low
    ):
        metric = "min_quarter_revenue"
    elif "запас покрытия постоянных" in low or (
        "выручк" in low
        and "оплату труда" in low
        and "арендн" in low
        and "операционн" in low
        and ("вычетом" in low or "запас" in low)
    ):
        metric = "fixed_cost_cover"
    elif "вычетом капитальн" in low or "выручка за вычетом капитальных" in low:
        metric = "revenue_minus_capex"
    elif "ebitda" in low and "выручк" in low and ("рентабельн" in low or "скорректирован" in low):
        metric = "ebitda_margin"
    elif "post-personnel" in low or "после расходов на персонал" in low:
        metric = "rev_residual_margin"
        cats: list[str] = []
        if any(
            k in low
            for k in ("оплату труда", "оплата труда", "payroll", "персонал", "фот")
        ):
            cats.append(PAYROLL)
        if "налог" in low or "tax" in low:
            cats.append(TAX)
        sub_cats = tuple(cats) or (PAYROLL,)
    elif "вычетом наибольш" in low and "выручк" in low:
        metric = "revenue_minus_max_overhead"
    elif "покрытие расходов на персонал" in low or (
        "оплату труда и коммунальн" in low and re.search(r"\d+(?:\.\d+)?\s*x", text)
    ):
        metric = "revenue_over_payroll_util"
    elif "overhead line" in low or ("individual overhead" in low) or (
        "накладных расходов" in low and "наибольш" in low and "вычетом" not in low
    ):
        metric = "max_overhead_line"
    elif (
        "ebitdar" in low
        or "покрытия постоянных платежей" in low
        or (
            ("ebitda" in low or "ебитда" in low)
            and "аренд" in low
            and "процентн" in low
            and "плюс" in low
            and ("постоянн" in low or "fixed charge" in low)
        )
    ):
        metric = "ebitdar_fixed_charge"
    elif (
        "долговой корзин" in low
        or "разрешённой долговой" in low
        or "разрешенной долговой" in low
        or ("основного долга" in low and "привлеч" in low)
        or "процентные заимствования" in low
        or "interest-bearing borrowing" in low
    ):
        metric = "cat_max"
        num_cat = FINANCING
    elif (
        (
            "fiscal burden" in low
            or (
                "налог" in low
                and (
                    "уплаченные проценты" in low
                    or "процентные расходы" in low
                    or "interest paid" in low
                    or "paid interest" in low
                )
            )
        )
        and ("выручк" in low or "revenue" in low)
        and (ratios or percents)
    ):
        metric = "tax_interest_over_revenue"
    elif (
        (
            "любом отдельном финансовом квартале" in low
            or "квартальный лимит" in low
            or (
                "наибольш" in low
                and "квартал" in low
                and ("итог" in low or "величин" in low)
            )
        )
        and dollars
        and not ratios
        and "ebitda" not in low
        and "ебитда" not in low
    ):
        q_hits = [c for _, c in _category_hits(low) if c not in {REVENUE, EBITDA_TOKEN}]
        if q_hits:
            metric = "max_quarter_cat"
            num_cat = q_hits[0]
    elif "связан" in low or "related-party" in low or "аффилирован" in low:
        if re.search(r"(\d+(?:\.\d+)?)\s*x\s+.*(операционн|opex)", low):
            metric = "rp_over_opex"
        elif (
            re.search(r"(\d+(?:\.\d+)?)\s*x\s+.*(выручк|revenue)", low)
            or (
                "proportion of revenue" in low
                and (re.search(r"\d+(?:\.\d+)?\s*x", text, re.I) or percents)
            )
            or (
                percents
                and ("выручк" in low or "revenue" in low)
            )
        ):
            metric = "rp_over_revenue"
        else:
            metric = "related_party_max"
    elif "выручк" in low and ("минимальн" in low or "не ниже" in low or "не менее" in low):
        # четвертый / четвёртый (Q4). Do not match четверг (Thursday).
        if "четвёрт" in low or "четверт" in low or "q4" in low:
            metric = "revenue_q4_min"
        else:
            metric = "revenue_min"
    elif (
        ("капитальные затраты" in low or "капитальных затрат" in low)
        and ("максимальн" in low or "не превыша" in low or "не вправе" in low)
        and not re.search(r"отношени[ея]", low)
        and "ebitda" not in low
        and "ебитда" not in low
    ):
        metric = "capex_max"

    if metric == "unknown":
        g_metric, g_limit, g_dir, num_cat, den_cat = _try_generic_metric(
            text, low, ratios=ratios, dollars=dollars, percents=percents, direction=direction
        )
        if g_metric != "unknown":
            metric = g_metric
            direction = g_dir
            # generic helper returns the preferred limit; fall through to assignment too

    ratio_metrics = {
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
        "dual_threshold",
        "rev_residual_margin",
        "ebitdar_fixed_charge",
        "tax_interest_over_revenue",
    }
    limit = None
    springing_trigger = None
    dual_join = None
    dual_legs: list[DualLeg] = []
    disclose_idx = 0
    if metric in ratio_metrics and ratios:
        limit = ratios[0]
    elif metric in ratio_metrics and percents:
        limit = percents[0]
    elif dollars:
        limit = dollars[0]
    elif ratios:
        limit = ratios[0]
    elif percents:
        limit = percents[0]

    if metric == "springing_leverage":
        # Trigger is the $ financing threshold that activates the ratio test —
        # often the second dollar amount, or the one next to "превышают" / "exceed".
        trigger_m = re.search(
            r"(?:превышают|exceed(?:s|ing)?|greater than|above)\s*\$\s*([\d][\d\s,]*(?:\.\d+)?)",
            text,
            re.I,
        )
        if trigger_m:
            springing_trigger = parse_numeric_token(trigger_m.group(1))
        elif len(dollars) >= 2:
            springing_trigger = dollars[1]
        elif dollars and ratios:
            # Single $ amount is the trigger; ratio is the leverage limit
            springing_trigger = dollars[0]
        if springing_trigger is None:
            warnings.warn(
                f"SPRINGING TRIGGER UNPARSED in clause {clause} — "
                f"will leave cell INCOMPLETE (not silent COMPLIANT)",
                stacklevel=2,
            )
    elif metric == "springing_rent_cap":
        if percents:
            springing_trigger = percents[0]
        if dollars:
            limit = dollars[0]
    elif metric == "insurance_min_if_capex":
        if len(dollars) >= 2:
            springing_trigger = dollars[0]
            limit = dollars[1]
        elif dollars:
            limit = dollars[0]
        direction = "min"
    elif metric == "rent_cap_insurance_proviso":
        if dollars:
            limit = dollars[0]
        if len(dollars) >= 2:
            springing_trigger = dollars[1]
    elif metric == "springing_capex_max":
        if dollars:
            limit = dollars[0]
        if ratios:
            springing_trigger = ratios[0]
    elif metric == "springing_capex_over_revenue":
        if ratios:
            limit = ratios[0]
        if dollars:
            springing_trigger = dollars[0]
    elif metric == "springing_rp_max":
        if dollars:
            limit = dollars[0]
        if ratios:
            springing_trigger = ratios[0]
    elif metric == "springing_unrestricted_transfer_max":
        if dollars:
            limit = dollars[0]
        if ratios:
            springing_trigger = ratios[0]
    elif metric == "financing_occupancy_max" and percents:
        limit = percents[0]
    elif metric == "prepay_sweep_dual":
        lev_m = re.search(r"(?:превышает|exceeds)\s*([\d][\d\s,.]*)\s*x", text, re.I)
        dscr_m = re.search(r"(?:менее|less than|below)\s*([\d][\d\s,.]*)\s*x", text, re.I)
        if dscr_m:
            limit = parse_numeric_token(dscr_m.group(1))
        elif ratios:
            limit = ratios[-1]
        if lev_m:
            springing_trigger = parse_numeric_token(lev_m.group(1))
        elif len(ratios) >= 2:
            springing_trigger = ratios[0]
        direction = "min"
    elif metric == "dual_threshold" and dual_parsed:
        dual_join, dual_legs, disclose_idx = dual_parsed
        disc = dual_legs[disclose_idx]
        limit = disc.limit
        direction = disc.direction
        num_cat, den_cat = disc.num_cat, disc.den_cat

    trigger_metrics = {
        "springing_leverage",
        "springing_rent_cap",
        "insurance_min_if_capex",
        "springing_capex_max",
        "springing_capex_over_revenue",
        "springing_rp_max",
        "springing_unrestricted_transfer_max",
    }
    needs_trigger = metric in trigger_metrics and springing_trigger is None
    if (
        not needs_trigger
        and _has_springing_proviso(low)
        and springing_trigger is None
        and metric
        not in trigger_metrics
        | {
            "rent_cap_insurance_proviso",
            "leverage_fin_ebitda",
            "net_debt_ebitda",
            "ebitda_margin",
            "related_party_max",
            "unknown",
        }
    ):
        needs_trigger = True
        warnings.warn(
            f"Clause {clause} has proviso/springing language but no $ trigger — "
            f"cell will be INCOMPLETE (not a guessed COMPLIANT)",
            stacklevel=2,
        )

    if metric != "unknown" and limit is None and metric not in {"current_ratio"}:
        warnings.warn(
            f"Unparseable numeric limit for clause {clause} metric={metric} — "
            f"cell will be left INCOMPLETE (not a fabricated BREACH)",
            stacklevel=2,
        )

    # Proviso language ("составляет не менее $trigger") must not flip a ceiling test to min.
    if metric in {
        "springing_capex_over_revenue",
        "springing_capex_max",
        "springing_rp_max",
        "springing_unrestricted_transfer_max",
        "group_capex_max",
        "group_capex_outside",
        "max_quarter_cat",
        "max_quarter_revenue_share",
    }:
        direction = "max"

    return CovenantSpec(
        clause=clause,
        text=text,
        limit=limit,
        direction=direction,
        metric=metric,
        springing_trigger=springing_trigger,
        num_cat=num_cat,
        den_cat=den_cat,
        needs_trigger=needs_trigger or (metric == "springing_leverage" and springing_trigger is None),
        dual_join=dual_join,
        dual_legs=dual_legs,
        disclose_idx=disclose_idx,
        sub_cats=sub_cats,
    )


def parse_group_capex(text: str) -> Optional[float]:
    """Extract group capex additions from consolidated PPE note."""
    if not text:
        return None
    m_start = re.search(
        r"Net book value at the beginning of the year\s*\|\s*\$?\s*([\d,]+(?:\.\d+)?)",
        text,
        re.I,
    )
    m_end = re.search(
        r"Net book value at the end of the year\s*\|\s*\$?\s*([\d,]+(?:\.\d+)?)",
        text,
        re.I,
    )
    m_dep = re.search(
        r"Depreciation charge for the year\s*\|\s*\$?\s*([\d,]+(?:\.\d+)?)",
        text,
        re.I,
    )
    if not (m_start and m_end and m_dep):
        # Alternate markdown table row: |Label|$amount|
        m_start = re.search(
            r"\|Net book value at the beginning of the year\|\$([\d,]+(?:\.\d+)?)\|",
            text,
            re.I,
        )
        m_end = re.search(
            r"\|Net book value at the end of the year\|\$([\d,]+(?:\.\d+)?)\|",
            text,
            re.I,
        )
        m_dep = re.search(
            r"\|Depreciation charge for the year\|\$([\d,]+(?:\.\d+)?)\|",
            text,
            re.I,
        )
    if m_start and m_end and m_dep:
        start = float(m_start.group(1).replace(",", ""))
        end = float(m_end.group(1).replace(",", ""))
        dep = float(m_dep.group(1).replace(",", ""))
        return end - start + dep

    # Private-pack consolidated FS: mashed PPE row + P&L depreciation
    ppe = re.search(
        r"Property,\s*plant\s*and\s*equipment.{0,500}?\|\$([\d,]+)[^\n]*\|\$([\d,]+)",
        text,
        re.I,
    )
    dep_m = re.search(
        r"Depreciation and amortisation\|?\(?\$([\d,]+(?:\.\d+)?)\)?",
        text,
        re.I,
    )
    if not dep_m:
        # Mashed P&L cell: "Depreciation and amortisation Operating profit (EBIT)…|($20,801,000)"
        dep_m = re.search(
            r"Depreciation and amortisation.{0,200}?\(?\$([\d,]+(?:\.\d+)?)\)?",
            text,
            re.I,
        )
    if ppe and dep_m:
        end = float(ppe.group(1).replace(",", ""))
        start = float(ppe.group(2).replace(",", ""))
        dep = float(dep_m.group(1).replace(",", ""))
        return end - start + dep
    return None


def _first_dollar_after(label: str, text: str) -> Optional[float]:
    m = re.search(rf"{label}.{{0,240}}?\$([\d,]+(?:\.\d+)?)", text, re.I)
    if not m:
        return None
    return float(m.group(1).replace(",", ""))


def parse_group_leverage(text: str) -> Optional[float]:
    """Group interest-bearing debt / (EBIT + D&A) from consolidated annual report."""
    if not text:
        return None
    lt = _first_dollar_after(r"Long-term borrowings", text)
    st = _first_dollar_after(r"Short-term borrowings", text)
    lease_nc = _first_dollar_after(r"Lease liabilities \(non-current\)", text)
    lease_c = _first_dollar_after(r"Lease liabilities \(current\)", text)
    ebit = _first_dollar_after(r"Operating profit \(EBIT\)", text)
    da_m = re.search(
        r"Depreciation and amortisation\|?\(?\$([\d,]+(?:\.\d+)?)\)?",
        text,
        re.I,
    )
    if not da_m:
        da_m = re.search(
            r"Depreciation and amortisation.{0,200}?\(?\$([\d,]+(?:\.\d+)?)\)?",
            text,
            re.I,
        )
    if lt is None or st is None or ebit is None or not da_m:
        return None
    da = float(da_m.group(1).replace(",", ""))
    ebitda_g = ebit + da
    if ebitda_g <= 0:
        return None
    debt = lt + st + (lease_nc or 0.0) + (lease_c or 0.0)
    return debt / ebitda_g


def _company_tokens(name: str) -> set[str]:
    n = name.lower()
    n = re.sub(r"[^a-z0-9а-яё]+", " ", n)
    return {t for t in n.split() if len(t) > 3 and t not in {"jsc", "llp", "llc", "corp", "ltd"}}


def doc_mentions_company(markdown: str, company: str) -> bool:
    if not company:
        return False
    tokens = _company_tokens(company)
    if not tokens:
        return False
    low = markdown.lower()
    hits = sum(1 for t in tokens if t in low)
    return hits >= max(2, len(tokens) - 1)


def doc_mentions_company_phrase(markdown: str, company: str) -> bool:
    """Full normalised borrower name (not just shared sector tokens).

    Token overlap alone binds every 'Grain Holdings' FS to every grain borrower.
    """
    phrase = normalize_party(company)
    if not phrase or len(phrase.split()) < 2:
        return doc_mentions_company(markdown, company)
    return phrase in normalize_party(markdown)


def parse_kyc_related(kyc_text: str) -> tuple[float, list[str]]:
    thr = 20.0
    m = THRESHOLD_RE.search(kyc_text)
    if m:
        thr = float(m.group(1))
    parties: list[str] = []
    seen: set[str] = set()

    def _add(name: str) -> None:
        name = name.strip().strip('"').strip("«»").strip()
        key = normalize_party(name)
        if key and key not in seen:
            seen.add(key)
            parties.append(name)

    for org, pct in OWNERSHIP_RE.findall(kyc_text):
        if float(pct) >= thr:
            _add(org)
    for rx in (AFFILIATE_RU_RE, AFFILIATE_EN_RE):
        for name in rx.findall(kyc_text):
            _add(name)
    return thr, parties


def parse_unrestricted_subs(kyc_text: str) -> list[str]:
    if not kyc_text:
        return []
    found = []
    for m in re.finditer(
        r"Неограниченн\w+\s+дочерн\w+[^:]*:\s*([^\n]+)",
        kyc_text,
        re.I,
    ):
        for part in re.split(r"[,;]", m.group(1)):
            name = part.strip(" .")
            if len(name) > 3:
                found.append(name)
    return found


CAPITAL_HOLDING_RE = re.compile(
    r"\b([\w\"«»\-]+(?:\s+[\w\"«»\-]+){0,4}\s+"
    r"(?:Capital(?:\s+(?:Partners|Advisers|Advisors))?|Holding(?:\s+Group)?|"
    r"Holdings|Management\s+Company))\b",
    re.I,
)
_VENDOR_STYLE_RE = re.compile(
    r"\b(supply|uniforms?|landscaping|advisory services supply|waste|site|"
    r"janitorial|stationery|payroll|printing|property(?:\s+management)?|"
    r"insurance|water|decommissioning|microwave|fibre|fiber|radio|"
    r"fieldops|network services)\b",
    re.I,
)


def infer_related_from_counterparties(
    company: str,
    counterparties: list[str],
    existing: list[str],
) -> list[str]:
    """When KYC names are missing, infer holdco vehicles — not operating vendors.

    Structural heuristic (not public-set name lists):
    - Legal style Capital / Holdings / Holding Group / Management Company
    - Capital / Management Co may infer without borrower tokens (public P2)
    - Plain *Holdings still needs borrower token overlap
    - Skip vendor/site/waste/property-management style names
    - Bare "* Management" (TowerCo Site Management) is not a holdco
    """
    if existing:
        return existing
    tokens = _company_tokens(company)
    inferred: list[str] = []
    for cp in counterparties:
        if _VENDOR_STYLE_RE.search(cp):
            continue
        m = CAPITAL_HOLDING_RE.search(cp)
        if not m:
            continue
        name = m.group(1).strip()
        low = name.lower()
        is_holdco = bool(
            re.search(
                r"\b(capital(?:\s+(?:partners|advisers|advisors))?|holding group|management\s+company)\b",
                low,
            )
        )
        is_holdings_only = bool(re.search(r"\bholdings\b", low)) and not is_holdco
        overlap = bool(tokens & set(re.findall(r"[a-zа-яё]{4,}", low)))
        # Capital / Management Co may lack borrower tokens (public P2 Zhetysu Capital).
        # Plain *Holdings still needs overlap so vendor "X Holdings Supply" stays out.
        if is_holdco or (is_holdings_only and overlap):
            inferred.append(name)
    out = []
    seen = set()
    for n in inferred:
        key = normalize_party(n)
        if key and key not in seen:
            seen.add(key)
            out.append(n)
    return out


def is_unrestricted_sub(counterparty: str, unrestricted: list[str]) -> bool:
    if any(party_match(counterparty, [u]) for u in unrestricted):
        return True
    # Structural: asset-transfer counterparty styled as Holdings (security package
    # carve-out) but not as "* Assets *" (typically still restricted).
    low = counterparty.lower()
    if re.search(r"\bholdings\b", low) and not re.search(r"\bassets\b", low):
        if re.search(r"\b(llp|jsc|llc|ltd|inc|ao|too)\b", low):
            return True
    return False


def normalize_party(name: str) -> str:
    n = name.lower()
    n = n.replace("l.l.p.", "llp").replace("l.l.p", "llp")
    n = re.sub(r"[^a-z0-9а-яё]+", " ", n)
    n = re.sub(r"\s+", " ", n).strip()
    n = re.sub(r"\b(llp|jsc|llc|inc|ltd|ao|too)\b", "", n).strip()
    return n


def party_match(counterparty: str, related: list[str]) -> bool:
    """Match ledger CP to a KYC-named related party.

    Subset / whole-name only — do not treat 'Taraz Digital Ventures' as
    'Taraz Digital Holdings' via shared geo+sector tokens.
    """
    cp = normalize_party(counterparty)
    if not cp:
        return False
    stop = {"group", "company", "co", "the"}
    for r in related:
        rn = normalize_party(r)
        if not rn:
            continue
        if rn == cp:
            return True
        # Whole-name containment on token boundaries (L.L.P. vs extra branch suffix).
        if f" {rn} " in f" {cp} " or f" {cp} " in f" {rn} ":
            return True
        rt, ct = set(rn.split()) - stop, set(cp.split()) - stop
        if rt and (rt <= ct or ct <= rt):
            return True
    return False


def _kyc_quality(md: str) -> int:
    """Prefer a real KYC dossier over a longer FS that merely cites KYC."""
    if not md:
        return -1
    score = 0
    head = md[:2000]
    if re.search(r"Досье\s+[«\"]Знай своего клиента", head):
        score += 100
    if re.search(r"know your customer", head, re.I):
        score += 80
    if OWNERSHIP_RE.search(md):
        score += 40
    if AFFILIATE_RU_RE.search(md) or AFFILIATE_EN_RE.search(md):
        score += 40
    if (
        "Примечания к финансовой отчётности" in head
        or "основа подготовки" in md[:2500].lower()
    ):
        score -= 80
    return score


def assemble_borrowers(
    docs: list[Document], account_to_scenario: dict[str, str]
) -> dict[str, BorrowerPack]:
    packs: dict[str, BorrowerPack] = {}
    for acc, sid in account_to_scenario.items():
        packs[sid] = BorrowerPack(scenario_id=sid, account_id=acc)

    for doc in docs:
        for acc in doc.accounts:
            sid = account_to_scenario.get(acc)
            if not sid:
                continue
            pack = packs[sid]
            pack.docs.append(doc)
            if doc.kind == "loan" and not doc.obsolete:
                year = _loan_year(doc.markdown)
                prev_year = _loan_year(pack.loan_text) if pack.loan_text else 0
                if year >= prev_year and len(doc.markdown) >= len(pack.loan_text) * 0.9:
                    pack.loan_text = doc.markdown
            elif doc.kind == "kyc":
                if _kyc_quality(doc.markdown) > _kyc_quality(pack.kyc_text) or (
                    _kyc_quality(doc.markdown) == _kyc_quality(pack.kyc_text)
                    and len(doc.markdown) > len(pack.kyc_text)
                ):
                    pack.kyc_text = doc.markdown
            elif doc.kind == "auditor_final":
                if len(doc.markdown) > len(pack.auditor_final):
                    pack.auditor_final = doc.markdown
            elif doc.kind == "auditor_aup":
                pack.auditor_final = (pack.auditor_final + "\n" + doc.markdown).strip()
            elif doc.kind == "auditor_interim":
                pack.auditor_interim = (pack.auditor_interim + "\n" + doc.markdown).strip()
            elif "переклассифицирована для целей соблюдения" in doc.markdown and doc.kind == "other":
                pack.auditor_final = (pack.auditor_final + "\n" + doc.markdown).strip()

    for pack in packs.values():
        if pack.loan_text:
            pack.covenants = parse_covenants(pack.loan_text)
            cm = re.search(r"между\s+\*\*([^*]+)\*\*", pack.loan_text)
            if not cm:
                cm = re.search(r"between\s+\*\*([^*]+)\*\*", pack.loan_text, re.I)
            if cm:
                pack.company = cm.group(1).strip()
        if pack.kyc_text:
            thr, parties = parse_kyc_related(pack.kyc_text)
            pack.ownership_threshold = thr
            pack.related_parties = parties
            pack.unrestricted_subs = parse_unrestricted_subs(pack.kyc_text)

    # KYC docs sometimes omit ACC-; attach by company name
    for doc in docs:
        if doc.kind != "kyc":
            continue
        for pack in packs.values():
            if pack.kyc_text:
                continue
            if pack.company and doc_mentions_company(doc.markdown, pack.company):
                pack.kyc_text = doc.markdown
                pack.docs.append(doc)
                thr, parties = parse_kyc_related(doc.markdown)
                pack.ownership_threshold = thr
                pack.related_parties = parties
                pack.unrestricted_subs = parse_unrestricted_subs(doc.markdown)

    # Link group / consolidated reports by company name mention.
    # Loans often say "консолидированной Группы" — that is not a PPE note.
    for doc in docs:
        if doc.kind == "loan":
            continue
        low = doc.markdown.lower()
        head = low[:2500]
        if (
            "consolidated annual report" not in low
            and "consolidated financial statements" not in low
            and "консолидированн" not in head
            and not ("consolidated" in head)
        ):
            continue
        for pack in packs.values():
            if not pack.company:
                continue
            if not doc_mentions_company_phrase(doc.markdown, pack.company):
                continue
            gc = parse_group_capex(doc.markdown)
            gl = parse_group_leverage(doc.markdown)
            if gc is not None:
                pack.group_capex_usd = gc
                pack.group_text = doc.markdown
            elif len(doc.markdown) > len(pack.group_text):
                pack.group_text = doc.markdown
            if gl is not None:
                pack.group_leverage = gl
    return packs
