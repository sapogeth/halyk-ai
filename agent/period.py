"""Fiscal-period and ledger discovery (no hard-coded year paths)."""
from __future__ import annotations

import re
import warnings
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Optional


@dataclass(frozen=True)
class FiscalPeriod:
    """Covenant FY window derived from ledger dates / loan text."""

    year_start: str  # YYYY-MM-DD
    year_end: str
    q4_start: str

    @property
    def year(self) -> int:
        return int(self.year_start[:4])


def discover_ledger(dataset_dir: Path) -> Path:
    """Find master ledger CSV; prefer master_ledger*.csv, else *ledger*.csv."""
    dataset_dir = Path(dataset_dir)
    candidates = sorted(dataset_dir.glob("master_ledger*.csv"))
    if not candidates:
        candidates = sorted(dataset_dir.glob("*ledger*.csv"))
    if not candidates:
        raise FileNotFoundError(
            f"No ledger CSV found under {dataset_dir} "
            f"(expected master_ledger*.csv or *ledger*.csv)"
        )
    if len(candidates) > 1:
        # Prefer the one with the most recent year suffix if present
        def key(p: Path):
            m = re.search(r"(\d{4})", p.stem)
            return (int(m.group(1)) if m else 0, p.name)

        candidates = sorted(candidates, key=key, reverse=True)
        warnings.warn(
            f"Multiple ledger files found; using {candidates[0].name}",
            stacklevel=2,
        )
    return candidates[0]


def _parse_iso(d: str) -> Optional[date]:
    try:
        return datetime.strptime(d[:10], "%Y-%m-%d").date()
    except (ValueError, TypeError):
        return None


def derive_period_from_dates(dates: list[str]) -> FiscalPeriod:
    """Derive FY + Q4 cutover from observed ledger dates."""
    parsed = [p for p in (_parse_iso(d) for d in dates) if p is not None]
    if not parsed:
        warnings.warn(
            "No parseable ledger dates; falling back to calendar year of today",
            stacklevel=2,
        )
        y = date.today().year
        return FiscalPeriod(f"{y}-01-01", f"{y}-12-31", f"{y}-10-01")

    # Prefer the modal calendar year among ledger rows
    years: dict[int, int] = {}
    for d in parsed:
        years[d.year] = years.get(d.year, 0) + 1
    year = max(years.items(), key=lambda kv: kv[1])[0]
    year_start = f"{year}-01-01"
    year_end = f"{year}-12-31"
    # Q4 = Oct–Dec of that fiscal year (standard calendar FY)
    q4_start = f"{year}-10-01"
    return FiscalPeriod(year_start, year_end, q4_start)


def derive_period_from_loan(loan_text: str, fallback: FiscalPeriod) -> FiscalPeriod:
    """If loan states an explicit covenant period, honour its end year."""
    if not loan_text:
        return fallback
    m = re.search(
        r"Ковенантного периода с\s+(\d{4}-\d{2}-\d{2})\s+по\s+(\d{4}-\d{2}-\d{2})",
        loan_text,
        re.I,
    )
    if not m:
        m = re.search(
            r"covenant period.*?(\d{4}-\d{2}-\d{2}).*?(\d{4}-\d{2}-\d{2})",
            loan_text,
            re.I | re.S,
        )
    if not m:
        return fallback
    start, end = m.group(1), m.group(2)
    y = int(end[:4])
    return FiscalPeriod(start, end, f"{y}-10-01")
