#!/usr/bin/env python3
"""Lightweight smoke checks for the covenant agent (does not alter submission schema)."""
from __future__ import annotations

import json
import sys
import tempfile
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent.categories import MARKETING, OPEX, classify_row
from agent.documents import (
    CovenantSpec,
    TXN_ID_RE,
    parse_covenants,
    parse_numeric_token,
    scenario_from_txn_id,
)
from agent.evaluate import evaluate_covenant
from agent.ledger import (
    RECLASS_CP_PREFIX_LEN,
    Txn,
    covenant_opex,
    counterparty_prefix_match,
    parse_auditor_adjustments,
)
from agent.period import discover_ledger, derive_period_from_dates
from agent.pipeline import run_agent, score_submission


def main() -> int:
    ds = ROOT / "data/agentic-bank-public"
    failures: list[str] = []

    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        sub = run_agent(ds)
    gt = json.loads((ds / "ground_truth.json").read_text(encoding="utf-8"))
    report = score_submission(sub, gt)
    if report["total"] < 35.999:
        failures.append(f"score {report['total']} / {report['cells']} (want 36/36)")

    allowed = {"status", "actual", "evidence_txn_id"}
    for sid, cells in sub["answers"].items():
        for clause, cell in cells.items():
            extra = set(cell) - allowed
            if extra:
                failures.append(f"schema {sid}/{clause} extra keys {extra}")

    # Marketing EN + RU must not inflate covenant opex
    for desc in (
        "Outdoor advertising billboard",
        "Рекламная кампания Q1",
        "promo campaign launch",
        "ads placement — radio",
    ):
        if classify_row(desc, -100.0) != MARKETING:
            failures.append(f"marketing classify miss: {desc!r} -> {classify_row(desc, -100.0)}")
    opex = covenant_opex(
        [
            Txn("TXN-P1-0001", "2025-01-01", "A", "C", "m", -100, "USD", -100, MARKETING),
            Txn("TXN-T1-0002", "2025-01-01", "A", "C", "o", -50, "USD", -50, OPEX),
        ]
    )
    if abs(opex - 50.0) > 1e-9:
        failures.append(f"marketing leaked into opex ({opex})")

    # Generalized txn / scenario IDs
    if scenario_from_txn_id("TXN-T2-0001") != "T2":
        failures.append("T2 scenario parse failed")
    if scenario_from_txn_id("TXN-9001-0036") is not None:
        failures.append("numeric-prefix noise should not be a scenario")
    if not TXN_ID_RE.fullmatch("TXN-B4-0026"):
        failures.append("TXN_ID_RE miss on B4")

    # Springing trigger parsed from text (not hard-coded)
    spring_text = (
        "Пункт 6.1 Springing Drawdown Leverage Test. Ограничение отношения "
        "поступлений по финансированию к EBITDA величиной 1.70x применяется "
        "только при условии, что совокупные поступления по финансированию "
        "превышают $4,000,000.00."
    )
    # Minimal loan wrapper so parse_covenants finds 6.1
    loan = (
        "## Статья 6. Финансовые ковенанты\n"
        + spring_text
        + "\nПункт 6.2 test\n## Статья 7\n"
    )
    specs = parse_covenants(loan)
    if not specs.get("6.1") or specs["6.1"].springing_trigger != 4_000_000.0:
        failures.append(f"springing trigger parse failed: {specs.get('6.1')}")

    # Interim markers → no reclass
    interim = (
        "Ведомость содержит вопросы по классификации. Результаты промежуточного этапа "
        "не являются окончательными. Операция TXN-P1-0001, первоначально учтённая как "
        "Операционные расходы, переклассифицирована для целей соблюдения ковенантов как "
        "Капитальные затраты."
    )
    adj = parse_auditor_adjustments(interim)
    if adj.reclass or adj.reclass_by_cp_amt:
        failures.append("interim produced reclass")

    interim_en = (
        "Interim worksheet — preliminary findings, not final. "
        "Transaction TXN-T1-0001 originally recorded as Operating expenses "
        "reclassified for covenant purposes as Capex."
    )
    # EN interim should at least be detected as interim by is_interim; reclass
    # patterns are RU-shaped so reclass empty is expected either way.
    from agent.documents import is_interim_auditor_text

    if not is_interim_auditor_text(interim_en):
        failures.append("EN interim marker not detected")

    # Ledger discovery + period derivation
    led = discover_ledger(ds)
    if "ledger" not in led.name.lower():
        failures.append(f"bad ledger discovery: {led}")
    period = derive_period_from_dates(["2025-01-15", "2025-12-01", "2025-06-01"])
    if period.q4_start != "2025-10-01" or period.year_end != "2025-12-31":
        failures.append(f"bad period derivation: {period}")

    # Empty documents dir should not crash / invent answers
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        (td_path / "documents").mkdir()
        # Copy discovered ledger name pattern
        (td_path / led.name).write_text(led.read_text(encoding="utf-8"), encoding="utf-8")
        (td_path / "submission_template.json").write_text(
            (ds / "submission_template.json").read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        empty_sub = run_agent(td_path, cache_dir=td_path / "_cache")
        filled = sum(
            1
            for cells in empty_sub["answers"].values()
            for cell in cells.values()
            if cell.get("status") in {"BREACH", "COMPLIANT"}
        )
        if filled:
            failures.append(f"empty docs filled {filled} cells")
        for sid, cells in empty_sub["answers"].items():
            for clause, cell in cells.items():
                if cell.get("status") is not None or cell.get("actual") is not None:
                    failures.append(f"empty-docs left a filled field {sid}/{clause}: {cell}")
                    break

    # Honest metadata defaults
    if "deterministic" not in (sub.get("model") or "").lower() and "pdf-inspector" not in (
        sub.get("model") or ""
    ).lower():
        failures.append(f"model metadata not honest: {sub.get('model')}")

    # No hidden GT-copy oracle on the scoring CLI
    cli_src = (ROOT / "run_agent.py").read_text(encoding="utf-8")
    if "dev-gt-oracle" in cli_src or "dev_gt_oracle" in cli_src or "gt-oracle" in cli_src:
        failures.append("GT oracle path still present in run_agent.py")

    # Decimal-comma ratio must not become 15x
    if parse_numeric_token("1,5") != 1.5:
        failures.append(f"parse_numeric_token(1,5)={parse_numeric_token('1,5')!r} want 1.5")
    comma_loan = (
        "## Статья 6. Финансовые ковенанты\n"
        "Пункт 6.1 Коэффициент покрытия процентов не менее 1,5x.\n"
        "Пункт 6.2 test\n## Статья 7\n"
    )
    comma_specs = parse_covenants(comma_loan)
    if not comma_specs.get("6.1") or comma_specs["6.1"].limit != 1.5:
        failures.append(f"decimal-comma ratio parsed as {comma_specs.get('6.1')}")

    # Q4 without ё (четвертый, not четверг)
    q4_loan = (
        "## Статья 6. Финансовые ковенанты\n"
        "Пункт 6.1 Минимальная выручка за четвертый квартал не менее $3,500,000.00.\n"
        "Пункт 6.2 test\n## Статья 7\n"
    )
    q4_specs = parse_covenants(q4_loan)
    if not q4_specs.get("6.1") or q4_specs["6.1"].metric != "revenue_q4_min":
        failures.append(f"Q4 без ё not classified: {q4_specs.get('6.1')}")

    # Missing springing $ trigger → INCOMPLETE, not silent COMPLIANT
    sprung = CovenantSpec("6.1", "springing leverage test", 1.7, "max", "springing_leverage", None)
    sprung_ans = evaluate_covenant(sprung, [])
    if not sprung_ans.incomplete:
        failures.append("missing springing trigger should be incomplete, not COMPLIANT")

    # Unparseable limit → INCOMPLETE, not fabricated BREACH
    no_lim = CovenantSpec("6.1", "capital intensity", None, "max", "capital_intensity", None)
    no_lim_ans = evaluate_covenant(no_lim, [])
    if not no_lim_ans.incomplete or no_lim_ans.status is not None:
        failures.append(f"unparseable limit should be incomplete: {no_lim_ans}")

    # Pipeline vs ledger share one CP prefix length
    if RECLASS_CP_PREFIX_LEN != 15:
        failures.append(f"RECLASS_CP_PREFIX_LEN={RECLASS_CP_PREFIX_LEN} want 15")
    if not counterparty_prefix_match("Tien Shan Advisory Bureau", "Tien Shan Advisory Bureau LLP"):
        failures.append("CP prefix match failed on known auditor counterparty")

    if failures:
        print("SMOKE FAIL")
        for f in failures:
            print(" -", f)
        return 1

    print(f"SMOKE OK — public score {report['total']} / {report['cells']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
