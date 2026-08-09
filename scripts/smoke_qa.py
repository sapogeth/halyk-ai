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

from agent.categories import (
    CAPEX,
    CONSULTING,
    FINANCING,
    INTEREST,
    MARKETING,
    OPEX,
    PAYROLL,
    RENT,
    REVENUE,
    TAX,
    classify_row,
)
from agent.documents import (
    CovenantSpec,
    Document,
    TXN_ID_RE,
    _classify_kind,
    _infer_direction,
    doc_mentions_company_phrase,
    infer_related_from_counterparties,
    is_obsolete_document,
    parse_group_capex,
    party_match,
    parse_covenants,
    parse_kyc_related,
    parse_numeric_token,
    scenario_from_txn_id,
)
from agent.ocr import needs_ocr, tesseract_available
from agent.evaluate import evaluate_covenant
from agent.ledger import (
    RECLASS_CP_PREFIX_LEN,
    Txn,
    covenant_opex,
    counterparty_prefix_match,
    infer_fx_from_ledger,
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
        "Приобретение клиентов — Q2 campaign",
        "жарнама кампаниясы",
    ):
        if classify_row(desc, -100.0) != MARKETING:
            failures.append(f"marketing classify miss: {desc!r} -> {classify_row(desc, -100.0)}")
    if classify_row("Приобретение основных средств — линия", -100.0) != CAPEX:
        failures.append(
            f"capex family miss: {classify_row('Приобретение основных средств — линия', -100.0)}"
        )
    if classify_row("PPE additions — new line", -100.0) != CAPEX:
        failures.append(f"ppe family miss: {classify_row('PPE additions — new line', -100.0)}")
    if classify_row("5G radio access network equipment purchase", -100.0) != CAPEX:
        failures.append("RAN equipment purchase should be CAPEX (not OTHER)")
    if classify_row("Network operations and maintenance — full year", -100.0) != OPEX:
        failures.append("network O&M should be OPEX")
    if classify_row("Начисление ФОТ за декабрь", -100.0) != PAYROLL:
        failures.append("ФОТ should classify as payroll")
    if classify_row("Employer social contributions Q2", -100.0) != TAX:
        failures.append("social contributions should classify as tax (not leftover OTHER)")
    if classify_row("Ordinary-course management advisory fees", -100.0) != CONSULTING:
        failures.append("advisory fees (plural) should be consulting")
    if is_obsolete_document(
        "SUPERSEDED — PRIOR-YEAR AGREEMENT (2024). NOT OPERATIVE.\n# CREDIT AGREEMENT\n"
    ) is False:
        failures.append("EN superseded stamp should be obsolete")
    if is_obsolete_document("CREDIT AGREEMENT Dated as of 1 January 2025\nArticle V"):
        failures.append("current EN credit agreement should not be obsolete")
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
    if scenario_from_txn_id("TXN-KC-CAP-29") != "KC":
        failures.append("KC category-style txn parse failed")
    if scenario_from_txn_id("TXN-9001-0036") is not None:
        failures.append("numeric-prefix noise should not be a scenario")
    if not TXN_ID_RE.fullmatch("TXN-B4-0026"):
        failures.append("TXN_ID_RE miss on B4")
    if not TXN_ID_RE.fullmatch("TXN-KC-FIN-19"):
        failures.append("TXN_ID_RE miss on KC-FIN")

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

    en_loan = (
        "## Article V — Financial Covenants\n"
        "**Section 5.1 Springing Limitation on Transfers to Unrestricted Subsidiaries.** "
        "when its Net Leverage Ratio exceeds 2.50x, transfers exceed $500,000.00.\n"
        "**Section 5.2 Maximum Net Debt Leverage.** Net Debt less scheduled principal "
        "repayments over EBITDA shall not exceed 3.00x.\n"
        "**Section 5.3 Maximum Quarterly Revenue Concentration.** Revenue in any single "
        "fiscal quarter shall not exceed 0.30x of Revenue for the period as a whole.\n"
        "## Article VI — Negative Undertakings\n"
    )
    en_specs = parse_covenants(en_loan)
    if en_specs.get("5.1") is None or en_specs["5.1"].metric != "springing_unrestricted_transfer_max":
        failures.append(f"EN 5.1 parse failed: {en_specs.get('5.1')}")
    elif en_specs["5.1"].limit != 500_000.0 or en_specs["5.1"].springing_trigger != 2.5:
        failures.append(f"EN 5.1 limit/trigger: {en_specs['5.1']}")
    if not en_specs.get("5.2") or en_specs["5.2"].metric != "net_debt_ebitda":
        failures.append(f"EN 5.2 parse failed: {en_specs.get('5.2')}")
    if not en_specs.get("5.3") or en_specs["5.3"].metric != "max_quarter_revenue_share":
        failures.append(f"EN 5.3 parse failed: {en_specs.get('5.3')}")

    priv_loan = (
        "## Статья 6. Финансовые ковенанты\n"
        "Пункт 6.2 Minimum Retained Financing Proceeds. Совокупные поступления по "
        "финансированию, уменьшенные на уплаченные проценты и уплаченные налоги, "
        "должны составлять не менее $10,000,000.00.\n"
        "Пункт 6.3 Capital Expenditure Limitation (Percentage of Revenue). "
        "Капитальные вложения не превышали 80 процентов совокупной выручки.\n"
        "## Статья 7\n"
    )
    priv_specs = parse_covenants(priv_loan)
    if not priv_specs.get("6.2") or priv_specs["6.2"].metric != "retained_financing":
        failures.append(f"retained financing parse: {priv_specs.get('6.2')}")
    if not priv_specs.get("6.3") or priv_specs["6.3"].metric != "cat_over_cat":
        failures.append(f"capex % revenue parse: {priv_specs.get('6.3')}")
    elif abs((priv_specs["6.3"].limit or 0) - 0.80) > 1e-9:
        failures.append(f"capex % revenue limit: {priv_specs['6.3'].limit}")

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

    # Novel archetypes: DSCR, % of revenue (not only x / $)
    dscr_loan = (
        "## Статья 6. Финансовые ковенанты\n"
        "Пункт 6.1 Minimum DSCR / debt service coverage ratio of at least 1.25x.\n"
        "Пункт 6.2 Related-party payments shall not exceed 5% of revenue.\n"
        "## Статья 7\n"
    )
    dscr_specs = parse_covenants(dscr_loan)
    if not dscr_specs.get("6.1") or dscr_specs["6.1"].metric != "dscr" or dscr_specs["6.1"].limit != 1.25:
        failures.append(f"DSCR parse failed: {dscr_specs.get('6.1')}")
    if dscr_specs["6.1"].direction != "min":
        failures.append(f"DSCR direction should be min: {dscr_specs['6.1'].direction}")
    if (
        not dscr_specs.get("6.2")
        or dscr_specs["6.2"].metric != "rp_over_revenue"
        or abs((dscr_specs["6.2"].limit or 0) - 0.05) > 1e-9
    ):
        failures.append(f"% of revenue parse failed: {dscr_specs.get('6.2')}")

    # Auditor paraphrases (составляет около / в пользу / EN reclass)
    para = (
        "Сумма составляет около $250,000.00, выплаченная в пользу Acme Advisory LLP, "
        "первоначально учтённая как Консультационные услуги, переквалифицирована для целей "
        "соблюдения ковенантов как Операционные расходы."
    )
    para_adj = parse_auditor_adjustments(para)
    if not para_adj.reclass_by_cp_amt:
        failures.append("paraphrase reclass_by_cp_amt missed составляет около / в пользу")
    en_re = (
        "Transaction TXN-T2-0001 originally recorded as Consulting "
        "reclassified for covenant purposes as Operating expenses."
    )
    en_adj = parse_auditor_adjustments(en_re)
    if "TXN-T2-0001" not in en_adj.reclass:
        failures.append(f"EN reclass missed: {en_adj.reclass}")

    # Inequality direction from text (wrong direction zeroes the cell)
    if _infer_direction("shall not exceed 2.00x / не превышать 2.00x") != "max":
        failures.append("not exceed / не превышать should be max")
    if _infer_direction("at least 1.50x / не ниже 1.50x") != "min":
        failures.append("at least / не ниже should be min")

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

    # OCR fallback is optional: empty/scanned triggers, missing tesseract must not crash
    if not needs_ocr("", "scanned", [1, 2, 3]):
        failures.append("needs_ocr should trigger on empty+scanned")
    if not needs_ocr("   ", "image_based", None):
        failures.append("needs_ocr should trigger on blank markdown")
    if needs_ocr("# Loan agreement\nСтатья 6", "text", None):
        failures.append("needs_ocr should not trigger on native text extract")
    # Public scan exists; agent must still score 36/36 without tesseract
    _ = tesseract_available()

    # FX: documented EUR/USD rate text + high-confidence ledger inference (≥2 pairs)
    fx_txt = "Applied exchange rate EUR/USD = 1.08 for covenant testing."
    fx_adj = parse_auditor_adjustments(fx_txt)
    if not fx_adj.fx_rates or abs(fx_adj.fx_rates[0][1] - 1.08) > 1e-9:
        failures.append(f"EUR/USD text rate missed: {fx_adj.fx_rates}")
    fx_eq = parse_auditor_adjustments("1 EUR = $1.14. Указанные курсы применяются на протяжении всего ковенантного периода.")
    if not fx_eq.fx_rates or abs(fx_eq.fx_rates[0][1] - 1.14) > 1e-9:
        failures.append(f"1 EUR = $1.14 rate missed: {fx_eq.fx_rates}")
    fx_rows = [
        {"account_id": "ACC-X", "date": "2025-03-01", "counterparty": "Rho GmbH", "amount": "-1000.00", "currency": "EUR"},
        {"account_id": "ACC-X", "date": "2025-03-01", "counterparty": "Rho GmbH", "amount": "-1080.00", "currency": "USD"},
        {"account_id": "ACC-X", "date": "2025-06-01", "counterparty": "Rho GmbH", "amount": "-2000.00", "currency": "EUR"},
        {"account_id": "ACC-X", "date": "2025-06-01", "counterparty": "Rho GmbH", "amount": "-2162.00", "currency": "USD"},
    ]
    inf = infer_fx_from_ledger(fx_rows, "ACC-X")
    if inf is None or abs(inf - 1.08) > 0.02:
        failures.append(f"ledger FX inference failed: {inf}")
    # Single pair must NOT infer (public-safe)
    one = infer_fx_from_ledger(fx_rows[:2], "ACC-X")
    if one is not None:
        failures.append(f"single pair must not infer FX: {one}")

    # Narrative KYC affiliate + do not treat vendor "* Management" as related
    kyc_aff = (
        "## Досье «Знай своего клиента» (KYC)\n"
        "**Запись 1.** Контрагент «Taraz Digital Ventures LLP» классифицирован как "
        "АФФИЛИРОВАННОЕ ЛИЦО Заёмщика. Платежи данному контрагенту признаются "
        "Ограниченными платежами для целей ковенантов.\n"
    )
    _thr, aff_parties = parse_kyc_related(kyc_aff)
    if "Taraz Digital Ventures LLP" not in aff_parties:
        failures.append(f"narrative affiliate missed: {aff_parties}")
    kept = infer_related_from_counterparties(
        "Taraz Mobile Networks JSC",
        ["TowerCo Site Management", "Taraz Digital Holdings LLP", "Nordic Radio Systems"],
        ["Taraz Digital Ventures LLP"],
    )
    if kept != ["Taraz Digital Ventures LLP"]:
        failures.append(f"infer must keep explicit KYC list: {kept}")
    inferred_holdco = infer_related_from_counterparties(
        "Taraz Mobile Networks JSC",
        [
            "TowerCo Site Management",
            "Juniper Stationery Holdings Service Centre",
            "Taraz Digital Holdings LLP",
        ],
        [],
    )
    if any("TowerCo" in x or "Stationery" in x for x in inferred_holdco):
        failures.append(f"vendor inferred as related: {inferred_holdco}")
    if not any("Digital Holdings" in x for x in inferred_holdco):
        failures.append(f"borrower-overlap holdco should infer: {inferred_holdco}")
    inferred_cap = infer_related_from_counterparties(
        "Almaty Cold Chain JSC",
        ["Zhetysu Capital Partners LLP", "Bridgeport Printing Holdings (Semey base)"],
        [],
    )
    if not any("Zhetysu Capital" in x for x in inferred_cap):
        failures.append(f"Capital vehicle without token overlap should infer: {inferred_cap}")
    if any("Printing Holdings" in x for x in inferred_cap):
        failures.append(f"Holdings vendor without overlap must not infer: {inferred_cap}")

    novel_loan = (
        "## Статья 6. Финансовые ковенанты\n"
        "Пункт 6.1 Минимальная квартальная EBITDA. Заёмщик обязуется не допускать "
        "снижения EBITDA за любой финансовый квартал ниже $600,000.00. EBITDA "
        "определяется как Выручка за квартал за вычетом Операционных расходов.\n"
        "Пункт 6.2 Максимальное отношение капитальных затрат к EBITDA не превышало 0.70x.\n"
        "Пункт 6.3 Минимальная выручка за вычетом капитальных затрат не менее $6,000,000.00.\n"
        "Пункт 6.4 Максимальные совокупные расходы на содержание помещений не превышали "
        "$700,000.00. Совокупные расходы на содержание помещений означают сумму всех "
        "Арендных платежей, Коммунальных услуг и Страховых премий.\n"
        "## Статья 7\n"
    )
    novel = parse_covenants(novel_loan)
    if not novel.get("6.1") or novel["6.1"].metric != "min_quarter_ebitda":
        failures.append(f"min quarter EBITDA parse: {novel.get('6.1')}")
    if not novel.get("6.2") or novel["6.2"].metric != "cat_over_cat":
        failures.append(f"capex/EBITDA ratio parse: {novel.get('6.2')}")
    elif novel["6.2"].num_cat != CAPEX:
        failures.append(f"capex/EBITDA num_cat: {novel['6.2']}")
    if not novel.get("6.3") or novel["6.3"].metric != "revenue_minus_capex":
        failures.append(f"revenue minus capex parse: {novel.get('6.3')}")
    if not novel.get("6.4") or novel["6.4"].metric != "premises_occupancy_max":
        failures.append(f"premises occupancy parse: {novel.get('6.4')}")

    spring_cap = (
        "## Статья 6. Финансовые ковенанты\n"
        "Пункт 6.1 Условный лимит капиталоёмкости. Если Выручка за любой финансовый "
        "квартал окажется менее $4,000,000.00, то отношение Капитальных затрат к "
        "Выручке не должно превышать 0.32x.\n"
        "Пункт 6.2 test\n## Статья 7\n"
    )
    sc = parse_covenants(spring_cap)
    if (
        not sc.get("6.1")
        or sc["6.1"].metric != "springing_capex_over_revenue"
        or sc["6.1"].limit != 0.32
        or sc["6.1"].springing_trigger != 4_000_000.0
        or sc["6.1"].direction != "max"
    ):
        failures.append(f"springing capex/revenue parse: {sc.get('6.1')}")

    sweep_loan = (
        "## Статья 6. Финансовые ковенанты\n"
        "Пункт 6.1 Условие досрочного погашения за счёт денежного потока. "
        "(a) отношение Общего долга к EBITDA превышает 3.00x; либо (b) "
        "Коэффициент покрытия обслуживания долга составляет менее 1.30x.\n"
        "Пункт 6.2 test\n## Статья 7\n"
    )
    sw = parse_covenants(sweep_loan)
    if (
        not sw.get("6.1")
        or sw["6.1"].metric != "prepay_sweep_dual"
        or sw["6.1"].limit != 1.30
        or sw["6.1"].springing_trigger != 3.0
    ):
        failures.append(f"prepay sweep dual parse: {sw.get('6.1')}")

    grp_loan = (
        "## Статья 6. Финансовые ковенанты\n"
        "Пункт 6.1 Лимит капитальных затрат Группы за пределами Заёмщика не "
        "превышать $20,000,000.00.\n"
        "Пункт 6.2 Запрет передачи активов неограниченным дочерним организациям "
        "на сумму, превышающую $250,000.00.\n"
        "## Статья 7\n"
    )
    gl = parse_covenants(grp_loan)
    if not gl.get("6.1") or gl["6.1"].metric != "group_capex_outside":
        failures.append(f"group capex outside parse: {gl.get('6.1')}")
    if not gl.get("6.2") or gl["6.2"].metric != "unrestricted_transfer_max":
        failures.append(f"unrestricted transfer $ parse: {gl.get('6.2')}")

    grp_max_loan = (
        "## Статья 6. Финансовые ковенанты\n"
        "Пункт 6.1 Лимит капитальных затрат на уровне группы. не допускать "
        "превышения совокупными Капитальными затратами консолидированной Группы "
        "величины $20,000,000.00. оценивается на уровне консолидированной Группы, "
        "а не на индивидуальном уровне Заёмщика.\n"
        "Пункт 6.2 test\n## Статья 7\n"
    )
    gm = parse_covenants(grp_max_loan).get("6.1")
    if not gm or gm.metric != "group_capex_max" or gm.limit != 20_000_000 or gm.direction != "max":
        failures.append(f"group capex max parse: {gm}")
    mashed_fs = (
        "CONSOLIDATED ANNUAL REPORT · DALA GRAIN HOLDINGS JSC\n"
        "The Group’s principal operating segment is its subsidiary, "
        "Turkestan Grain Holding JSC.\n"
        "|Depreciation and amortisation Operating profit (EBIT)|($20,801,000) $397,000|\n"
        "|Property, plant and equipment Right-of-use assets|"
        "$137,162,000 $8,104,000|$133,283,000 $7,387,000|\n"
    )
    mashed_gc = parse_group_capex(mashed_fs)
    if mashed_gc is None or abs(mashed_gc - 24_680_000) > 1:
        failures.append(f"mashed PPE group capex parse: {mashed_gc}")
    if not doc_mentions_company_phrase(mashed_fs, "Turkestan Grain Holding JSC"):
        failures.append("group FS must phrase-match subsidiary")
    if doc_mentions_company_phrase(mashed_fs, "Qyzylorda Grain Logistics JSC"):
        failures.append("group FS must not bind sibling grain borrower via token overlap")
    if gm and gm.metric == "group_capex_max":
        g_ans = evaluate_covenant(gm, [], group_capex_usd=24_680_000.0)
        if g_ans.status != "BREACH" or abs((g_ans.actual or 0) - 24_680_000) > 1:
            failures.append(f"group capex max eval: {g_ans}")

    cover_loan = (
        "## Статья 6. Финансовые ковенанты\n"
        "Пункт 6.1 Минимальный запас покрытия постоянных расходов не менее "
        "$1,200,000.00. Запас означает Выручку за вычетом Операционных расходов, "
        "Расходов на оплату труда и Арендных платежей.\n"
        "Пункт 6.2 test\n## Статья 7\n"
    )
    cv = parse_covenants(cover_loan)
    if not cv.get("6.1") or cv["6.1"].metric != "fixed_cost_cover":
        failures.append(f"fixed cost cover parse: {cv.get('6.1')}")

    dual_and_loan = (
        "## Статья 6. Финансовые ковенанты\n"
        "Пункт 6.1 Двойной поддерживающий тест. Случай неисполнения обязательств "
        "наступает если и только если одновременно выполняются оба следующих условия: "
        "(a) отношение Общего долга к EBITDA превышает 3.25x; и (b) отношение EBITDA "
        "к Процентным расходам составляет менее 2.00x. Заёмщик раскрывает отношение "
        "Общего долга к EBITDA в качестве проверяемого показателя.\n"
        "Пункт 6.2 Условие досрочного погашения за счёт денежного потока. "
        "(a) отношение Общего долга к EBITDA превышает 3.00x; либо (b) "
        "Коэффициент покрытия обслуживания долга составляет менее 1.30x.\n"
        "## Статья 7\n"
    )
    dual_specs = parse_covenants(dual_and_loan)
    d61 = dual_specs.get("6.1")
    if (
        not d61
        or d61.metric != "dual_threshold"
        or d61.dual_join != "and"
        or len(d61.dual_legs) != 2
        or d61.dual_legs[0].metric != "leverage_fin_ebitda"
        or d61.dual_legs[0].limit != 3.25
        or d61.dual_legs[1].metric != "interest_cover"
        or d61.dual_legs[1].limit != 2.0
        or d61.disclose_idx != 0
    ):
        failures.append(f"dual AND parse: {d61}")
    if not dual_specs.get("6.2") or dual_specs["6.2"].metric != "prepay_sweep_dual":
        failures.append(f"cash-sweep OR must stay prepay_sweep_dual: {dual_specs.get('6.2')}")

    cap_dual_loan = (
        "## Статья 6. Финансовые ковенанты\n"
        "Пункт 6.1 Двойное условие дефолта. одновременно (а) допускает превышение "
        "Коэффициентом долговой нагрузки (отношение совокупного долга к EBITDA) величины "
        "3.50x и (б) допускает превышение совокупными Капитальными затратами величины "
        "$2,000,000.00. Ни одно из условий по отдельности не является нарушением; оба "
        "порога должны быть превышены. отчётным показателем по настоящему ковенанту "
        "являются совокупные Капитальные затраты Заёмщика за период.\n"
        "Пункт 6.2 test\n## Статья 7\n"
    )
    cap_dual = parse_covenants(cap_dual_loan).get("6.1")
    if (
        not cap_dual
        or cap_dual.metric != "dual_threshold"
        or cap_dual.dual_join != "and"
        or cap_dual.disclose_idx != 1
        or cap_dual.dual_legs[1].metric != "cat_max"
        or cap_dual.dual_legs[1].num_cat != CAPEX
        or cap_dual.dual_legs[1].limit != 2_000_000.0
    ):
        failures.append(f"dual AND capex-disclose parse: {cap_dual}")

    margin_loan = (
        "## Статья 6. Финансовые ковенанты\n"
        "Пункт 6.1 Minimum Post-Personnel Operating Margin. операционная маржа после "
        "расходов на персонал не менее 0.67x. означает величину, на которую выручка "
        "превышает сумму расходов на оплату труда и налогов, выраженную в виде доли "
        "от выручки.\n"
        "Пункт 6.2 test\n## Статья 7\n"
    )
    margin_spec = parse_covenants(margin_loan).get("6.1")
    if (
        not margin_spec
        or margin_spec.metric != "rev_residual_margin"
        or margin_spec.limit != 0.67
        or margin_spec.direction != "min"
        or PAYROLL not in margin_spec.sub_cats
        or TAX not in margin_spec.sub_cats
    ):
        failures.append(f"post-personnel margin parse: {margin_spec}")

    dual_txns = [
        Txn("TXN-Z1-0001", "2025-01-01", "A", "Bank", "draw", 1_000_000, "USD", 1_000_000, FINANCING),
        Txn("TXN-Z1-0002", "2025-06-01", "A", "Cust", "sales", 3_000_000, "USD", 3_000_000, REVENUE),
        Txn("TXN-Z1-0003", "2025-06-01", "A", "Op", "opex", -1_000_000, "USD", -1_000_000, OPEX),
        Txn("TXN-Z1-0004", "2025-06-01", "A", "Bank", "interest", -200_000, "USD", -200_000, INTEREST),
    ]
    # EBITDA 2.0m, leverage 0.50 < 3.25, ICR 10.0 > 2.00 → AND COMPLIANT, actual=leverage
    if d61 and d61.metric == "dual_threshold":
        dual_ans = evaluate_covenant(d61, dual_txns)
        if dual_ans.status != "COMPLIANT" or dual_ans.incomplete:
            failures.append(f"dual AND should be COMPLIANT when only one leg false: {dual_ans}")
        elif abs((dual_ans.actual or 0) - 0.50) > 0.02:
            failures.append(f"dual AND actual should be leverage ~0.50, got {dual_ans.actual}")

    # AND both true → BREACH (high draw + high interest)
    both_txns = [
        Txn("TXN-Z1-0001", "2025-01-01", "A", "Bank", "draw", 8_000_000, "USD", 8_000_000, FINANCING),
        Txn("TXN-Z1-0002", "2025-06-01", "A", "Cust", "sales", 3_000_000, "USD", 3_000_000, REVENUE),
        Txn("TXN-Z1-0003", "2025-06-01", "A", "Op", "opex", -1_000_000, "USD", -1_000_000, OPEX),
        Txn("TXN-Z1-0004", "2025-06-01", "A", "Bank", "interest", -1_500_000, "USD", -1_500_000, INTEREST),
    ]
    # EBITDA 2.0m, leverage 4.0 > 3.25, ICR 1.33 < 2.00
    if d61 and d61.metric == "dual_threshold":
        both_ans = evaluate_covenant(d61, both_txns)
        if both_ans.status != "BREACH":
            failures.append(f"dual AND should BREACH when both legs true: {both_ans}")

    margin_txns = [
        Txn("TXN-Z1-0002", "2025-06-01", "A", "Cust", "sales", 1_000, "USD", 1_000, REVENUE),
        Txn("TXN-Z1-0005", "2025-06-01", "A", "HR", "payroll", -200, "USD", -200, PAYROLL),
        Txn("TXN-Z1-0006", "2025-06-01", "A", "Tax", "cit", -50, "USD", -50, TAX),
    ]
    if margin_spec and margin_spec.metric == "rev_residual_margin":
        m_ans = evaluate_covenant(margin_spec, margin_txns)
        if m_ans.status != "COMPLIANT" or abs((m_ans.actual or 0) - 0.75) > 0.02:
            failures.append(f"post-personnel margin eval: {m_ans}")

    qrev_loan = (
        "## Статья 6. Финансовые ковенанты\n"
        "Пункт 6.1 Минимальная квартальная выручка. Заёмщик обязуется не допускать "
        "снижения Выручки за любой финансовый квартал ниже $3,000,000.00. "
        "Соблюдение проверяется поквартально.\n"
        "Пункт 6.2 Минимальная выручка за четвёртый квартал не менее $3,500,000.00.\n"
        "## Статья 7\n"
    )
    qrev = parse_covenants(qrev_loan)
    if not qrev.get("6.1") or qrev["6.1"].metric != "min_quarter_revenue" or qrev["6.1"].limit != 3_000_000:
        failures.append(f"min quarter revenue parse: {qrev.get('6.1')}")
    if not qrev.get("6.2") or qrev["6.2"].metric != "revenue_q4_min":
        failures.append(f"Q4 revenue must stay revenue_q4_min: {qrev.get('6.2')}")
    qrev_txns = [
        Txn("TXN-Z1-0001", "2025-02-01", "A", "Cust", "sales", 3_200_000, "USD", 3_200_000, REVENUE),
        Txn("TXN-Z1-0002", "2025-05-01", "A", "Cust", "sales", 3_100_000, "USD", 3_100_000, REVENUE),
        Txn("TXN-Z1-0003", "2025-08-01", "A", "Cust", "sales", 3_100_000, "USD", 3_100_000, REVENUE),
        Txn("TXN-Z1-0004", "2025-11-01", "A", "Cust", "sales", 2_800_000, "USD", 2_800_000, REVENUE),
    ]
    qrev_ans = evaluate_covenant(qrev["6.1"], qrev_txns)
    if qrev_ans.status != "BREACH" or abs((qrev_ans.actual or 0) - 2_800_000) > 1:
        failures.append(f"min quarter revenue eval: {qrev_ans}")

    # LOO on COMPLIANT: sole revenue txn that keeps a min test above the floor
    loo_loan = (
        "## Статья 6. Финансовые ковенанты\n"
        "Пункт 6.1 Минимальная выручка не менее $5,000,000.00.\n"
        "Пункт 6.2 test\n## Статья 7\n"
    )
    loo_spec = parse_covenants(loo_loan).get("6.1")
    loo_txns = [
        Txn("TXN-Z1-0099", "2025-06-01", "A", "Cust", "sales", 5_200_000, "USD", 5_200_000, REVENUE),
        Txn("TXN-Z1-0100", "2025-06-01", "A", "Op", "opex", -10_000, "USD", -10_000, OPEX),
    ]
    if loo_spec:
        loo_ans = evaluate_covenant(loo_spec, loo_txns)
        if loo_ans.status != "COMPLIANT" or loo_ans.evidence_txn_id != "TXN-Z1-0099":
            failures.append(f"COMPLIANT LOO should emit sole revenue flipper: {loo_ans}")

    qmk_loan = (
        "## Статья 6. Финансовые ковенанты\n"
        "Пункт 6.1 Квартальный лимит маркетинговых расходов. не допускать превышения "
        "Маркетинговыми расходами в любом отдельном финансовом квартале величины "
        "$300,000.00. определяющим является наибольший квартальный итог.\n"
        "Пункт 6.2 test\n## Статья 7\n"
    )
    qmk = parse_covenants(qmk_loan).get("6.1")
    if (
        not qmk
        or qmk.metric != "max_quarter_cat"
        or qmk.num_cat != MARKETING
        or qmk.limit != 300_000
    ):
        failures.append(f"max quarter marketing parse: {qmk}")
    qmk_txns = [
        Txn("TXN-Z1-0010", "2025-02-01", "A", "Ads", "promo", -200_000, "USD", -200_000, MARKETING),
        Txn("TXN-Z1-0011", "2025-08-01", "A", "Ads", "promo", -341_000, "USD", -341_000, MARKETING),
        Txn("TXN-Z1-0012", "2025-11-01", "A", "Ads", "promo", -190_000, "USD", -190_000, MARKETING),
    ]
    if qmk and qmk.metric == "max_quarter_cat":
        qmk_ans = evaluate_covenant(qmk, qmk_txns)
        if qmk_ans.status != "BREACH" or abs((qmk_ans.actual or 0) - 341_000) > 1:
            failures.append(f"max quarter marketing eval: {qmk_ans}")

    ebitdar_loan = (
        "## Статья 6. Финансовые ковенанты\n"
        "Пункт 6.1 Минимальный коэффициент покрытия постоянных платежей не ниже 1.50x. "
        "означает EBITDAR (EBITDA плюс совокупные расходы по аренде), делённую на "
        "Постоянные платежи, где Постоянные платежи включают Процентные расходы плюс "
        "совокупные расходы по аренде.\n"
        "Пункт 6.2 test\n## Статья 7\n"
    )
    ebitdar_spec = parse_covenants(ebitdar_loan).get("6.1")
    if not ebitdar_spec or ebitdar_spec.metric != "ebitdar_fixed_charge" or ebitdar_spec.limit != 1.5:
        failures.append(f"EBITDAR fixed-charge parse: {ebitdar_spec}")
    ebitdar_txns = [
        Txn("TXN-Z1-0002", "2025-06-01", "A", "Cust", "sales", 3_000_000, "USD", 3_000_000, REVENUE),
        Txn("TXN-Z1-0003", "2025-06-01", "A", "Op", "opex", -1_000_000, "USD", -1_000_000, OPEX),
        Txn("TXN-Z1-0004", "2025-06-01", "A", "Bank", "interest", -1_700_000, "USD", -1_700_000, INTEREST),
        Txn("TXN-Z1-0005", "2025-06-01", "A", "LL", "rent", -1_200_000, "USD", -1_200_000, RENT),
    ]
    # EBITDA 2.0m; EBITDAR/(int+rent) = 3.2/2.9 ≈ 1.10 → BREACH vs 1.50
    if ebitdar_spec and ebitdar_spec.metric == "ebitdar_fixed_charge":
        ebitdar_ans = evaluate_covenant(ebitdar_spec, ebitdar_txns)
        if ebitdar_ans.status != "BREACH" or abs((ebitdar_ans.actual or 0) - 1.10) > 0.03:
            failures.append(f"EBITDAR fixed-charge eval: {ebitdar_ans}")

    basket_loan = (
        "## Статья 6. Финансовые ковенанты\n"
        "Пункт 6.1 Лимит общей разрешённой долговой корзины. не допускать превышения "
        "совокупной суммой основного долга, привлечённого в рамках корзины, величины "
        "$2,500,000.00. суммируются все процентные заимствования.\n"
        "Пункт 6.2 test\n## Статья 7\n"
    )
    basket = parse_covenants(basket_loan).get("6.1")
    if (
        not basket
        or basket.metric != "cat_max"
        or basket.num_cat != FINANCING
        or basket.limit != 2_500_000
    ):
        failures.append(f"debt basket parse: {basket}")
    basket_txns = [
        Txn("TXN-Z1-0001", "2025-02-01", "A", "Bank", "draw", 1_340_000, "USD", 1_340_000, FINANCING),
        Txn("TXN-Z1-0004", "2025-06-01", "A", "Bank", "interest", -12_000_000, "USD", -12_000_000, INTEREST),
    ]
    if basket and basket.metric == "cat_max":
        basket_ans = evaluate_covenant(basket, basket_txns)
        if basket_ans.status != "COMPLIANT" or abs((basket_ans.actual or 0) - 1_340_000) > 1:
            failures.append(f"debt basket must use principal not interest: {basket_ans}")

    fiscal_loan = (
        "## Статья 6. Финансовые ковенанты\n"
        "Пункт 6.1 Maximum Fiscal Burden Ratio. Совокупные налоги и уплаченные проценты "
        "выраженные в виде доли от выручки не должны превышать 0.23x.\n"
        "Пункт 6.2 test\n## Статья 7\n"
    )
    fiscal = parse_covenants(fiscal_loan).get("6.1")
    if not fiscal or fiscal.metric != "tax_interest_over_revenue" or fiscal.limit != 0.23:
        failures.append(f"fiscal burden parse: {fiscal}")
    fiscal_txns = [
        Txn("TXN-Z1-0002", "2025-06-01", "A", "Cust", "sales", 1_000_000, "USD", 1_000_000, REVENUE),
        Txn("TXN-Z1-0006", "2025-06-01", "A", "Tax", "cit", -90_000, "USD", -90_000, TAX),
        Txn("TXN-Z1-0004", "2025-06-01", "A", "Bank", "interest", -120_000, "USD", -120_000, INTEREST),
    ]
    if fiscal and fiscal.metric == "tax_interest_over_revenue":
        fiscal_ans = evaluate_covenant(fiscal, fiscal_txns)
        if fiscal_ans.status != "COMPLIANT" or abs((fiscal_ans.actual or 0) - 0.21) > 0.02:
            failures.append(f"fiscal burden eval: {fiscal_ans}")

    capint_rev_loan = (
        "## Статья 6. Финансовые ковенанты\n"
        "Пункт 6.1 Максимальная капиталоёмкость. отношение Капитальных затрат к Выручке "
        "не превышать 0.18x.\n"
        "Пункт 6.2 Maximum Capital Intensity Ratio. коэффициент капиталоёмкости означает "
        "отношение совокупных капитальных затрат к сумме операционных расходов и арендных "
        "платежей не превышать 0.42x.\n"
        "## Статья 7\n"
    )
    capint = parse_covenants(capint_rev_loan)
    c61, c62 = capint.get("6.1"), capint.get("6.2")
    if (
        not c61
        or c61.metric != "cat_over_cat"
        or c61.num_cat != CAPEX
        or c61.den_cat != REVENUE
    ):
        failures.append(f"capex/revenue intensity parse: {c61}")
    if not c62 or c62.metric != "capital_intensity":
        failures.append(f"public-style capital intensity must stay: {c62}")

    if party_match("Taraz Digital Holdings LLP", ["Taraz Digital Ventures LLP"]):
        failures.append("Ventures must not fuzzy-match sibling Holdings")
    if not party_match("Taraz Digital Ventures L.L.P.", ["Taraz Digital Ventures LLP"]):
        failures.append("L.L.P. vs LLP related-party match failed")
    if not party_match("Aktau Holdings LLP", ["Aktau Holdings LLP"]):
        failures.append("exact related-party match failed")
    fs_cite = Document(
        path=Path("fs.pdf"),
        markdown=(
            "Примечания к финансовой отчётности Semey Confectionery JSC\n"
            "Audit opinion follows.\n" + ("para\n" * 40)
            + "операции со связанными сторонами, определяемыми в соответствии с досье "
            "«Знай своего клиента» (KYC). Счёт ACC-9999.\n"
        ),
        pdf_type="text",
    )
    if _classify_kind(fs_cite) == "kyc":
        failures.append("FS citing KYC dossier must not classify as kyc")
    tele_kyc = Document(
        path=Path("kyc.pdf"),
        markdown=(
            "# Halyk Bank JSC\n## Досье «Знай своего клиента» (KYC)\n"
            "|Счёт|TELE-4471|\n"
        ),
        pdf_type="text",
    )
    if _classify_kind(tele_kyc) != "kyc":
        failures.append("TELE- KYC dossier header should classify as kyc")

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
