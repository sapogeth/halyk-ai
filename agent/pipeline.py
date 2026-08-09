"""End-to-end Halyk AI Challenge agent pipeline."""
from __future__ import annotations

import json
import sys
import warnings
from copy import deepcopy
from pathlib import Path

from agent.documents import (
    assemble_borrowers,
    build_account_map,
    extract_pdfs,
    infer_related_from_counterparties,
)
from agent.evaluate import evaluate_covenant
from agent.ledger import (
    AuditorAdjustments,
    build_txns,
    counterparty_prefix_match,
    eur_1to1_accounts,
    eur_1to1_warning_count,
    infer_fx_from_ledger,
    load_ledger,
    parse_auditor_adjustments,
    reset_run_fx_warnings,
    resolve_fx_rate,
)
from agent.period import (
    derive_period_from_dates,
    derive_period_from_loan,
    discover_ledger,
)


def _merge_adj(base: AuditorAdjustments, extra: AuditorAdjustments) -> None:
    base.reclass.update(extra.reclass)
    base.reclass_by_cp_amt.extend(extra.reclass_by_cp_amt)
    base.exclude_txns |= extra.exclude_txns
    # Deduplicate off-ledger rows across merged docs
    existing = {(lbl, round(float(amt), 2), cat) for lbl, amt, cat in base.add_expenses}
    for item in extra.add_expenses:
        key = (item[0], round(float(item[1]), 2), item[2])
        if key not in existing:
            base.add_expenses.append(item)
            existing.add(key)
    for pair in extra.fx_pairs:
        if pair not in base.fx_pairs:
            base.fx_pairs.append(pair)
    base.considered_kept |= extra.considered_kept
    for tid in extra.considered_kept:
        base.reclass.pop(tid, None)


def _usd_amount(row: dict, fx: float) -> float:
    amt = abs(float(row["amount"]))
    if row.get("currency") == "EUR":
        return amt * fx
    return amt


def run_agent(
    dataset_dir: Path,
    team: str = "deterministic-covenant-rules",
    contact_email: str = "team@example.com",
    model: str = "pdf-inspector+deterministic-rules",
    cache_dir: Path | None = None,
) -> dict:
    dataset_dir = Path(dataset_dir)
    docs_dir = dataset_dir / "documents"
    template_path = dataset_dir / "submission_template.json"
    cache_dir = Path(cache_dir or (dataset_dir / "_cache_extract"))

    if not template_path.exists():
        raise FileNotFoundError(
            f"Missing submission_template.json under {dataset_dir}"
        )
    if not docs_dir.exists():
        warnings.warn(f"documents/ missing under {dataset_dir}", stacklevel=2)

    ledger_path = discover_ledger(dataset_dir)
    template = json.loads(template_path.read_text(encoding="utf-8"))
    submission = deepcopy(template)
    submission["team"] = team
    submission["contact_email"] = contact_email
    submission["model"] = model

    known_scenarios = set(submission.get("answers", {}).keys())
    rows = load_ledger(ledger_path)
    period = derive_period_from_dates([r.get("date", "") for r in rows])
    account_to_scenario = build_account_map(rows, known_scenarios=known_scenarios)
    reset_run_fx_warnings()
    if docs_dir.exists():
        docs, empty_pdfs = extract_pdfs(docs_dir, cache_dir)
    else:
        docs, empty_pdfs = [], 0
    packs = assemble_borrowers(docs, account_to_scenario)

    # Refine period from the first available loan text
    for pack in packs.values():
        if pack.loan_text:
            period = derive_period_from_loan(pack.loan_text, period)
            break

    for sid, cells in submission["answers"].items():
        pack = packs.get(sid)
        if not pack:
            warnings.warn(
                f"INCOMPLETE: no borrower pack for scenario {sid} "
                f"(no ACC-/TXN- link in ledger+docs) — leaving template cells unset",
                stacklevel=2,
            )
            continue

        if not pack.loan_text:
            warnings.warn(
                f"INCOMPLETE: scenario {sid} has no loan agreement text — covenants unparsed",
                stacklevel=2,
            )

        # Infer related parties when KYC ownership table is absent/incomplete
        cps = [r["counterparty"] for r in rows if r["account_id"] == pack.account_id]
        pack.related_parties = infer_related_from_counterparties(
            pack.company, cps, pack.related_parties
        )

        adj = AuditorAdjustments()
        # Prefer definitive auditor sources; also ingest treasury off-ledger memos.
        sources = [pack.auditor_final] if pack.auditor_final else []
        for d in pack.docs:
            if d.kind in {"auditor_aup", "auditor_final"}:
                sources.append(d.markdown)
            elif d.kind == "other" and (
                "переклассифицирована для целей соблюдения" in d.markdown
                or "переквалифицирована для целей соблюдения" in d.markdown
                or "reclassified for covenant" in d.markdown.lower()
            ):
                if "промежуточн" not in d.markdown[:800].lower() and "interim" not in d.markdown[:800].lower():
                    sources.append(d.markdown)
            elif (
                "не отражена в выгрузке реестра" in d.markdown
                or "not reflected in the ledger" in d.markdown.lower()
                or "казначейств" in d.markdown.lower()
                or "treasury memo" in d.markdown.lower()
            ):
                sources.append(d.markdown)
        for src in sources:
            _merge_adj(adj, parse_auditor_adjustments(src))

        fx, documented_fx = resolve_fx_rate(adj)
        if not documented_fx:
            inferred = infer_fx_from_ledger(rows, pack.account_id)
            if inferred is not None:
                fx = inferred

        # Map amount+counterparty reclasses onto concrete txn ids (USD-aware for EUR rows)
        for r in rows:
            if r["account_id"] != pack.account_id:
                continue
            raw = abs(float(r["amount"]))
            usd = _usd_amount(r, fx)
            for cp, a, _src, dst in adj.reclass_by_cp_amt:
                if not counterparty_prefix_match(cp, r["counterparty"]):
                    continue
                if abs(raw - a) < 0.02 or abs(usd - a) < 0.05:
                    adj.reclass[r["txn_id"]] = dst

        txns = build_txns(
            rows,
            pack.account_id,
            pack.related_parties,
            adj,
            year_end=period.year_end,
        )
        for clause, cell in cells.items():
            spec = pack.covenants.get(clause)
            if not spec:
                warnings.warn(
                    f"INCOMPLETE: scenario {sid} missing covenant {clause} — skipping cell",
                    stacklevel=2,
                )
                continue
            if spec.metric == "unknown" and not (spec.text or "").strip():
                warnings.warn(
                    f"INCOMPLETE: {sid}/{clause} has empty covenant text",
                    stacklevel=2,
                )
            ans = evaluate_covenant(
                spec,
                txns,
                group_capex_usd=pack.group_capex_usd,
                group_leverage=pack.group_leverage,
                unrestricted_subs=pack.unrestricted_subs,
                auditor_reclass_ids=set(adj.reclass.keys()),
                period=period,
            )
            if ans.incomplete:
                # Leave template nulls — do not invent COMPLIANT / 0.0
                warnings.warn(
                    f"INCOMPLETE answer {sid}/{clause} metric={ans.metric} detail={ans.detail}",
                    stacklevel=2,
                )
                continue
            cell["status"] = ans.status
            cell["actual"] = ans.actual
            cell["evidence_txn_id"] = ans.evidence_txn_id

    total_cells = 0
    incomplete_cells = 0
    for cells in submission.get("answers", {}).values():
        for cell in cells.values():
            total_cells += 1
            if cell.get("status") not in {"BREACH", "COMPLIANT"}:
                incomplete_cells += 1
    eur_1to1 = eur_1to1_warning_count()
    _print_run_summary(
        total_pdfs=len(docs),
        empty_pdfs=empty_pdfs,
        eur_1to1=eur_1to1,
        incomplete_cells=incomplete_cells,
        total_cells=total_cells,
    )
    return submission


def _print_run_summary(
    *,
    total_pdfs: int,
    empty_pdfs: int,
    eur_1to1: int,
    incomplete_cells: int,
    total_cells: int,
) -> None:
    lines = [
        "======== RUN SUMMARY ========",
        f"PDFs processed: {total_pdfs}  (empty extracts: {empty_pdfs})",
        f"EUR 1:1 (no documented/inferred FX): {eur_1to1} account(s)"
        + (f" — {', '.join(eur_1to1_accounts())}" if eur_1to1_accounts() else ""),
        f"Incomplete cells: {incomplete_cells} / {total_cells}",
    ]
    if incomplete_cells == 0:
        if empty_pdfs or eur_1to1:
            lines.append(
                "Result: OK — all template cells filled "
                "(empty-PDF / EUR 1:1 warnings above are not silent)"
            )
        else:
            lines.append("Result: OK — all template cells filled")
    else:
        lines.append(
            "Result: INCOMPLETE — unset cells remain. "
            "Do not treat this as a successful private-set run."
        )
    lines.append("=============================")
    print("\n".join(lines), file=sys.stderr)


def score_submission(submission: dict, ground_truth: dict) -> dict:
    """Score per CASE.ru.md rules (unweighted cell average)."""
    scenarios = ground_truth.get("scenarios", ground_truth)
    cells = 0
    total = 0.0
    details = []
    for sid, covs in scenarios.items():
        gt_covs = covs.get("covenants", covs)
        for clause, gt in gt_covs.items():
            cells += 1
            pred = submission.get("answers", {}).get(sid, {}).get(clause, {})
            cell_score = 0.0
            status_ok = pred.get("status") == gt.get("status")
            if not status_ok:
                details.append({"id": f"{sid}/{clause}", "score": 0.0, "reason": "status", "pred": pred, "gt": gt})
                continue
            cell_score += 0.5
            ga = gt.get("actual")
            pa = pred.get("actual")
            if ga is None or pa is None or not isinstance(pa, (int, float)):
                act_score = 0.0
            else:
                e = abs(float(pa) - float(ga)) / abs(float(ga)) if ga != 0 else (0.0 if pa == 0 else 1.0)
                act_score = 0.30 * max(0.0, 1.0 - e / 0.05)
            cell_score += act_score
            ge = gt.get("evidence_txn_id")
            pe = pred.get("evidence_txn_id")
            if ge is None:
                cell_score += (act_score / 0.30) * 0.20 if 0.30 else 0.0
            else:
                cell_score += 0.20 if pe == ge else 0.0
            total += cell_score
            details.append(
                {
                    "id": f"{sid}/{clause}",
                    "score": round(cell_score, 4),
                    "pred": pred,
                    "gt": gt,
                }
            )
    return {
        "cells": cells,
        "total": round(total, 4),
        "avg": round(total / cells, 4) if cells else 0.0,
        "details": details,
    }
