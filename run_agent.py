#!/usr/bin/env python3
"""Run the covenant compliance agent on a dataset folder."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from agent.pipeline import run_agent, score_submission


def main() -> None:
    ap = argparse.ArgumentParser(
        description=(
            "Halyk AI Challenge — deterministic covenant compliance workflow "
            "(pdf-inspector + rules; not an LLM agent)"
        )
    )
    ap.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/agentic-bank-public"),
        help="Dataset root (documents/, master_ledger*.csv, submission_template.json)",
    )
    ap.add_argument("--out", type=Path, default=Path("submission.json"))
    ap.add_argument("--team", default="deterministic-covenant-rules")
    ap.add_argument("--email", default="team@example.com")
    ap.add_argument(
        "--model",
        default="pdf-inspector+deterministic-rules",
        help="Honest model string written into submission.json",
    )
    ap.add_argument("--score", action="store_true", help="Score against ground_truth.json if present")
    args = ap.parse_args()

    sub = run_agent(
        args.dataset,
        team=args.team,
        contact_email=args.email,
        model=args.model,
    )

    args.out.write_text(json.dumps(sub, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {args.out}")

    if args.score:
        gt_path = args.dataset / "ground_truth.json"
        if gt_path.exists():
            gt = json.loads(gt_path.read_text(encoding="utf-8"))
            report = score_submission(sub, gt)
            print(f"Score: {report['total']} / {report['cells']} (avg {report['avg']})")
            bad = [d for d in report["details"] if d["score"] < 0.999]
            print(f"Imperfect cells: {len(bad)}")
            for d in bad[:30]:
                print(d["id"], d["score"], d.get("pred"), "GT=", d.get("gt"))
            (args.out.parent / "score_report.json").write_text(
                json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        else:
            print("No ground_truth.json — skip scoring (expected on private set)")


if __name__ == "__main__":
    main()
