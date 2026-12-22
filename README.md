# Halyk AI · Covenant evaluator

A deterministic Python evaluator for loan covenants. It extracts facts from loan documents and applies rules to ledger rows.

<picture>
  <source media="(max-width: 600px) and (prefers-reduced-motion: reduce)" srcset="docs/visuals/workflow-mobile.png">
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/visuals/workflow.png">
  <source media="(max-width: 600px)" srcset="docs/visuals/workflow-mobile.gif">
  <img src="docs/visuals/workflow.gif" alt="Extract documents and ledger entries, evaluate each covenant, and attach a source transaction when one changes the decision." width="1200">
</picture>

[Қазақша нұсқа](README.kk.md) · [Method and limitations](docs/covenant-method.md) · [Public smoke test](scripts/smoke_qa.py)

## Quick start

From a checkout with Python 3:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
PYTHONPATH=. python3 scripts/smoke_qa.py
```

**Verified result.** The checked-in public fixture scored **36/36** under the local scorer. That measurement covers the public dataset and local rules. The official ranking and private dataset are separate.

## How it works

1. Extract and classify the active loan documents, supporting records, and ledger.
2. Join the borrower and scenario, then evaluate the defined condition.
3. Emit `status`, `actual`, and `evidence_txn_id` when removing a single ledger row would flip the status.

The checked-in [submission artifact](submission.json) is the jury file. [The method guide](docs/covenant-method.md#how-to-run) shows how to run the public pack without overwriting it and preserves the detailed scoring and attribution notes.
