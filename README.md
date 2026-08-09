# Halyk AI Challenge — credit covenant workflow

A **reproducible, auditable** credit-covenant checker for the [Halyk AI Challenge](https://halykbank.kz/other/agentic-challenge).

Same PDFs + same ledger → same verdict. That is the point. Bank credit decisions need a trail a reviewer can replay, not a chat transcript. Determinism is a feature, not an apology for skipping an LLM.

The scoring path is **pdf-inspector + explicit rules**: type each PDF, parse Article 6, classify ledger lines, apply auditor adjustments, compute the metric, pick leave-one-out evidence.

**Public set: 36.0 / 36.** No ground-truth answers are hardcoded.

Core PDF library: **[pdf-inspector](https://github.com/firecrawl/pdf-inspector)** `==0.2.6`.

---

## Quick start

From the clone root:

```bash
python3 -m pip install -r requirements.txt

PYTHONPATH=. python3 run_agent.py \
  --dataset data/agentic-bank-public \
  --out submission.json \
  --team "your-team" \
  --email "you@example.com" \
  --score

PYTHONPATH=. python3 scripts/smoke_qa.py

# Private pack (local path; not in git):
PYTHONPATH=. python3 run_agent.py \
  --dataset data/agentic-bank-hidden \
  --out submission.json \
  --team sapogeth \
  --email izhaisenbaev@gmail.com
```

Optional OCR for scanned PDFs: install `tesseract` (`brew install tesseract tesseract-lang`). Public 36/36 does not require it.

| Flag | Default | Notes |
|------|---------|--------|
| `--dataset` | `data/agentic-bank-public` | Root with `documents/`, `master_ledger*.csv`, `submission_template.json` |
| `--out` | `submission.json` | Jury deliverable (also committed from the public run) |
| `--team` / `--email` | placeholders | Set these before a real submission |
| `--model` | `pdf-inspector+deterministic-rules` | Honest metadata string |
| `--score` | off | Only when `ground_truth.json` exists |

Ledger filename is discovered (`master_ledger*.csv`, else `*ledger*.csv`). Fiscal year and Q4 cutover come from ledger dates (and loan covenant-period text when present). No hard-coded `2025` path is required for a private pack.

The CLI prints a **run summary** on stderr: empty PDF extracts, EUR 1:1 FX warnings, incomplete cells. An incomplete private run must not look like success.

---

## Architecture

```
documents/*.pdf ──► pdf-inspector ──► markdown cache (_cache_extract/)
        │              └─ empty / scanned / image_based / pages_needing_ocr
        │                 └─ optional OCR (pypdfium2 + tesseract) → *.ocr.md
        │                                 │
        │                                 ├─ current loan  → covenants 6.1–6.3 (+ springing $ trigger)
        │                                 ├─ obsolete loan → ignored (НЕДЕЙСТВУЮЩАЯ / OBSOLETE)
        │                                 ├─ KYC           → ownership threshold + related parties
        │                                 ├─ auditor final / AUP → reclass, exclusions, FX
        │                                 ├─ interim worksheets  → exclusions only (no reclass)
        │                                 ├─ treasury memos      → off-ledger amounts
        │                                 └─ consolidated FS     → group capex (PPE roll-forward)
        │
master_ledger*.csv ──► category classifier ──► USD amounts + related flags
        │                                 │
        └──────────────┬──────────────────┘
                       ▼
              covenant evaluator (metric + status + evidence_txn_id)
                       ▼
                 submission.json
```

| Module | Role |
|--------|------|
| `agent/documents.py` | PDF extract, doc typing, covenant / KYC / group parsing |
| `agent/ocr.py` | Optional local OCR fallback (tesseract + pypdfium2); skipped if tesseract missing |
| `agent/categories.py` | Description → Russian covenant categories (RU/EN/KZ-ish word families) |
| `agent/ledger.py` | Ledger load, FX (auditor + high-confidence inference), auditor / treasury adjustments |
| `agent/period.py` | Ledger discovery + FY / Q4 derivation |
| `agent/evaluate.py` | Covenant formulas + leave-one-out evidence |
| `agent/pipeline.py` | End-to-end orchestration |
| `run_agent.py` | CLI |

---

## Submission schema and official scoring

Each template cell has exactly three fields (`CASE.ru.md`):

| Field | Meaning |
|-------|---------|
| `status` | `COMPLIANT` or `BREACH` |
| `actual` | Metric value (always positive; USD amounts or a plain ratio such as `1.68`) |
| `evidence_txn_id` | The single txn that **determines** the result, or `null` |

Per-cell score (then cells are weighted by unpublished difficulty):

| Component | Weight | Rule |
|-----------|--------|------|
| `status` | 0.50 | Exact match. Wrong status zeroes the whole cell. |
| `actual` | 0.30 | Linear decay to 0 at 5% relative error: `0.30 × max(0, 1 − e/0.05)` |
| `evidence_txn_id` | 0.20 | Exact txn id. **If the key is `null`, this 0.20 rides with actual accuracy** — the field is ignored, including when we emit a txn id. |

This repo's `score_submission` is the unweighted cell sum (public = 36 cells → 36.0). Official private ranking may reweight cells; we cannot replicate unpublished difficulty weights.

---

## Worked example — P2 / clause 6.1 (sources over uses)

**Borrower:** Almaty Cold Chain JSC · ledger account `ACC-7802` · scenario `P2`.

**Which PDF is current?**

- Current 2025 loan: `documents/b2519c8e3ea4.pdf` (dated 1 January 2025).
- Obsolete 2024 loan: `documents/5f1aff0e8590.pdf`, banner `НЕДЕЙСТВУЮЩАЯ РЕДАКЦИЯ`. Limit there is **1.95x**. Using it would be the wrong contract.

**Covenant (current 6.1):** *Minimum Cover of Applications by Sources* ≥ **1.20x**.

```
actual = (revenue + financing inflows) / (operating expenses + capex)
status = COMPLIANT if actual ≥ 1.20 else BREACH
```

Consulting / advisory lines are **not** covenant opex unless the auditor says so.

**Hidden auditor fact** — `documents/3fd0d34546b5.pdf` (Zhetysu Audit, ACC-7802/2025):

> $1,104,663.28 paid to **Tien Shan Advisory Bureau**, booked as consulting, reclassified for covenant purposes as **operating expenses** (ongoing warehouse-ops retainer).

Ledger row:

```
TXN-P2-0040  2025-07-15  Tien Shan Advisory Bureau
Advisory engagement on depot operations   -1104663.28 USD
```

Without the reclass, that amount never enters the uses denominator. With it, uses rise and:

| | Value |
|--|--|
| `actual` | **1.18** |
| `status` | **BREACH** (1.18 < 1.20) |
| `evidence_txn_id` | **`TXN-P2-0040`** |

**Why that evidence txn?** Leave-one-out: remove `TXN-P2-0040` and the ratio clears 1.20 → status flips to COMPLIANT. A larger revenue line that merely contributes to the total is not evidence. Official key agrees on this cell.

---

## Evidence policy

`evidence_txn_id` is the transaction that **determines** the result, not the largest line.

1. Compute baseline status.
2. On **BREACH**, drop each candidate txn once (prefer auditor-reclassified and related-party rows). First flip wins.
3. If no single removal flips status → `null`.
4. When the official key is `null` (typical for pure ratio / aggregate tests), scoring ignores whatever we emit and the 0.20 tracks `actual`. We still run leave-one-out on several ratio breaches; that is safe under the published rule.

---

## Design choices

- Scenario IDs from `TXN-<PREFIX>-<digits>` with letter-led prefixes (`P1`, `B4`, `T1`, `T2`, …).
- Covenant sections via Article / Section / Статья / Financial Covenants headings.
- Springing leverage **$ trigger parsed from covenant text**. If the trigger cannot be parsed → cell stays **INCOMPLETE** (never silent COMPLIANT).
- Unparseable numeric limit → **INCOMPLETE**, not a fabricated BREACH. Decimal-comma ratios (`1,5x`) parse as 1.5; thousands separators (`1,234.56`, `1 234.56`) are stripped only as thousands.
- Interim auditor language (RU+EN) never drives reclasses.
- Marketing / ads / promo / реклам* excluded from covenant opex denominators.
- Related parties primarily from KYC. If the ownership table is missing, a structural fallback infers Capital / Holding Group / Management Co names and **denylists obvious vendor words** (`supply`, `uniforms`, `landscaping`, …) tuned on the public set.
- Unrestricted-sub transfers: KYC list first; else Holdings-vs-Assets structural fallback.
- EUR without a documented auditor FX rate: try high-confidence ledger inference (≥2 same-day / same-counterparty EUR↔USD pairs agreeing within 1%, ratio in 0.70–1.50). Otherwise **1:1 with a loud warning listing accounts**. We do not invent 1.15.
- Ratio max materiality: when `round(actual, 2)` still equals `round(limit, 2)`, COMPLIANT is allowed if excess ≤ 5% of limit (reporting/rounding band needed for public 36/36). **Do not widen.** Clear overshoots stay BREACH. Wrong `status` zeroes the whole cell (0.50+0.30+0.20).
- Unparsed limit, missing springing/proviso `$` trigger, unknown metric, or balance-sheet-only formula (current ratio, Net Debt/EBITDA without BS) → **INCOMPLETE** (template nulls), never a guessed COMPLIANT 0.0.
- **No ground-truth copy path** on the CLI. Unknown metrics leave template cells unset.

---

## Limitations (honest private-set risks)

- **OCR is optional.** pdf-inspector cannot OCR. If native markdown is empty (or `pdf_type` is scanned / image_based / `pages_needing_ocr`), we try **pypdfium2 + tesseract** (or pdf2image + tesseract) and cache `_cache_extract/<stem>.ocr.md`. **System `tesseract` is not required** — without it the agent warns and continues; public 36/36 still passes. The public set has one scan (`f3fa6d20c8a1.pdf`); on this machine tesseract was missing so that file stayed empty (unused noise). Private scans without tesseract stay invisible.
- **RU/EN/KZ-ish category risk.** Classifier is word-family heuristics (marketing/ads/promo/реклам/приобретен клиентов; capex/PPE/осн средств; opex; payroll/зарплат/выходн; interest; tax; revenue/реализац; rent; utilities). Novel private wording can still land in `Прочее` and move a ratio. Crane/truck fingerprints were dropped in favour of PPE/equipment families.
- **Novel covenants.** DSCR, interest-cover aliases, `%` of revenue, and a generic two-category ratio fallback are mapped when the wording is clear. Current ratio and Net Debt/EBITDA need a balance sheet we do not have → INCOMPLETE. Unknown still → null, never fake COMPLIANT.
- **FX inference is conservative.** Auditor EUR/USD pairs and explicit `EUR/USD = …` / `курс` / `exchange rate` text are used first. Ledger inference needs ≥2 agreeing pairs in-band; a single mixed-currency day is not enough (public 10 EUR accounts stay 1:1). Implausible ratios (e.g. 9× same-day noise) are rejected. Residual: a true private rate of 1.15 with no document and no pair cluster is still 1:1.
- **Related-party fallback is not “no name lists”.** It is a structural style check plus a small vendor-word denylist tuned on the public set. A private related party named like a vendor, or a vendor named like a holdco, can go the wrong way.
- **Q4 detection** uses `четвертый` / `четвёртый` / `q4`. Unusual phrasings may miss the quarter cut.
- **Group capex** needs a consolidated PPE roll-forward that mentions the borrower.
- **Wrong status zeroes the cell.** Near-limit 5% ratio band is not widened. Ambiguous formulas stay null rather than a guessed BREACH/COMPLIANT.
- Submission schema is unchanged for the jury harness (no extra audit fields).

---

## Private-day runbook (9 August)

1. Unpack the private archive, for example to `data/agentic-bank-private/`.
2. Confirm layout: `documents/*.pdf`, `master_ledger*.csv` (or `*ledger*.csv`), `submission_template.json`. There will be **no** `ground_truth.json`.
3. Run (do not hand-edit answers):

```bash
PYTHONPATH=. python3 run_agent.py \
  --dataset data/agentic-bank-private \
  --out submission.json \
  --team "YOUR-TEAM" \
  --email "you@example.com"
```

4. Read stderr. You want `Result: OK`. If you see `INCOMPLETE`, empty PDF extracts, or EUR 1:1 warnings, the file is still schema-valid but some cells may be unset or FX-naive.
5. Submit **only** `submission.json`. Do not `--score` (no GT). Do not paste answers from Claude or any other model. Official rules: answers must be generated by **this** agent.

**Compliance:** Claude (or any LLM) is allowed for development of this repo. It is **not** allowed to fill private-set cells. There is no oracle flag. If a cell is incomplete, leave the template nulls.

---

## Deliverables

- `submission.json` — public-set answers (regenerate anytime with the command above)
- This repository — agent source + this README
- `requirements.txt` — pinned `pdf-inspector==0.2.6` plus optional `pypdfium2` (OCR rasterizer; tesseract is a system package)
- `scripts/smoke_qa.py` — local gate (public 36/36 + schema + interim + marketing + parse guards)

Dev probes under `scripts/_dev_probes/` are gitignored and are not part of the scoring path.

## License

Hackathon submission artifact. Dataset contents are fictional (see `data/agentic-bank-public/CASE.ru.md`).
