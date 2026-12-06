# SIFT-VQA software requirements (skeleton)
Framework and benchmark for comparing training-example selection strategies under shortcuts, across datasets and VLMs.
SIFT (shortcut-aware selection of examples where intended program p and shortcut q disagree, d=1) is the proposed method.
Priority: MoSCoW (M/S/C/W). Status: implemented / partial / pending. Last updated 2026-12-05.

## Functional requirements
| ID | Requirement | Pri | Status | Evidence / note |
|---|---|---|---|---|
| FR-1 | Generate synthetic scenes and program-based questions with audited labels | M | implemented | `scripts/gen_pool.py`, `audit.py` |
| FR-2 | ShortcutProvider: compute shortcut answers and the d flag from programs | M | partial | `shortcuts.py`; no plug-in interface |
| FR-3 | Learned ShortcutProvider | C | pending | |
| FR-4 | DatasetAdapter for the synthetic dataset | M | partial | scripts and `splits.py`; no interface |
| FR-5 | DatasetAdapters for CLEVR / CoGenT | S | pending | after Gate 1 |
| FR-6 | DatasetAdapter for GQA | C | pending | after IPD |
| FR-7 | Selectors: matched random, difficulty, diversity, shortcut-aware | M | implemented | `selectors.py` |
| FR-8 | Selectors: plain random, loss-based difficulty, d=0-only control | S | pending | difficulty is a model-free proxy now |
| FR-9 | Selector registry (add a selector without editing the runner) | M | pending | |
| FR-10 | Scene-disjoint splits with a held-out operation combination and leakage checks | M | implemented | `splits.py`, `leakage.py` |
| FR-11 | Dev split separate from test, with its own held-out template | M | implemented | `devdata.py`, `configs/dev.yaml` |
| FR-12 | Candidate pool with a configurable shortcut-consistency rate; log d=1 rates | M | implemented | `scripts/build_dev.py`, `reports/stage6/pools.json` |
| FR-13 | ModelAdapter: Qwen2.5-VL-3B with LoRA | M | partial | `colab/stage4_feasibility.py`; no interface |
| FR-14 | ModelAdapter for a second model family | S | pending | |
| FR-15 | Evaluators: plain, held-out, seen, paired-edit joint score | M | implemented | `vlm_eval.py`, `edits.py` |
| FR-16 | Conflict-item evaluator (accuracy where p and q disagree) | M | implemented | `vlm_eval.conflict_report` |
| FR-17 | Evaluator plug-in interface | S | pending | |
| FR-18 | Seed-variance analysis, confidence intervals, test-size recommendation | M | implemented | `variance.py`, `reports/stage6/` (dev: 3-point margin not reachable at any test size) |
| FR-19 | ReportGenerator built only from result files | S | partial | `scripts/make_pilot_report.py` |
| FR-20 | Selector with a controlled d=1 share (dose) under a fixed label quota | M | implemented | `selectors.select_dose`, `reports/stage6b/` |
| FR-21 | Report answer-label distributions of every selected set and compare arms | M | implemented | `labels.py`, `reports/stage6b/labels.md` |
| FR-22 | Threshold-free yes/no margin (AUC) as a descriptive measure | C | implemented | `diagnostics.py`, `reports/stage6b/` |
| FR-23 | Held-out template sharing the count shortcut, with evaluator-only what-if shortcuts and held-out conflict accuracy | M | partial | dev check built (`build_stage6c.py`, `eval_shortcuts.py`); GPU results pending; test adoption undecided |

## Non-functional requirements
| ID | Requirement | Pri | Status | Evidence / note |
|---|---|---|---|---|
| NFR-1 | Reproducible: seeded generation, hashed manifests, run metadata | M | implemented | `seeding.py`, `data/manifests/`, `runmeta.py` |
| NFR-2 | No data, images, checkpoints, tokens or large outputs in git | M | implemented | `.gitignore` |
| NFR-3 | Automated tests for every component, runnable on CPU | M | partial | `tests/`; GPU paths are CPU-tested with stand-ins |
| NFR-4 | Runs on one free Kaggle T4 within the GPU budget | M | partial | `reports/stage5/` |
| NFR-5 | Pinned GPU environment, checked at start-up | M | implemented | `requirements-gpu.txt` |
| NFR-6 | A long GPU job resumes without losing completed runs | M | partial | results written per step |
| NFR-7 | Pilot and dev outputs are labelled as not being results | M | partial | |
| NFR-8 | Protocol changes dated and committed before results exist | M | implemented | `PROTOCOL.md` |
