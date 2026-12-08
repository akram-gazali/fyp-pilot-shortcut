# SIFT-VQA pilot: context handoff (as of 2026-12-08)

Paste or attach this file as the project knowledge / first message in a new Claude project. Repo: github.com/akram-gazali/fyp-pilot-shortcut, branch `main`, local path `/Users/akram/fyp-pilot-shortcut`. Latest pushed commit at time of writing: `13e4356`. IPD deadline: **28 Jan 2027**.

## 1. The project
BSc project SIFT-VQA. It compares training-example selection strategies when a dataset has a shortcut. SIFT = shortcut-aware selection: choose training examples where the intended program and the shortcut disagree (d=1). Synthetic scenes, templated questions (count_cs, exists_cs, compare_shape, compare_cs), a DSL executor gives ground truth.

Model: Qwen2.5-VL-3B-Instruct, LoRA r=16, fp16, Kaggle T4, choice scoring at 224 px, 1 epoch, lr 5e-5, batch 4, 400 training examples per run.

## 2. Stage history (all committed)
- Stages 0-6, 6b, 6c done (data generator, leakage checks, selectors, dev split, variance study, dose sweep, held-out dev check).
- Training pool for the test study is the **biased dev pool** (consistency rate 0.95), NOT the main pool (the main pool has a natural d=1 rate of 64% in count_cs, so it would not be a shortcut-biased setting).
- Dose chosen on dev by the v3 rule: `sa_d030` (30% d=1 among eligible slots, 72 d=1 examples).
- Stage 6c (dev, 5 seeds, held-out template compare_cx): sa_d030 minus matched_random on held-out conflict accuracy +7.79 [-2.11, 17.68], signs 4/0/1; shortcut_aware +9.56. The dev reading rule was NOT met (CI includes 0). The owner adopted option (a) anyway; this is recorded in the decision log. Paired sd 7.97 (only 4 df).

## 3. The test study (Stage 7), PROTOCOL v4 / v4.1 / v4.2
Authoritative text: `PROTOCOL.md`. Decisions: `docs/decision_log.md`.
- **Primary:** held-out conflict accuracy on `compare_cs`; comparison `sa_d030` vs `matched_random`, paired by seed. `shortcut_aware` is dev evidence only (dropped from the test study in v4.1).
- **Secondaries:** joint held-out, conflict accuracy on trained templates, plain held-out.
- **Guards:** seen accuracy within 2 pts; non-conflict "yes" accuracy within 1 pt.
- **Success:** mean paired difference >= 3 pts AND 95% CI excludes 0 AND guards pass.
- **Seeds (v4.2):** k = 16, fresh seeds **5-20** (seeds 0-4 chose the dose on dev, so they are not reused). Two Kaggle sessions: seeds 5-12 plus the frozen model, then seeds 13-20.
- **Test size (v4.1):** 2000 scenes = 500 existing (never read) + 1500 new in namespace `test_ext` (ids `x00000`-`x01499`).
- Never drop a run, never re-run a seed. A crashed run is resumed, not re-seeded.
- d=1 supply check for seeds 5-20 passed (multiple 3.0, required 2.0). Recorded limitation: seeds share d=1 examples (sa_d030 sets share about 9.7% of d=1 examples pairwise; 594 of 720 pool d=1 examples used), so the t interval may be slightly narrow.
- Planning numbers (code-produced, `reports/stage6c/test_study_plan.md`): paired MDD 7.04 pts at 2000 scenes, k=16 (point sd); power about 0.875 at a true effect of 7.8 (point sd), 0.26 at the upper-95 sd. Conflict-item count of 477 was ASSUMED; the new scenes give 0.2213 per scene vs 0.2387 assumed, so the realised total is nearer 440-450 and power is slightly optimistic. GPU about 12.1 h total (6.2 h + 5.9 h), eval item counts and 1 h CPU prep per session ASSUMED.

## 4. Current status (where we stopped)
- All code, configs, manifests, tests, protocol v4.2 and the Kaggle cell are committed and pushed (`13e4356`). 103 tests pass. Dry run of all 32 runs plus the analysis works on CPU.
- **Session 1 first attempt failed** because the Stage 7 job was not yet on GitHub (Kaggle checked out `737daf0`). Nothing ran, no test item was read. Fix: re-run the cell; the log must start with `13e4356`.
- **Next steps for the owner:** run session 1 (seeds 5-12 + frozen) and session 2 (seeds 13-20) on Kaggle using `kaggle/STAGE7_CELL.md` (GPU T4 accelerator must be selected; the cell has an `nvidia-smi` check). Send both zips back.
- **Then:** copy `frozen.json` and all 32 `run_*_seed*.json` (not `preds_*`) into `reports/stage7/`, run `python scripts/analyse_stage7.py` (refuses unless all 32 runs are present), write the short summary, commit.
- The owner's approval of the frozen protocol is needed before the real test run; re-running the cell was treated as that approval but it was never stated explicitly. Confirm it.
- Still open from earlier: fill the blanks in `docs/supervisor_log.md`; plug-in refactor per `docs/architecture.md` is deferred.

## 5. Standing rules (follow these)
- Do not change the primary metric, criteria or test set after seeing results. Protocol changes go into `PROTOCOL.md` with a dated reason, committed before any results exist.
- Keep all seeds, never drop runs. DEV / PILOT ONLY banner on dev outputs.
- Never commit data, images, checkpoints, tokens or large outputs.
- Keep tests passing and add tests for every new component.
- Results go to `reports/stageN/` as JSON plus a short markdown summary.
- Give the exact Kaggle cell. Small commits with clear messages.
- **Never read the existing test set.** Never report a number the code did not produce; mark ASSUMED numbers.
- Ask before design decisions. Never print tokens.
- The owner runs the Kaggle GPU jobs; the assistant does not.
- Commit attribution line: `Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>` (use whatever attribution the tool in use specifies).

## 6. Key files
- `PROTOCOL.md`, `docs/decision_log.md`, `docs/architecture.md`, `docs/supervisor_log.md`
- `configs/stage7.yaml`, `configs/test_ext.yaml`
- `scripts/build_stage7.py` (selections, supply check, overlap), `scripts/build_test_ext.py`, `scripts/analyse_stage7.py`, `scripts/plan_test_study.py`
- `colab/stage7_test.py` (the GPU job), `src/siftvqa/teststudy.py` (success rule, analysis), `src/siftvqa/variance.py`
- `kaggle/STAGE7_CELL.md` (the cell for both sessions), `reports/stage6c/` (dev results and the test-study plan)
- `data/manifests/stage7_manifest.json`, `data/manifests/test_ext_manifest.json`
- Python env: `.venv` in the repo; run tests with `python -m pytest -q` (about 2 minutes).

## 7. Kaggle cell (session 1; session 2 changes `s1` to `s2` twice and the last line to `--seeds 13-20`)
```
%%bash
set -euo pipefail
nvidia-smi -L || { echo "STOP: no GPU. Set Accelerator to GPU T4 in the notebook settings."; exit 1; }
export CUDA_VISIBLE_DEVICES=0 HF_HOME=/kaggle/temp/hf
R=/kaggle/temp/fyp-pilot-shortcut
O=/kaggle/working/stage7_results_s1
mkdir -p $O
trap 'cd /kaggle/working && python -m zipfile -c stage7_results_s1.zip stage7_results_s1/' EXIT
[ -d $R ] || git clone -q https://github.com/akram-gazali/fyp-pilot-shortcut.git $R
cd $R
git fetch -q origin && git reset -q --hard origin/main && git log -1 --oneline
python scripts/install_pinned.py
pip -q install -e .
python colab/stage7_test.py all --seeds 5-12 --out $O
```
Pip dependency warnings printed on Kaggle (google-colab, gradio, etc.) are normal.
