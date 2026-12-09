# Stage 7 test study: run notes (2026-12-09)

**TEST STUDY - PROTOCOL v4.1/4.2 - RESULTS (read with the success rule in PROTOCOL.md)**

Owner approved the frozen protocol v4.2 explicitly on 2026-12-09, after both Kaggle sessions finished and before the analysis was run.

## Outcome (from `summary.md`, produced by `scripts/analyse_stage7.py`)
- Primary, held-out conflict accuracy on `compare_cs`, sa_d030 minus matched_random: **+1.128 points, 95% CI [-0.007, 2.264]**, signs 10/1/5, k = 16.
- Success rule: mean >= 3 False, interval excludes 0 False, seen guard True, non-conflict yes guard True. **Result: not supported.**
- Realised conflict items on the test: 432 (planning figure 477 was ASSUMED).
- Matched random already reaches 95.1% on the primary (frozen model 95.8%), so there is little room above it.

## Runs
- Session 1: seeds 5-12 plus the frozen model, finished 2026-12-08 11:32 UTC. Session 2: seeds 13-20, finished 2026-12-09 02:11 UTC.
- Both sessions: commit 13e4356, config fingerprint 5ee1e4ebec07691a, all hash checks True, Tesla T4, not dry runs; every training selection matches `data/manifests/stage7_manifest.json`. 32 runs plus frozen; none dropped, none re-run.
- Session metadata: `session_meta_s1.json`, `session_meta_s2.json` (the job's `run_meta.json` from each session, renamed).
- The analysis was run on a CPU from a clean export of commit 13e4356 (`git archive`), Python 3.

## Known issues in the outputs (labelling and reporting only; no effect on the success rule)
1. Per-run JSONs and `frozen.json` carry the banner "DEV / PILOT ONLY - NOT RESULTS", inherited from the Stage 6c run helper. They are test-study runs; `session_meta_*.json`, `analysis.json` and `summary.md` carry the TEST STUDY banner.
2. `git.dirty` is true in both sessions' metadata (cause not known; the Kaggle log has a `git status` line). All data and selection hashes matched the committed manifests.
3. The "Paired detectable difference" table in `summary.md` reuses the Stage 6c helper: it shows k = 5 and 8 and MDD values of None, so the realised detectable difference that PROTOCOL v4 lists under Analysis was not produced. The paired sd (2.131 [1.574, 3.299]) and psi (0.0243) are produced.
4. In `analysis.json` the frozen-model block is named `frozen_model_on_dev`; it is the frozen model on this test evaluation.
