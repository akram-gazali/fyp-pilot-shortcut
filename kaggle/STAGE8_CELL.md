# Stage 8b Kaggle job (DEV / PILOT ONLY, PROTOCOL v5): selector comparison on compare_cx, two sessions
Two separate notebook sessions, each: Accelerator **GPU T4** (T4 x2 also works; one GPU is used), Internet **On**. **Check the Accelerator before you save.**
Seven selectors x seeds 0-4 = 35 training runs plus one frozen run, 2486 evaluation items per run (1500 seen + 986 compare_cx, originals only).
Estimated GPU time (extrapolated from Stage 6b/6c timings, setup ASSUMED): session 1 about 2.3 to 2.5 h, session 2 about 1.6 to 1.7 h, about 3.9 to 4.3 h in all.
Paste as the only cell, then **Save Version > Save & Run All**. The log must start with the commit line of the latest push (see the message that gave you these cells).
Run session 2 only after session 1 has finished and you have its zip (the sessions are independent, but do not run them at the same time on one GPU quota).

## Session 1: frozen model + seeds 0, 1, 2 (21 runs)
```
%%bash
set -euo pipefail
nvidia-smi -L || { echo "STOP: no GPU. Set Accelerator to GPU T4 in the notebook settings."; exit 1; }
export CUDA_VISIBLE_DEVICES=0 HF_HOME=/kaggle/temp/hf
R=/kaggle/temp/fyp-pilot-shortcut
O=/kaggle/working/stage8_results_s1
mkdir -p $O
trap 'cd /kaggle/working && python -m zipfile -c stage8_results_s1.zip stage8_results_s1/' EXIT
[ -d $R ] || git clone -q https://github.com/akram-gazali/fyp-pilot-shortcut.git $R
cd $R
git fetch -q origin && git reset -q --hard origin/main && git log -1 --oneline
python scripts/install_pinned.py
pip -q install -e .
python colab/stage8_selectors.py all --seeds 0-2 --out $O
```

## Session 2: seeds 3, 4 (14 runs)
```
%%bash
set -euo pipefail
nvidia-smi -L || { echo "STOP: no GPU. Set Accelerator to GPU T4 in the notebook settings."; exit 1; }
export CUDA_VISIBLE_DEVICES=0 HF_HOME=/kaggle/temp/hf
R=/kaggle/temp/fyp-pilot-shortcut
O=/kaggle/working/stage8_results_s2
mkdir -p $O
trap 'cd /kaggle/working && python -m zipfile -c stage8_results_s2.zip stage8_results_s2/' EXIT
[ -d $R ] || git clone -q https://github.com/akram-gazali/fyp-pilot-shortcut.git $R
cd $R
git fetch -q origin && git reset -q --hard origin/main && git log -1 --oneline
python scripts/install_pinned.py
pip -q install -e .
python colab/stage8_selectors.py all --seeds 3-4 --out $O
```

Expected in the log (each session): the commit line; `torch left at ...`; `hash match with committed dev manifest: True`, `hash match with committed Stage 8a manifest: True`
and `hash match with committed Stage 8b manifest: True`; the banner; `eval items per run: 2486 (2486 originals; conflict items {'compare_cx': 226}); seeds [...]; 21 runs`
(14 in session 2); one line per finished run (`run_<arm>_seed<k> {"heldout_conflict_pct": ..., "plain_seen": ..., "wall_s": ...}`), about 5 to 6 minutes each, `[n/21]`.
Session 1 also prints the `frozen` line first. A hash mismatch, a missing image or an arm with a held-out combination stops the job with an error: do not work around it, send the log.
A rerun of the same cell in the same session skips completed runs; results are never overwritten.

Output tab: `stage8_results_s1.zip` and `stage8_results_s2.zip` (each written even if a step fails). Send both; I merge them, run the analysis (no pass/fail, effect sizes with intervals) and report.
