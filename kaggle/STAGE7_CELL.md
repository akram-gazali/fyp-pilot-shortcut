# TEST STUDY Kaggle job (PROTOCOL v4.1 and v4.2). DO NOT RUN until the owner has approved the frozen protocol.
Two sessions, because one session cannot hold all 32 runs: session 1 = seeds 5-12 plus the frozen model, session 2 = seeds 13-20.
Each: New notebook, Accelerator **GPU T4** (T4 x2 also works; one GPU is used), Internet **On**. **Check the Accelerator before you save.**
Estimated GPU time (code-produced, `reports/stage6c/test_study_plan.md`; eval item counts and 1 h CPU preparation per session ASSUMED):
session 1 about 6.2 h, session 2 about 5.9 h. Have the quota for each before starting. Paste as the only cell, then **Save Version > Save & Run All**.

Session 1 (seeds 5-12, with the frozen model):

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

Session 2 (seeds 13-20): the same cell with `O=/kaggle/working/stage7_results_s2`, the zip name `stage7_results_s2.zip`, and the last line
`python colab/stage7_test.py all --seeds 13-20 --out $O`.

Expected in the log: the commit line; `torch left at ...`; `hash match with committed manifests` for Stage 1-3 (all True), then
`hash match with committed dev manifest: True`, `... Stage 7 manifest: True`, `... test_ext manifest: True`; the protocol banner; the supply
numbers are checked at build time (count_cs 480 d=1 available for 160 needed, exists_cs 240 for 80). Then `frozen.json` (session 1) and 16
`run_*.json` lines per session (8 seeds x 2 arms). A mismatch of any hash, a missing image, or any d=1 shortfall stops the job with an error; do not work around it,
send the log. The job never overwrites a result; rerunning the cell in the same session skips completed runs.

Output tab: the zip (written even if a step fails). Send both zips back. The analysis (`python scripts/analyse_stage7.py`) refuses to run unless
all 32 runs are present, and I do not read any result before both sessions are in.
