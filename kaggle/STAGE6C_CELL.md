# Stage 6c Kaggle job (DEV / PILOT ONLY): option (a) dev check
New notebook, Accelerator **GPU T4** (T4 x2 also works; one GPU is used), Internet **On**. Estimated about 2.6 GPU-hours
(`reports/stage6c/held_out_items.md`); have at least 3.5 left. Paste this as the only cell, then **Save Version > Save & Run All**.

```
%%bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=0 HF_HOME=/kaggle/temp/hf
R=/kaggle/temp/fyp-pilot-shortcut
O=/kaggle/working/stage6c_results
mkdir -p $O
trap 'cd /kaggle/working && python -m zipfile -c stage6c_results.zip stage6c_results/' EXIT
[ -d $R ] || git clone -q https://github.com/akram-gazali/fyp-pilot-shortcut.git $R
cd $R
git fetch -q origin && git reset -q --hard origin/main && git log -1 --oneline
python scripts/install_pinned.py
pip -q install -e .
python colab/stage6c_heldout.py all --out $O
```

Expected in the log: the commit line; `torch left at ...`; three `hash match ... True` lines (dev, Stage 6b, Stage 6c; about 5 minutes
of CPU work in total); `eval items per run: 4104 (...)`; a `frozen` line; then `[1/15]` to `[15/15]`, about 9 minutes apart; the summary.

Output tab: `stage6c_results.zip` (written even if a step fails, with whatever finished; runs go seed by seed).
Send the zip back, or the last 20 log lines if it fails.
