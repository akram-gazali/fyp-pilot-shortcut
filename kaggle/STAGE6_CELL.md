# Stage 6 Kaggle job (DEV / PILOT ONLY)
New notebook, Accelerator **GPU T4**, Internet **On**. Check your remaining weekly GPU hours first.
Paste this as the only cell, then **Save Version > Save & Run All**.

```
%%bash
set -euo pipefail
nvidia-smi -L || { echo "STOP: no GPU. Set Accelerator to GPU T4 in the notebook settings."; exit 1; }
export CUDA_VISIBLE_DEVICES=0 HF_HOME=/kaggle/temp/hf
R=/kaggle/temp/fyp-pilot-shortcut
O=/kaggle/working/stage6_results
mkdir -p $O
trap 'cd /kaggle/working && python -m zipfile -c stage6_results.zip stage6_results/' EXIT
[ -d $R ] || git clone -q https://github.com/akram-gazali/fyp-pilot-shortcut.git $R
cd $R
git fetch -q origin && git reset -q --hard origin/main && git log -1 --oneline
python scripts/install_pinned.py
pip -q install -e .
python colab/stage6_variance.py all --out $O
```

Expected in the log: the commit line; `torch left at ...`; `hash match with committed dev manifest: True`
(after several minutes of CPU work); `eval items per run: 5372`; `frozen.json`; six `run_*.json` lines; the summary table.

Output tab: `stage6_results.zip` (written even if a step fails, with whatever finished). Rerunning the cell in the same
session skips completed runs. Send the zip back, or the last 20 log lines if it fails.
