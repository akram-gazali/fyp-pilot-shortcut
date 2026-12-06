# Stage 6c Kaggle job (DEV / PILOT ONLY): option (a) dev check
New notebook, Accelerator **GPU T4** (T4 x2 also works; one GPU is used), Internet **On**. **Check the Accelerator before you save:** a notebook
saved with Accelerator "None" runs on CPU and fails after about 19 minutes. Estimated about 2.7 GPU-hours (15 runs 2.25 h, frozen 0.10 h,
setup 0.31 h measured on Kaggle, model loads); have at least 3.5 left. Paste this as the only cell, then **Save Version > Save & Run All**.

```
%%bash
set -euo pipefail
nvidia-smi -L || { echo "STOP: no GPU. Set Accelerator to GPU T4 in the notebook settings."; exit 1; }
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

Expected in the log: the commit line; `torch left at ...`; three `hash match ... True` lines (dev, Stage 6b, Stage 6c; about 17 minutes
of CPU work in total on Kaggle); `eval items per run: 4104 (...)`; a `frozen` line; then `[1/15]` to `[15/15]`, about 9 minutes apart; the summary.

Output tab: `stage6c_results.zip` (written even if a step fails, with whatever finished; runs go seed by seed).
Send the zip back, or the last 20 log lines if it fails.
