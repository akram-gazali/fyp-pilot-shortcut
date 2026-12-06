# Stage 6b Kaggle job (DEV / PILOT ONLY)
New notebook, Accelerator **GPU T4 x2** or **T4** (one GPU is used), Internet **On**. About 2.5 GPU-hours estimated;
have at least 3.5 left. Paste this as the only cell, then **Save Version > Save & Run All**.

```
%%bash
set -euo pipefail
nvidia-smi -L || { echo "STOP: no GPU. Set Accelerator to GPU T4 in the notebook settings."; exit 1; }
export CUDA_VISIBLE_DEVICES=0 HF_HOME=/kaggle/temp/hf
R=/kaggle/temp/fyp-pilot-shortcut
O=/kaggle/working/stage6b_results
mkdir -p $O
trap 'cd /kaggle/working && python -m zipfile -c stage6b_results.zip stage6b_results/' EXIT
[ -d $R ] || git clone -q https://github.com/akram-gazali/fyp-pilot-shortcut.git $R
cd $R
git fetch -q origin && git reset -q --hard origin/main && git log -1 --oneline
python scripts/install_pinned.py
pip -q install -e .
python colab/stage6b_dose.py all --out $O
```

Expected in the log: the commit line; `torch left at ...`; `hash match with committed dev manifest: True`;
`hash match with committed Stage 6b manifest: True` (both after several minutes of CPU work);
`eval items per run: 2838 (...); 20 runs`; lines `[1/20]` to `[20/20]`, about 7 minutes apart; the summary.

Output tab: `stage6b_results.zip` (written even if a step fails, with whatever finished; runs go seed by seed).
Send the zip back, or the last 20 log lines if it fails.
