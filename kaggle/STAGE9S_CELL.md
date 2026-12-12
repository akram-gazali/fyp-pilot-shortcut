# Stage 9s Kaggle job (DEV / PILOT ONLY, DRAFT): SmolVLM2 exploratory dev run, one session
**DO NOT RUN YET.** PROTOCOL.md "Stage 9s" is a draft; the job stops at once while `configs/stage9s.yaml` says `active: false`.
Accelerator **GPU T4**, Internet **On**. About 2.0 h (training and evaluation times measured in Stage 8c; pool-scoring speed and setup ASSUMED). Pool scoring with SmolVLM2, then 12 training runs plus the frozen model.
```
%%bash
set -euo pipefail
nvidia-smi -L || { echo "STOP: no GPU. Set Accelerator to GPU T4 in the notebook settings."; exit 1; }
export CUDA_VISIBLE_DEVICES=0 HF_HOME=/kaggle/temp/hf
R=/kaggle/temp/fyp-pilot-shortcut
O=/kaggle/working/stage9s_results
mkdir -p $O
trap 'cd /kaggle/working && python -m zipfile -c stage9s_results.zip stage9s_results/' EXIT
[ -d $R ] || git clone -q https://github.com/akram-gazali/fyp-pilot-shortcut.git $R
cd $R
git fetch -q origin && git reset -q --hard origin/main && git log -1 --oneline
python scripts/install_pinned.py
pip -q install -e .
python colab/stage9s_smolvlm.py all --out $O
```
Expected: the commit line; the dev, Stage 8a and Stage 8b hash-match lines; the Stage 9s banner; `eval items per run: 2486`; eight `pool loss part` lines; `frozen`, then twelve `run_...` lines; the summary. Send `stage9s_results.zip`.
