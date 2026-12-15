# Stage 9s Kaggle job (DEV / PILOT ONLY): SmolVLM2 exploratory dev run, one session
Active since 2026-12-13 (owner approval; PROTOCOL.md "Stage 9s"). **The cell is pinned to commit `dc0a738`: do not edit the hash, even if the repository has moved on.**
Accelerator **GPU T4**, Internet **On**. About 2.0 h (training and evaluation times measured in Stage 8c; pool-scoring speed and setup ASSUMED). Pool scoring with SmolVLM2 (8 parts), then the frozen model and 12 training runs.
```
%%bash
set -euo pipefail
nvidia-smi -L || { echo "STOP: no GPU. Set Accelerator to GPU T4 in the notebook settings."; exit 1; }
export CUDA_VISIBLE_DEVICES=0 HF_HOME=/kaggle/temp/hf
C=dc0a73865d2611ec290dc7ede83d3084ad58f124
R=/kaggle/temp/fyp-pilot-shortcut
O=/kaggle/working/stage9s_results
mkdir -p $O
trap 'cd /kaggle/working && python -m zipfile -c stage9s_results.zip stage9s_results/' EXIT
[ -d $R ] || git clone -q https://github.com/akram-gazali/fyp-pilot-shortcut.git $R
cd $R
git fetch -q origin && git checkout -q -f $C
echo "commit $(git rev-parse HEAD)"; git log -1 --oneline
python scripts/install_pinned.py
pip -q install -e .
python colab/stage9s_smolvlm.py all --out $O
```
Expected in the log: `commit dc0a73865d2611ec290dc7ede83d3084ad58f124`; `hash match with committed dev manifest: True`, `... Stage 8a manifest: True`, `... Stage 8b manifest: True`; the banner `DEV / PILOT ONLY - NOT RESULTS (Stage 9s: SmolVLM2 exploratory selector run)`; `eval items per run: 2486; seeds [0, 1, 2]; 12 runs`; eight `pool loss part` lines; `frozen`, then twelve `run_...` lines; the summary.
A hash mismatch or a stop message ends the job: do not work around it, send the log. Output tab: `stage9s_results.zip` (written even if a step fails). Send it back.
