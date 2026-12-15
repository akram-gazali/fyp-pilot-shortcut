# Stage 10a Kaggle job (DEV / PILOT ONLY): SmolVLM2 training-length sweep, one session
Active since 2026-12-15 (owner approval; PROTOCOL.md "Stage 10a"). **The cell is pinned to commit `546cef6`: do not edit the hash, even if the repository has moved on.**
Accelerator **GPU T4**, Internet **On**. About 3.1 h (1-epoch run time and evaluation speed measured in Stage 9s; 4-epoch training time and setup ASSUMED, as in PROTOCOL.md). The frozen model, then 18 training runs (3 arms x 1 and 4 epochs x seeds 0-2). No pool scoring.
```
%%bash
set -euo pipefail
nvidia-smi -L || { echo "STOP: no GPU. Set Accelerator to GPU T4 in the notebook settings."; exit 1; }
export CUDA_VISIBLE_DEVICES=0 HF_HOME=/kaggle/temp/hf
C=546cef6505972fa22544b524dce131514e8213e8
R=/kaggle/temp/fyp-pilot-shortcut
O=/kaggle/working/stage10a_results
mkdir -p $O
trap 'cd /kaggle/working && python -m zipfile -c stage10a_results.zip stage10a_results/' EXIT
[ -d $R ] || git clone -q https://github.com/akram-gazali/fyp-pilot-shortcut.git $R
cd $R
git fetch -q origin && git checkout -q -f $C
echo "commit $(git rev-parse HEAD)"; git log -1 --oneline
python scripts/install_pinned.py
pip -q install -e .
python colab/stage10a_length.py all --out $O
```
Expected in the log: `commit 546cef6505972fa22544b524dce131514e8213e8`; `hash match with committed dev manifest: True`, `... Stage 8a manifest: True`, `... Stage 8b manifest: True`; the banner `DEV / PILOT ONLY - NOT RESULTS (Stage 10a: training-length sweep, SmolVLM2)`; `eval items per run: 2486; seeds [0, 1, 2]; epochs [1, 4]; 18 runs`; `frozen`, then eighteen `run_<arm>_ep<1|4>_seed<N>` lines (4-epoch runs show `step 400` in training); the summary with the next-step rule.
A hash mismatch or a stop message ends the job: do not work around it, send the log. Output tab: `stage10a_results.zip` (written even if a step fails; a failed session is rerun with the same cell and skips finished runs only if the folder survived, otherwise it starts again). Send it back.
