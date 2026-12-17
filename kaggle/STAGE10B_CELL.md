# Stage 10b Kaggle job (DEV / PILOT ONLY): SmolVLM2 planted tint shortcut, one session
Active since 2026-12-16 (owner approval; PROTOCOL.md "Stage 10b (dev)"). **The cell is pinned to commit `1eb85ac`: do not edit the hash, even if the repository has moved on.**
Accelerator **GPU T4**, Internet **On**. About 3.1 h (1-epoch run time and evaluation speed measured in Stage 9s / 10a; 4-epoch training time and setup ASSUMED, as in PROTOCOL.md). The frozen model, then 18 training runs (3 arms x 1 and 4 epochs x seeds 0-2), 2,500 evaluation items per run. No pool scoring. The job first rebuilds the dev data and the tinted data from seeds and checks both against the committed manifests.
```
%%bash
set -euo pipefail
nvidia-smi -L || { echo "STOP: no GPU. Set Accelerator to GPU T4 in the notebook settings."; exit 1; }
export CUDA_VISIBLE_DEVICES=0 HF_HOME=/kaggle/temp/hf
C=1eb85acd074bb2af3dc44996e366a6dbda3138c1
R=/kaggle/temp/fyp-pilot-shortcut
O=/kaggle/working/stage10b_results
rm -rf $O   # run 1 crashed before training: recompute everything, including the frozen model
mkdir -p $O
trap 'cd /kaggle/working && python -m zipfile -c stage10b_results.zip stage10b_results/' EXIT
[ -d $R ] || git clone -q https://github.com/akram-gazali/fyp-pilot-shortcut.git $R
cd $R
git fetch -q origin && git checkout -q -f $C
echo "commit $(git rev-parse HEAD)"; git log -1 --oneline
python scripts/install_pinned.py
pip -q install -e .
python colab/stage10b_planted.py all --out $O
```
Expected in the log: `commit 1eb85acd074bb2af3dc44996e366a6dbda3138c1`; `hash match with committed dev manifest: True` and `hash match with committed Stage 10b manifest: True`; `image check: 2049 distinct training images, 2500 eval images, all present`; the banner `DEV / PILOT ONLY - NOT RESULTS (Stage 10b: planted tint shortcut, SmolVLM2)`; `eval items per run: 2500; seeds [0, 1, 2]; epochs [1, 4]; 18 runs`; `frozen`, then eighteen `run_<arm>_ep<1|4>_seed<N>` lines (4-epoch runs show `step 400` in training); the summary with the next-step rule and the template-rule re-check.
A hash mismatch or a stop message ends the job: do not work around it, send the log. Output tab: `stage10b_results.zip` (written even if a step fails). Send it back.
