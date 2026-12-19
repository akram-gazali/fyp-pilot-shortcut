# Stage 11a Kaggle job (DEV / PILOT ONLY): headroom pilot for compositional splits on SmolVLM2, one session
Active since 2026-12-18 (owner approval; PROTOCOL.md "Stage 11a (dev)"). **The cell is pinned to commit `918beafc76bc591ae3e03e74651c3b458ffd7a53`: do not edit the hash, even if the repository has moved on.**
Accelerator **GPU T4**, Internet **On**. About 3.7 h (1-epoch and 4-epoch training times and evaluation speed measured in Stage 10b; setup 0.35 h ASSUMED; margin under the 4.5 h limit about 0.8 h). Per split C, R, Q: the frozen model, random arm at 1 and 4 epochs and the oracle arm at 4 epochs, seeds 0-2. The job first rebuilds the Stage 11a data from seeds, renders every image, and checks them against the committed manifest. If the session ends early, rerun the same cell with the output folder kept: completed runs are skipped (remove the `rm -rf $O` line only for that resume).
```
%%bash
set -euo pipefail
nvidia-smi -L || { echo "STOP: no GPU. Set Accelerator to GPU T4 in the notebook settings."; exit 1; }
export CUDA_VISIBLE_DEVICES=0 HF_HOME=/kaggle/temp/hf
C=918beafc76bc591ae3e03e74651c3b458ffd7a53
R=/kaggle/temp/fyp-pilot-shortcut
O=/kaggle/working/stage11a_results
rm -rf $O
mkdir -p $O
trap 'cd /kaggle/working && python -m zipfile -c stage11a_results.zip stage11a_results/' EXIT
[ -d $R ] || git clone -q https://github.com/akram-gazali/fyp-pilot-shortcut.git $R
cd $R
git fetch -q origin && git checkout -q -f $C
echo "commit $(git rev-parse HEAD)"; git log -1 --oneline
python scripts/install_pinned.py
pip -q install -e .
python colab/stage11a_headroom.py all --out $O
```
Expected in the log: `commit 918beafc76bc591ae3e03e74651c3b458ffd7a53`; `hash match with committed Stage 11a manifest: True`; an `image check: ... all present` line; the banner `DEV / PILOT ONLY - NOT RESULTS (Stage 11a: headroom pilot, compositional splits)`; then the frozen scores and the runs per split, and the summary with the Go rule.
A hash mismatch or a stop message ends the job: do not work around it, send the log. Output tab: `stage11a_results.zip` (written even if a step fails). Send it back.
