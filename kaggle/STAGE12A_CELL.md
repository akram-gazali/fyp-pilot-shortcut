# Stage 12A Kaggle job (TEST STUDY): frozen five-case diagnostic, two sessions
**ACTIVE from 2026-12-28.** Session 1 is pinned to the activation commit `4bca22c91c1baadd17f0f0b6b118b9bb3a8f8131`. Session 1 has run. Session 2 is pinned to the calibration and amendment commit `058347f60f64cb01c15e2774050a2bf97c66ca4e`. Do not edit a filled hash, even if the repository has moved on.

Accelerator **GPU T4**, Internet **On**. Each cell clones the repository, so `.git` exists and the job can check that the calibration file is committed and unchanged. **The commit a cell names must be pushed to GitHub first.**

Estimated GPU time: session 1 about 0.5 h, session 2 about 0.7 to 1.2 h, including 1,000 extra SmolVLM2 bare-digit count items (scoring speeds measured in earlier stages; setup, data rebuild on Kaggle and generation time ASSUMED; details in `docs/decision_log.md`, 2026-12-28).

## Session 1: score `stage12_dev`
```
%%bash
set -euo pipefail
nvidia-smi -L || { echo "STOP: no GPU. Set Accelerator to GPU T4 in the notebook settings."; exit 1; }
export CUDA_VISIBLE_DEVICES=0 HF_HOME=/kaggle/temp/hf
C=4bca22c91c1baadd17f0f0b6b118b9bb3a8f8131
R=/kaggle/temp/fyp-pilot-shortcut
O=/kaggle/working/stage12a_dev
rm -rf $O
mkdir -p $O
trap 'cd /kaggle/working && python -m zipfile -c stage12a_dev.zip stage12a_dev/' EXIT
[ -d $R ] || git clone -q https://github.com/akram-gazali/fyp-pilot-shortcut.git $R
cd $R
git fetch -q origin && git checkout -q -f $C
echo "commit $(git rev-parse HEAD)"; git log -1 --oneline
python scripts/install_pinned.py
pip -q install -e .
python colab/stage12a_frozen.py prepare --out $O
python colab/stage12a_frozen.py run --split dev --out $O
```
Expected: `hash match with committed Stage 12A manifest: True`, the banner `TEST STUDY (Stage 12A)`, then one line per model. Send back `stage12a_dev.zip`.

## Between the sessions (CPU, on the laptop)
Unzip into `runs/stage12a/`, then:
```
python colab/stage12a_frozen.py analyse --fit-calibration --out runs/stage12a
```
Read the printed dev margin ranges and any grid-edge warning, commit `reports/stage12a/calibration.json`, push, and put that commit in the cell below.

## Session 2: score `stage12_test`
```
%%bash
set -euo pipefail
nvidia-smi -L || { echo "STOP: no GPU. Set Accelerator to GPU T4 in the notebook settings."; exit 1; }
export CUDA_VISIBLE_DEVICES=0 HF_HOME=/kaggle/temp/hf
C=058347f60f64cb01c15e2774050a2bf97c66ca4e
R=/kaggle/temp/fyp-pilot-shortcut
O=/kaggle/working/stage12a_test
mkdir -p $O
trap 'cd /kaggle/working && python -m zipfile -c stage12a_test.zip stage12a_test/' EXIT
[ -d $R ] || git clone -q https://github.com/akram-gazali/fyp-pilot-shortcut.git $R
cd $R
git fetch -q origin && git checkout -q -f $C
echo "commit $(git rev-parse HEAD)"; git log -1 --oneline
python scripts/install_pinned.py
pip -q install -e .
python colab/stage12a_frozen.py prepare --out $O
python colab/stage12a_frozen.py run --split test --out $O
```
`stage12_test` is scored once. A rerun after a crash skips a model whose file is complete; keep the output folder for that. A stop message ends the job: do not work around it, send the log. Send back `stage12a_test.zip`, then on the laptop: `python colab/stage12a_frozen.py analyse --out runs/stage12a`.
