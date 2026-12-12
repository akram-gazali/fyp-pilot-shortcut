# Stage 9 Kaggle job (TEST STUDY, PROTOCOL.md version 6 ACTIVE, success rule amended by 6.1): three sessions
Three separate notebook sessions, each: Accelerator **GPU T4** (T4 x2 also works; one GPU is used), Internet **On**. **Check the Accelerator before you save.**
Three arms (sift_d030, loss_hard_mining, matched_random) x seeds 21-36 = 48 training runs plus one frozen run, 9,936 evaluation items per run.
Estimated GPU time (per-item and training times measured in Stage 7; load and setup ASSUMED): session 1 about 4.5 h, session 2 about 4.5 h, session 3 about 5.3 h, about 14.3 h in all.
**Check the remaining weekly quota before each session.** The sessions are independent; run them one after the other.
Paste as the only cell, then **Save Version > Save & Run All**. The log must start with the commit line of the latest push (see the message that gave you these cells).
All three sessions must run on the same commit: a change to the training sets, scenes or config changes the fingerprint and the analysis refuses to merge.

## Session 1: frozen model + seeds 21-25 (16 runs)
```
%%bash
set -euo pipefail
nvidia-smi -L || { echo "STOP: no GPU. Set Accelerator to GPU T4 in the notebook settings."; exit 1; }
export CUDA_VISIBLE_DEVICES=0 HF_HOME=/kaggle/temp/hf
R=/kaggle/temp/fyp-pilot-shortcut
O=/kaggle/working/stage9_results_s1
mkdir -p $O
trap 'cd /kaggle/working && python -m zipfile -c stage9_results_s1.zip stage9_results_s1/' EXIT
[ -d $R ] || git clone -q https://github.com/akram-gazali/fyp-pilot-shortcut.git $R
cd $R
git fetch -q origin && git reset -q --hard origin/main && git log -1 --oneline
python scripts/install_pinned.py
pip -q install -e .
python colab/stage9_test.py all --seeds 21-25 --out $O
```

## Session 2: seeds 26-30 (15 runs)
```
%%bash
set -euo pipefail
nvidia-smi -L || { echo "STOP: no GPU. Set Accelerator to GPU T4 in the notebook settings."; exit 1; }
export CUDA_VISIBLE_DEVICES=0 HF_HOME=/kaggle/temp/hf
R=/kaggle/temp/fyp-pilot-shortcut
O=/kaggle/working/stage9_results_s2
mkdir -p $O
trap 'cd /kaggle/working && python -m zipfile -c stage9_results_s2.zip stage9_results_s2/' EXIT
[ -d $R ] || git clone -q https://github.com/akram-gazali/fyp-pilot-shortcut.git $R
cd $R
git fetch -q origin && git reset -q --hard origin/main && git log -1 --oneline
python scripts/install_pinned.py
pip -q install -e .
python colab/stage9_test.py all --seeds 26-30 --out $O
```

## Session 3: seeds 31-36 (18 runs)
```
%%bash
set -euo pipefail
nvidia-smi -L || { echo "STOP: no GPU. Set Accelerator to GPU T4 in the notebook settings."; exit 1; }
export CUDA_VISIBLE_DEVICES=0 HF_HOME=/kaggle/temp/hf
R=/kaggle/temp/fyp-pilot-shortcut
O=/kaggle/working/stage9_results_s3
mkdir -p $O
trap 'cd /kaggle/working && python -m zipfile -c stage9_results_s3.zip stage9_results_s3/' EXIT
[ -d $R ] || git clone -q https://github.com/akram-gazali/fyp-pilot-shortcut.git $R
cd $R
git fetch -q origin && git reset -q --hard origin/main && git log -1 --oneline
python scripts/install_pinned.py
pip -q install -e .
python colab/stage9_test.py all --seeds 31-36 --out $O
```

Expected in each log: the commit line; `torch left at ...`; `hash match with committed dev manifest: True`, `... Stage 9 manifest: True`, `... test_ext2 manifest: True`;
the banner `TEST STUDY - PROTOCOL v6`; `eval items per run: 9936 (trained-template conflict items 1703, compare_cx conflict items 982)`; one line per finished run, about 17 minutes each.
Session 1 prints the `frozen` line first. A hash mismatch, a missing image or a training set with the held-out combination stops the job: do not work around it, send the log.
A rerun of the same cell in the same session skips completed runs; results are never overwritten.
Output tab: the zip of that session (written even if a step fails). Send all three; no result is read or analysed before all 48 runs are present.
