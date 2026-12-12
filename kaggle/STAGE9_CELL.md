# Stage 9 Kaggle job (TEST STUDY, PROTOCOL.md versions 6, 6.1, 6.2): four sessions

24 seeds (21-44) x 3 arms = 72 training runs, plus one frozen run in session 1; 9,936 evaluation items per run. **Every cell is pinned to commit `917df5d`**: do not edit the hash, even if the repository has moved on.
Each session: a separate notebook, Accelerator **GPU T4** (T4 x2 also works; one GPU is used), Internet **On**. Paste as the only cell, then **Save Version > Save & Run All**.
Estimated GPU time, 21.44 h in all (training and scoring times measured in Stage 7; 0.25 h setup per session ASSUMED). **Check the remaining weekly quota before each session.**

## Session 1: seeds 21-26 plus the frozen model (18 training runs; about 5.54 h = 5.29 h measured basis + 0.25 h assumed)
```
%%bash
set -euo pipefail
nvidia-smi -L || { echo "STOP: no GPU. Set Accelerator to GPU T4 in the notebook settings."; exit 1; }
export CUDA_VISIBLE_DEVICES=0 HF_HOME=/kaggle/temp/hf
C=917df5d53e6cf8fe75791e137744fd6d200ac6cb
R=/kaggle/temp/fyp-pilot-shortcut
O=/kaggle/working/stage9_results_s1
mkdir -p $O
trap 'cd /kaggle/working && python -m zipfile -c stage9_results_s1.zip stage9_results_s1/' EXIT
[ -d $R ] || git clone -q https://github.com/akram-gazali/fyp-pilot-shortcut.git $R
cd $R
git fetch -q origin && git checkout -q -f $C && git log -1 --oneline
python scripts/install_pinned.py
pip -q install -e .
python colab/stage9_test.py all --seeds 21-26 --out $O
```

## Session 2: seeds 27-32 (18 training runs; about 5.3 h = 5.05 h measured basis + 0.25 h assumed)
```
%%bash
set -euo pipefail
nvidia-smi -L || { echo "STOP: no GPU. Set Accelerator to GPU T4 in the notebook settings."; exit 1; }
export CUDA_VISIBLE_DEVICES=0 HF_HOME=/kaggle/temp/hf
C=917df5d53e6cf8fe75791e137744fd6d200ac6cb
R=/kaggle/temp/fyp-pilot-shortcut
O=/kaggle/working/stage9_results_s2
mkdir -p $O
trap 'cd /kaggle/working && python -m zipfile -c stage9_results_s2.zip stage9_results_s2/' EXIT
[ -d $R ] || git clone -q https://github.com/akram-gazali/fyp-pilot-shortcut.git $R
cd $R
git fetch -q origin && git checkout -q -f $C && git log -1 --oneline
python scripts/install_pinned.py
pip -q install -e .
python colab/stage9_test.py all --seeds 27-32 --out $O
```

## Session 3: seeds 33-38 (18 training runs; about 5.3 h = 5.05 h measured basis + 0.25 h assumed)
```
%%bash
set -euo pipefail
nvidia-smi -L || { echo "STOP: no GPU. Set Accelerator to GPU T4 in the notebook settings."; exit 1; }
export CUDA_VISIBLE_DEVICES=0 HF_HOME=/kaggle/temp/hf
C=917df5d53e6cf8fe75791e137744fd6d200ac6cb
R=/kaggle/temp/fyp-pilot-shortcut
O=/kaggle/working/stage9_results_s3
mkdir -p $O
trap 'cd /kaggle/working && python -m zipfile -c stage9_results_s3.zip stage9_results_s3/' EXIT
[ -d $R ] || git clone -q https://github.com/akram-gazali/fyp-pilot-shortcut.git $R
cd $R
git fetch -q origin && git checkout -q -f $C && git log -1 --oneline
python scripts/install_pinned.py
pip -q install -e .
python colab/stage9_test.py all --seeds 33-38 --out $O
```

## Session 4: seeds 39-44 (18 training runs; about 5.3 h = 5.05 h measured basis + 0.25 h assumed)
```
%%bash
set -euo pipefail
nvidia-smi -L || { echo "STOP: no GPU. Set Accelerator to GPU T4 in the notebook settings."; exit 1; }
export CUDA_VISIBLE_DEVICES=0 HF_HOME=/kaggle/temp/hf
C=917df5d53e6cf8fe75791e137744fd6d200ac6cb
R=/kaggle/temp/fyp-pilot-shortcut
O=/kaggle/working/stage9_results_s4
mkdir -p $O
trap 'cd /kaggle/working && python -m zipfile -c stage9_results_s4.zip stage9_results_s4/' EXIT
[ -d $R ] || git clone -q https://github.com/akram-gazali/fyp-pilot-shortcut.git $R
cd $R
git fetch -q origin && git checkout -q -f $C && git log -1 --oneline
python scripts/install_pinned.py
pip -q install -e .
python colab/stage9_test.py all --seeds 39-44 --out $O
```

Expected in each log: `917df5d ...` as the commit line; `torch left at ...`; `hash match with committed dev manifest: True`, `... Stage 9 manifest: True`, `... test_ext2 manifest: True`; `commit 917df5d53e6cf8fe75791e137744fd6d200ac6cb (dirty: False); fingerprint ...` (**the fingerprint must be the same in all four logs**); the banner; `eval items per run: 9936 (trained-template conflict items 1703, compare_cx conflict items 982)`; one line per finished run, about 17 minutes each.
A hash mismatch, a modified tree, a missing image or a training set with the held-out combination stops the job: do not work around it, send the log. A session that fails or times out is run again with the same cell (a new notebook repeats its runs; nothing is dropped or re-seeded).
Output tab: the zip of that session (written even if a step fails). Send all four; nothing is merged or analysed until all 72 runs and the frozen run are present.
