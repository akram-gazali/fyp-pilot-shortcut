# Stage 8a Kaggle job (DEV / PILOT ONLY, PROTOCOL v5): frozen-headroom check + frozen-model pool scores
New notebook, Accelerator **GPU T4** (T4 x2 also works; one GPU is used), Internet **On**. **Check the Accelerator before you save.**
No model is trained: the frozen model scores the four candidate held-out templates (3905 questions) and the 14,400 selectable pool questions.
Estimated GPU time about 0.7 h (pool scoring 0.36 h, candidates 0.07 h, setup 0.25 h; the per-item time for pool scoring is ASSUMED, the rest comes from Stage 6c timings).
Paste as the only cell, then **Save Version > Save & Run All**. The log must start with the commit line of the latest push (see the message that gave you this cell).

```
%%bash
set -euo pipefail
nvidia-smi -L || { echo "STOP: no GPU. Set Accelerator to GPU T4 in the notebook settings."; exit 1; }
export CUDA_VISIBLE_DEVICES=0 HF_HOME=/kaggle/temp/hf
R=/kaggle/temp/fyp-pilot-shortcut
O=/kaggle/working/stage8a_results
mkdir -p $O
trap 'cd /kaggle/working && python -m zipfile -c stage8a_results.zip stage8a_results/' EXIT
[ -d $R ] || git clone -q https://github.com/akram-gazali/fyp-pilot-shortcut.git $R
cd $R
git fetch -q origin && git reset -q --hard origin/main && git log -1 --oneline
python scripts/install_pinned.py
pip -q install -e .
python colab/stage8a_headroom.py all --out $O
```

Expected in the log: the commit line; `torch left at ...`; `hash match with committed dev manifest: True` and `hash match with committed Stage 8a manifest: True`;
the banner; `candidate items: 3905; pool questions to score: 14400`; the headroom table (four rows: compare_cx, compare_cc, compare_cs, compare_cr; every row is
listed whether or not it qualifies); eight `pool scores part` lines; `pool_scores.npz: 14400 questions`. A hash mismatch, a missing image, a candidate with no
questions or an answer that is not 2 tokens stops the job with an error: do not work around it, send the log. A rerun in the same session skips completed parts.

Output tab: `stage8a_results.zip` (written even if a step fails). Send it back; I report the headroom table to you and nothing else runs until you choose the Stage 8b templates.
