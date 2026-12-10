# Stage 8c Kaggle job (DEV / PILOT ONLY, PROTOCOL.md "Stage 8c"): CLEVR CoGenT frozen headroom (D1) + SmolVLM2 fit check (D2), ONE session
Notebook settings: Accelerator **GPU T4** (T4 x2 also works; one GPU is used), Internet **On**. **Check the Accelerator before you save.**
Paste as the only cell, then **Save Version > Save & Run All**. The log must start with the commit line of the latest push (see the message that gave you this cell).
Estimated GPU time (ASSUMED parts marked in PROTOCOL.md): expected about 1.0 h, worst case about 2 h, cap 4 h.
Downloads: CLEVR valA/valB JSONs (about 50 MB) and about 2,300 images (about 440 MB) from dl.fbaipublicfiles.com by range requests (not the 24.7 GB zip), SmolVLM2 weights (about 9 GB, Hugging Face). Nothing is committed.
Log-probs of every yes/no eval item are saved (default ON).

```
%%bash
set -euo pipefail
nvidia-smi -L || { echo "STOP: no GPU. Set Accelerator to GPU T4 in the notebook settings."; exit 1; }
export CUDA_VISIBLE_DEVICES=0 HF_HOME=/kaggle/temp/hf
R=/kaggle/temp/fyp-pilot-shortcut
O=/kaggle/working/stage8c_results
mkdir -p $O
trap 'cd /kaggle/working && python -m zipfile -c stage8c_results.zip stage8c_results/' EXIT
[ -d $R ] || git clone -q https://github.com/akram-gazali/fyp-pilot-shortcut.git $R
cd $R
git fetch -q origin && git reset -q --hard origin/main && git log -1 --oneline
python scripts/install_pinned.py
pip -q install -e .
python colab/stage8c_checks.py all --out $O
```

Expected in the log: the commit line; `torch left at ...`; the three `hash match with committed ... manifest: True` lines; the banner; `CLEVR sample: {...}` (executor_mismatch 0);
`images n/N` progress; the D1 table (six families x valA/valB, qualifies column for valB); then the D2 stages (`load_frozen`, `frozen_eval`, `lora_train_and_eval`) with `choice n/2486` and `step n loss ...` lines
and the D2 summary. A stage that fails is written into `smolvlm_fit.json` with its error and the job still finishes: that is a result, send it. A hash mismatch, a zip size that differs from the recorded
24,719,655,191 bytes, or an executor disagreement above 0.5% stops D1 with an error: do not work around it, send the log.
Output tab: `stage8c_results.zip` (written even if a step fails). Send it; I report D1 and D2 (descriptive, no pass/fail beyond the rule fixed in PROTOCOL.md).
