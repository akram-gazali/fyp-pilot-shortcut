# Stage 8c Kaggle job, session 2 (DEV / PILOT ONLY, PROTOCOL.md "Stage 8c" + amendment 1): SmolVLM2 fit check (D2) and SmolVLM2 CLEVR headroom (D3)
D1 (Qwen on CLEVR) is DONE and its verdict is final (no family qualifies); this session skips it. Results of session 1: `reports/stage8c/REPORT.md`.
Notebook settings: Accelerator **GPU T4** (T4 x2 also works; one GPU is used), Internet **On**. **Check the Accelerator before you save.**
Paste as the only cell, then **Save Version > Save & Run All**. The log must start with the commit line of the latest push (see the message that gave you this cell).
Estimated GPU time: expected about 0.8 to 0.9 h, worst case about 1.7 h (fp16 not finite, fp32 retry), cap 4 h. Measured vs ASSUMED parts are listed in PROTOCOL.md amendment 1.
Downloads: SmolVLM2 weights (about 9 GB, Hugging Face), CLEVR valA/valB JSONs (about 49 MB) and about 750 MB of images (the same sampled files as D1) from dl.fbaipublicfiles.com. Nothing is committed.
Before any download the job checks that `num2words` and `torchvision` import; if one is missing it stops at once with their names.

```
%%bash
set -euo pipefail
nvidia-smi -L || { echo "STOP: no GPU. Set Accelerator to GPU T4 in the notebook settings."; exit 1; }
export CUDA_VISIBLE_DEVICES=0 HF_HOME=/kaggle/temp/hf
R=/kaggle/temp/fyp-pilot-shortcut
O=/kaggle/working/stage8c_results_2
mkdir -p $O
trap 'cd /kaggle/working && python -m zipfile -c stage8c_results_2.zip stage8c_results_2/' EXIT
[ -d $R ] || git clone -q https://github.com/akram-gazali/fyp-pilot-shortcut.git $R
cd $R
git fetch -q origin && git reset -q --hard origin/main && git log -1 --oneline
python scripts/install_pinned.py
pip -q install -e .
python colab/stage8c_checks.py smolvlm --out $O
```

Expected in the log: the commit line; `torch left at ...`; (no STOP about packages); the three `hash match with committed ... manifest: True` lines; the banner; `choice n/2486` lines (frozen evaluation);
`CLEVR sample: {...}` (executor_mismatch 0) and `images n/N`; `choice n/2325` (D3); then `step n loss ...` lines (LoRA, 100 steps), `choice n/2486` again, and the D2 summary.
A stage that fails is written into `smolvlm_fit.json` with its error and the job still finishes: that is a result, send it. A hash mismatch, a zip size different from the recorded 24,719,655,191 bytes, or an executor
disagreement above 0.5% stops the job: do not work around it, send the log.
Output tab: `stage8c_results_2.zip` (written even if a step fails). Send it; I report D2 and D3 (descriptive, no pass/fail beyond the rule in PROTOCOL.md; the Qwen D1 verdict stays final).
