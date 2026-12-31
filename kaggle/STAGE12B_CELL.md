# Stage 12B Kaggle job (DEV / PILOT ONLY): pair-training pilot, SmolVLM2, one session
**NOT ACTIVE. Do not run.** The cell holds a placeholder until the owner approves Stage 12B in writing: `<ACTIVATION_COMMIT>` is filled at activation. Once filled, do not edit the hash.

Accelerator **GPU T4**, Internet **On**. The commit the cell names must be pushed to GitHub first. `stage12_test` is never built or read by this job.

`prepare` takes about 20 minutes of CPU before any GPU work. It prints progress every 25 evaluation scenes, and **one pause of about 11 minutes between `compare_cs` 175 and 200 is normal** (one scene whose paired edit is slow to find).

Estimated GPU time: about 3.3 to 4 h, one session (13 runs; details and assumptions in `docs/decision_log.md`). The job is resumable: rerun the cell with the output folder kept and finished runs are skipped.

```
%%bash
set -euo pipefail
nvidia-smi -L || { echo "STOP: no GPU. Set Accelerator to GPU T4 in the notebook settings."; exit 1; }
export CUDA_VISIBLE_DEVICES=0 HF_HOME=/kaggle/temp/hf
C=<ACTIVATION_COMMIT>
R=/kaggle/temp/fyp-pilot-shortcut
O=/kaggle/working/stage12b_results
mkdir -p $O
trap 'cd /kaggle/working && python -m zipfile -c stage12b_results.zip stage12b_results/' EXIT
[ -d $R ] || git clone -q https://github.com/akram-gazali/fyp-pilot-shortcut.git $R
cd $R
git fetch -q origin && git checkout -q -f $C
echo "commit $(git rev-parse HEAD)"; git log -1 --oneline
python scripts/install_pinned.py
pip -q install -e .
python colab/stage12b_pairs.py prepare
python colab/stage12b_pairs.py run --out $O
python colab/stage12b_pairs.py analyse --out $O
```
Expected: `hash match with committed Stage 12B manifest: True`, `stage12_test was not built`, the banner `DEV / PILOT ONLY - NOT RESULTS`, then one line per run. Send back `stage12b_results.zip`. A stop message ends the job: do not work around it, send the log.
