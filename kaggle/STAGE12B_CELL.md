# Stage 12B Kaggle job (DEV / PILOT ONLY): pair-training pilot, SmolVLM2, one session
**NOT ACTIVE. Do not run.** The cell holds a placeholder until the owner approves Stage 12B in writing: `<ACTIVATION_COMMIT>` is filled at activation. Once filled, do not edit the hash.

Accelerator **GPU T4**, Internet **On**. The commit the cell names must be pushed to GitHub first. `stage12_test` is never built or read by this job.

`prepare` takes about 20 minutes of CPU before any GPU work. It prints progress every 25 evaluation scenes, and **one pause of about 11 minutes between `compare_cs` 175 and 200 is normal** (one scene whose paired edit is slow to find).

Estimated GPU time: about 3.3 to 4 h, one session (13 runs; details and assumptions in `docs/decision_log.md`). 
**How to run it.** Put this cell alone in a new notebook, then **Save Version > Save & Run All (Commit)**, with **GPU T4** set under the version's Advanced settings and Internet **On**. Kaggle runs it in its own session, so the browser can be closed (12-hour limit per run). This cell has no prompts; it has not yet been run on Kaggle.

**Continuing after a stop.** Finished runs are kept. Rerunning the cell in the same live session skips them. In a new session, first attach the earlier version's output (**Add Input > Your Work** > that notebook), or upload its `stage12b_results.zip` as a dataset and attach that, then run the same cell. A run is reused only if its data, configuration, commit and items all match; otherwise the job stops. If the job fails during `run`, the cell prints `RUN INCOMPLETE` and still ends normally, so that the version keeps its output: **a successful version is not proof of a finished job; check that `analysis.json` is there.** If Kaggle itself kills the session (time or quota limit), the output may be lost.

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
python colab/stage12b_pairs.py run --out $O --resume-from /kaggle/input || { echo "RUN INCOMPLETE: see the message above. Finished runs are in the output."; exit 0; }
python colab/stage12b_pairs.py analyse --out $O
```
Expected: `hash match with committed Stage 12B manifest: True`, `stage12_test was not built`, the banner `DEV / PILOT ONLY - NOT RESULTS`, then one line per run. Send back `stage12b_results.zip`. A stop message ends the job: do not work around it, send the log.
