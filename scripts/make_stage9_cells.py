"""Write kaggle/STAGE9_CELL.md from configs/stage9.yaml, with every session pinned to ONE commit (PROTOCOL version 6.2).
  python scripts/make_stage9_cells.py <commit hash>"""
import json
import sys

from siftvqa.config import ROOT, load_config

CELL = """```
%%bash
set -euo pipefail
nvidia-smi -L || {{ echo "STOP: no GPU. Set Accelerator to GPU T4 in the notebook settings."; exit 1; }}
export CUDA_VISIBLE_DEVICES=0 HF_HOME=/kaggle/temp/hf
C={commit}
R=/kaggle/temp/fyp-pilot-shortcut
O=/kaggle/working/stage9_results_s{i}
mkdir -p $O
trap 'cd /kaggle/working && python -m zipfile -c stage9_results_s{i}.zip stage9_results_s{i}/' EXIT
[ -d $R ] || git clone -q https://github.com/akram-gazali/fyp-pilot-shortcut.git $R
cd $R
git fetch -q origin && git checkout -q -f $C && git log -1 --oneline
python scripts/install_pinned.py
pip -q install -e .
python colab/stage9_test.py all --seeds {seeds} --out $O
```"""


def build(commit, cfg, gpu):
    L = ["# Stage 9 Kaggle job (TEST STUDY, PROTOCOL.md versions 6, 6.1, 6.2): four sessions", "",
         f"24 seeds (21-44) x 3 arms = 72 training runs, plus one frozen run in session 1; 9,936 evaluation items per run. **Every cell is pinned to commit `{commit[:7]}`**: "
         "do not edit the hash, even if the repository has moved on.",
         "Each session: a separate notebook, Accelerator **GPU T4** (T4 x2 also works; one GPU is used), Internet **On**. Paste as the only cell, then **Save Version > Save & Run All**.",
         f"Estimated GPU time, {gpu['total_hours']} h in all (training and scoring times measured in Stage 7; 0.25 h setup per session ASSUMED). **Check the remaining weekly quota before each session.**", ""]
    for s in gpu["sessions"]:
        i = s["session"]
        L += [f"## Session {i}: seeds {s['seeds']}{' plus the frozen model' if s['frozen'] else ''} ({s['training_runs']} training runs; about {s['hours']} h = "
              f"{s['measured_hours']} h measured basis + {s['assumed_setup_hours']} h assumed)", CELL.format(commit=commit, i=i, seeds=s["seeds"]), ""]
    L += [f"Expected in each log: `{commit[:7]} ...` as the commit line; `torch left at ...`; `hash match with committed dev manifest: True`, `... Stage 9 manifest: True`, "
          f"`... test_ext2 manifest: True`; `commit {commit} (dirty: False); fingerprint ...` (**the fingerprint must be the same in all four logs**); the banner; "
          "`eval items per run: 9936 (trained-template conflict items 1703, compare_cx conflict items 982)`; one line per finished run, about 17 minutes each.",
          "A hash mismatch, a modified tree, a missing image or a training set with the held-out combination stops the job: do not work around it, send the log. "
          "A session that fails or times out is run again with the same cell (a new notebook repeats its runs; nothing is dropped or re-seeded).",
          "Output tab: the zip of that session (written even if a step fails). Send all four; nothing is merged or analysed until all 72 runs and the frozen run are present.", ""]
    return "\n".join(L)


def main():
    commit = sys.argv[1]
    assert len(commit) == 40 and int(commit, 16) >= 0, "give the full 40-character commit hash"
    cfg = load_config(ROOT / "configs" / "stage9.yaml")
    gpu = json.loads((ROOT / "reports" / "v6_plan" / "plan.json").read_text())["gpu"]
    assert [s["seeds"] for s in gpu["sessions"]] == [f"{a}-{b}" for a, b in cfg["sessions"]], "rerun scripts/plan_v6.py"
    (ROOT / "kaggle" / "STAGE9_CELL.md").write_text(build(commit, cfg, gpu))


if __name__ == "__main__":
    main()
