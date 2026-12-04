"""Stage 6 analysis on the CPU. Copy the Kaggle per-run JSON files (frozen.json, run_<arm>_seed<k>.json,
run_meta.json; NOT preds_*.json) into reports/stage6/ and run:  python scripts/analyse_stage6.py
Writes reports/stage6/analysis.json and summary.md (variance, difference, MDD, test-size recommendation)."""
import argparse
import importlib.util

from siftvqa.config import ROOT, load_config

_spec = importlib.util.spec_from_file_location("stage6", ROOT / "colab" / "stage6_variance.py")
s6 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s6)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default=str(ROOT / "reports" / "stage6"))
    a = ap.parse_args()
    s6.run_analysis(a.runs, load_config(ROOT / "configs" / "dev.yaml"))
