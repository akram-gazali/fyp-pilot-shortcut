"""Stage 6b analysis on the CPU (DEV / PILOT ONLY). Copy the Kaggle per-run JSON files (run_<arm>_seed<k>.json and
run_meta.json; NOT preds_*.json) into reports/stage6b/ and run:  python scripts/analyse_stage6b.py
Writes reports/stage6b/analysis.json and summary.md."""
import argparse
import importlib.util

from siftvqa.config import ROOT

_spec = importlib.util.spec_from_file_location("stage6b", ROOT / "colab" / "stage6b_dose.py")
s6b = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s6b)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default=str(ROOT / "reports" / "stage6b"))
    s6b.run_analysis(ap.parse_args().runs)
