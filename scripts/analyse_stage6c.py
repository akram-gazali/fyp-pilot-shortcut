"""Stage 6c analysis on the CPU (DEV / PILOT ONLY). Copy the Kaggle per-run JSON files (frozen.json, run_<arm>_seed<k>.json,
run_meta.json; NOT preds_*.json) into reports/stage6c/ and run:  python scripts/analyse_stage6c.py
Writes reports/stage6c/analysis.json and summary.md."""
import argparse
import importlib.util

from siftvqa.config import ROOT

_spec = importlib.util.spec_from_file_location("stage6c", ROOT / "colab" / "stage6c_heldout.py")
s6c = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s6c)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default=str(ROOT / "reports" / "stage6c"))
    s6c.run_analysis(ap.parse_args().runs)
