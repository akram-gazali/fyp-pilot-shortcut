"""TEST STUDY analysis on the CPU (PROTOCOL v4.1). Put frozen.json and all 32 run_<arm>_seed<k>.json files (NOT preds_*.json) from both
Kaggle sessions into reports/stage7/ and run:  python scripts/analyse_stage7.py   Refuses unless every arm x seed is present."""
import argparse
import importlib.util

from siftvqa.config import ROOT

_spec = importlib.util.spec_from_file_location("stage7", ROOT / "colab" / "stage7_test.py")
s7 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s7)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default=str(ROOT / "reports" / "stage7"))
    s7.run_analysis(ap.parse_args().runs)
