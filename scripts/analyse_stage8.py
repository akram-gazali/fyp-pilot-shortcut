"""Stage 8b analysis (DEV / PILOT ONLY): python scripts/analyse_stage8.py <dir with frozen.json and all run_*_seed*.json> [dest]"""
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("stage8_selectors", ROOT / "colab" / "stage8_selectors.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

if __name__ == "__main__":
    m.run_analysis(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
