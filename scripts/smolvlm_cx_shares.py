"""Stage 8c (DEV / PILOT ONLY): SmolVLM2 answer shares and accuracy by intended answer on dev compare_cx, from the saved (uncommitted)
prediction files and the item truths of the committed Stage 8 evaluation set. No model is run.
  python scripts/smolvlm_cx_shares.py <dir with smolvlm_{frozen,trained}_preds.json>  -> reports/stage8c/smolvlm_cx_shares.json
The result is only written if the recomputed conflict accuracy equals the one the GPU job reported."""
import importlib.util
import json
import sys
from pathlib import Path

from siftvqa.config import ROOT, sha256_file
from siftvqa.vlm_eval import held_out_conflict_report

OUT = ROOT / "reports" / "stage8c" / "smolvlm_cx_shares.json"


def shares(rows, preds):
    """rows: dicts with qid, answer, what_if_d. Share of each predicted answer, and accuracy by (conflict, intended answer)."""
    def share(rs):
        return {a: round(100 * sum(preds.get(r["qid"]) == a for r in rs) / len(rs), 2) for a in ("yes", "no")} if rs else None
    conflict = [r for r in rows if r["what_if_d"]]
    other = [r for r in rows if not r["what_if_d"]]
    rep = held_out_conflict_report([{**r, "what_if_d_per_shortcut": r.get("what_if_d_per_shortcut", {})} for r in rows], preds)
    return {"n": len(rows), "n_conflict": len(conflict), "conflict_intended_answers": rep["conflict_intended_answers"],
            "conflict_pct": rep["conflict_pct"], "non_conflict_yes": rep["non_conflict_yes"], "non_conflict_no": rep["non_conflict_no"],
            "pred_share_all_pct": share(rows), "pred_share_conflict_pct": share(conflict), "pred_share_non_conflict_pct": share(other),
            "intended_yes_share_pct": round(100 * sum(r["answer"] == "yes" for r in rows) / len(rows), 2)}


def main():
    spec = importlib.util.spec_from_file_location("s8", ROOT / "colab" / "stage8_selectors.py")
    s8 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s8)
    cfg, _ = s8.configs()
    path = s8.S8 / "eval_candidates.jsonl"
    want = json.loads((ROOT / "data" / "manifests" / "stage8a_manifest.json").read_text())["files_sha256"]["eval_candidates"]
    assert sha256_file(path) == want, "local evaluation set differs from the committed manifest; run scripts/build_stage8a.py --check"
    _rows, held, _items = s8.load_eval(cfg)
    rows = held[cfg["held_out_templates"][0]]
    fit = json.loads((ROOT / "reports" / "stage8c" / "smolvlm_fit.json").read_text())["stages"]
    reported = {"frozen": fit["frozen_eval"]["heldout_conflict_pct"], "trained": fit["lora_train_and_eval"]["after_training"]["heldout_conflict_pct"]}
    out = {"BANNER": "DEV / PILOT ONLY - NOT RESULTS (Stage 8c SmolVLM2 fit check; dev compare_cx)", "eval_candidates_sha256": want, "models": {}}
    for name in ("frozen", "trained"):
        p = Path(sys.argv[1]) / f"smolvlm_{name}_preds.json"
        rec = shares(rows, json.loads(p.read_text())["answers"])
        assert rec["conflict_pct"] == reported[name], (name, rec["conflict_pct"], reported[name])
        out["models"][name] = {**rec, "preds_sha256": sha256_file(p)}
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
