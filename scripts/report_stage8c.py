"""Stage 8c report (DEV / PILOT ONLY): python scripts/report_stage8c.py -> reports/stage8c/REPORT.md, from the committed result files only."""
import json
from pathlib import Path

from siftvqa.config import ROOT

BANNER = "DEV / PILOT ONLY - NOT RESULTS (Stage 8c feasibility checks)"


def build(d):
    c = json.loads((d / "clevr_headroom.json").read_text())
    s = json.loads((d / "smolvlm_fit.json").read_text())
    m = json.loads((d / "clevr_manifest.json").read_text())
    meta = json.loads((d / "run_meta_session1.json").read_text())
    rows = [r for r in c["families"] if r["split"] == "valB"]
    ref = [r for r in c["families"] if r["split"] == "valA"]
    nq = sum(v["family_questions"] for v in c["sampling"].values())
    mism = sum(v["executor_mismatch"] for v in c["sampling"].values())
    lo, hi = min(r["conflict_pct"] for r in rows), max(r["conflict_pct"] for r in rows)
    any_q = any(r.get("qualifies") for r in rows)
    L = ["# Stage 8c report: CLEVR CoGenT headroom (D1) and SmolVLM2 fit (D2)", "", f"**{BANNER}**", "",
         f"Run on commit `{meta['git']['commit'][:7]}` (Kaggle T4). Protocol: `PROTOCOL.md` Stage 8c, fixed before the run. Descriptive; nothing here is a result about SIFT.", "",
         "## D1: verdict by the pre-set rule", "",
         f"**{'A family qualifies.' if any_q else 'No CLEVR CoGenT family qualifies for the frozen Qwen2.5-VL-3B-Instruct.'}** Rule (fixed beforehand): valB frozen conflict accuracy <= {c['rule']['max_conflict_pct']}% "
         f"and >= {c['rule']['min_conflict_items']} conflict items in the valB sample. valB conflict accuracy ranges from {lo}% to {hi}% over the six families. "
         "This is a **negative feasibility result**: CLEVR CoGenT, with these question families, leaves the frozen model no headroom. "
         "The six families were fixed before the run and are not changed or extended after seeing it.", "",
         "| valB family | items | conflict items | conflict acc % | plain % | floor of 100 conflict items met | qualifies |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['family']} | {r['n_items']} | {r['n_conflict']} | {r['conflict_pct']} | {r['plain_pct']} | {r['n_conflict'] >= c['rule']['min_conflict_items']} | {r['qualifies']} |")
    L += ["", "valA (in-distribution reference), conflict accuracy %: " + ", ".join(f"{r['family']} {r['conflict_pct']}" for r in ref) + ".", "",
          f"- Exact provider: the executor disagreed with the dataset answer on **{mism} of {nq}** family questions (valA and valB).",
          f"- `cmp_L1_R1` has only {rows[1]['n_conflict']} conflict items in all of valB, so it could not meet the floor whatever its accuracy.",
          "- Plain accuracy is on a per-family stratified sample, not representative; the rule uses conflict accuracy only.",
          f"- Measured: {c['n_items']} items scored at {c['sec_per_eval_item']} s per item; D1 wall time {c['wall_seconds']} s; downloaded {c['json_bytes_downloaded'] / 1e6:.1f} MB of JSON and "
          f"{c['image_bytes'] / 1e6:.1f} MB of images ({len(m['files'])} files, URL, size and SHA-256 of each in `clevr_manifest.json`; the protocol estimate for images was about 440 MB). No CLEVR data is committed; "
          "CLEVR is CC BY 4.0 (see README).", "",
          "## D2: SmolVLM2 fit check: failed at load (setup, not the model)", ""]
    for name, st in s["stages"].items():
        L.append(f"- `{name}`: {'ok' if st['ok'] else 'FAILED'} after {st['seconds']} s" + ("" if st["ok"] else f"; `{st['error']}`"))
    L += ["", "The processor needs the `num2words` package, which was not installed. It failed in the first second, before any weight download, so nothing was learned about whether the model "
          "fits a T4: **D2 is not answered yet.** Fix: `num2words==0.5.14` pinned in `requirements-gpu.txt`, an import preflight in the job, and a rerun (PROTOCOL Stage 8c amendment 1). "
          "D3 (the frozen SmolVLM2 on the same CLEVR sample) was added there; it cannot change the D1 verdict above.", ""]
    return "\n".join(L)


if __name__ == "__main__":
    d = ROOT / "reports" / "stage8c"
    (d / "REPORT.md").write_text(build(d))
    print((d / "REPORT.md").read_text())
