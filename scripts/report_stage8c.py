"""Stage 8c report (DEV / PILOT ONLY): python scripts/report_stage8c.py -> reports/stage8c/REPORT.md, from the committed result files only."""
import json
from pathlib import Path

from siftvqa.config import ROOT

BANNER = "DEV / PILOT ONLY - NOT RESULTS (Stage 8c feasibility checks)"


def session2(d):
    f = json.loads((d / "smolvlm_fit.json").read_text())
    h = json.loads((d / "smolvlm_clevr_headroom.json").read_text())
    x = json.loads((d / "smolvlm_cx_shares.json").read_text())["models"]
    meta = json.loads((d / "run_meta_session2.json").read_text())
    st = f["stages"]
    fz, tr = st["frozen_eval"], st["lora_train_and_eval"]
    at = tr["after_training"]
    nonfinite = fz["nonfinite_batches"] + at["nonfinite_batches"] + st["load_frozen"]["nonfinite_batches_probe_fp16"]
    ct = fz["trained_conflict_by_template"]
    L = ["## D2: SmolVLM2 fit check (second session): it fits", "",
         f"Run on commit `{meta['git']['commit'][:7]}`, `{f['model_id']}` revision `{f['revision']}`, {f['resolution']} px. All stages ran. This says the model runs on a T4 with this adapter; it is not an accuracy criterion.", "",
         "| measure | value |", "|---|---|",
         f"| dtype; non-finite batches | {st['load_frozen']['describe']['dtype']}; {nonfinite} |",
         f"| LoRA training | {tr['train_steps']} steps, {tr['seconds_per_step']} s per step, {tr['lora']['n_trainable_params']} trainable parameters, losses finite: {tr['losses_finite']} |",
         f"| loss, first 10 steps -> last 10 | {tr['loss_first10']} -> {tr['loss_last10']} |",
         f"| peak GPU memory | {tr['peak_gpu_gb']} GB |",
         f"| seconds per eval item (frozen; trained) | {fz['sec_per_eval_item']}; {at['sec_per_eval_item']} |", "",
         "### Accuracy, frozen and after the single 100-step run", "",
         "**The after-training column is a fit check only:** one arm (sift_d030), one seed, no baseline arm, so the gain says nothing about SIFT or about any selector.", "",
         "| metric (%) | frozen | after 100 steps (fit check only) |", "|---|---|---|",
         f"| trained-template conflict accuracy (count_cs + exists_cs) | {fz['trained_conflict_all_pct']} | {at['trained_conflict_all_pct']} |",
         f"| count_cs conflict | {ct['count_cs']} | {at['trained_conflict_by_template']['count_cs']} |",
         f"| exists_cs conflict | {ct['exists_cs']} | {at['trained_conflict_by_template']['exists_cs']} |",
         f"| seen-template plain accuracy | {fz['seen_plain_pct']} | {at['seen_plain_pct']} |",
         f"| compare_cx plain accuracy | {fz['heldout_plain_pct']} | {at['heldout_plain_pct']} |", "",
         "### compare_cx: the 99% conflict accuracy reflects a \"no\" bias", ""]
    fx, tx = x["frozen"], x["trained"]
    L += ["| compare_cx (986 items) | frozen | after 100 steps |", "|---|---|---|",
          f"| conflict accuracy % ({fx['n_conflict']} items, intended answers: {fx['conflict_intended_answers']['no']} \"no\", {fx['conflict_intended_answers']['yes']} \"yes\") | {fx['conflict_pct']} | {tx['conflict_pct']} |",
          f"| non-conflict accuracy, intended \"yes\" % ({fx['non_conflict_yes']['n']} items) | {fx['non_conflict_yes']['pct']} | {tx['non_conflict_yes']['pct']} |",
          f"| non-conflict accuracy, intended \"no\" % ({fx['non_conflict_no']['n']} items) | {fx['non_conflict_no']['pct']} | {tx['non_conflict_no']['pct']} |",
          f"| share of \"no\" answers, all items % (intended \"no\": {round(100 - fx['intended_yes_share_pct'], 2)}) | {fx['pred_share_all_pct']['no']} | {tx['pred_share_all_pct']['no']} |",
          f"| share of \"yes\" answers, all items % (intended \"yes\": {fx['intended_yes_share_pct']}) | {fx['pred_share_all_pct']['yes']} | {tx['pred_share_all_pct']['yes']} |", "",
          f"Every conflict item's intended answer is \"no\". The frozen model answers \"no\" on {fx['pred_share_all_pct']['no']}% of items and gets only {fx['non_conflict_yes']['pct']}% of the non-conflict \"yes\" items right, "
          f"so **the {fx['conflict_pct']}% is what a bias toward \"no\" would give and is not evidence that the model resolves these conflicts.** After training the bias is smaller ({tx['non_conflict_yes']['pct']}% on non-conflict \"yes\") but still there. "
          "Computed from the saved predictions (hashes in `smolvlm_cx_shares.json`; the recomputed conflict accuracies equal the job's).", "",
          "## D3: SmolVLM2 frozen headroom on the same CLEVR sample", "",
          f"Rule unchanged: valB conflict accuracy <= {h['rule']['max_conflict_pct']}% and >= {h['rule']['min_conflict_items']} conflict items. **No family qualifies.**", "",
          "| valB family | items | conflict items | conflict acc % | floor met | qualifies |", "|---|---|---|---|---|---|"]
    rows = [r for r in h["families"] if r["split"] == "valB"]
    for r in rows:
        L.append(f"| {r['family']} | {r['n_items']} | {r['n_conflict']} | {r['conflict_pct']} | {r['n_conflict'] >= h['rule']['min_conflict_items']} | {r['qualifies']} |")
    floor = min((r for r in rows if r["n_conflict"] >= h["rule"]["min_conflict_items"]), key=lambda r: r["conflict_pct"])
    low = min(rows, key=lambda r: r["conflict_pct"])
    L += ["", f"Lowest family that meets the floor: `{floor['family']}` at {floor['conflict_pct']}%. Lowest of all: `{low['family']}` at {low['conflict_pct']}%, which has only {low['n_conflict']} conflict items and is also above {h['rule']['max_conflict_pct']}%.", "",
          "## Conclusion on CLEVR", "",
          "**CLEVR CoGenT is closed as a SIFT testbed for both models (Qwen2.5-VL-3B at 224 px and SmolVLM2-2.2B at 384 px) under the pre-set rule**, with these six families. No family is added or redefined. "
          "D3 does not change the Qwen D1 verdict.", ""]
    return L


def build(d):
    c = json.loads((d / "clevr_headroom.json").read_text())
    s = json.loads((d / "smolvlm_fit_session1.json").read_text())
    m = json.loads((d / "clevr_manifest.json").read_text())
    meta = json.loads((d / "run_meta_session1.json").read_text())
    rows = [r for r in c["families"] if r["split"] == "valB"]
    ref = [r for r in c["families"] if r["split"] == "valA"]
    nq = sum(v["family_questions"] for v in c["sampling"].values())
    mism = sum(v["executor_mismatch"] for v in c["sampling"].values())
    lo, hi = min(r["conflict_pct"] for r in rows), max(r["conflict_pct"] for r in rows)
    any_q = any(r.get("qualifies") for r in rows)
    L = ["# Stage 8c report: CLEVR CoGenT headroom (D1, D3) and SmolVLM2 fit (D2)", "", f"**{BANNER}**", "",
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
          "## D2, first session: failed at load (setup, not the model)", ""]
    for name, st in s["stages"].items():
        L.append(f"- `{name}`: {'ok' if st['ok'] else 'FAILED'} after {st['seconds']} s" + ("" if st["ok"] else f"; `{st['error']}`"))
    L += ["", "The processor needs the `num2words` package, which was not installed. It failed before any weight download. Fixed by pinning `num2words==0.5.14` and an import preflight (PROTOCOL Stage 8c amendment 1).", ""]
    L += session2(d)
    return "\n".join(L)


if __name__ == "__main__":
    d = ROOT / "reports" / "stage8c"
    (d / "REPORT.md").write_text(build(d))
    print((d / "REPORT.md").read_text())
