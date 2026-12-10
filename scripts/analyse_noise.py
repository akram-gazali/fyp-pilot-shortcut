"""Noise diagnostic (DEV / PILOT ONLY): python scripts/analyse_noise.py -> reports/noise/{noise.json,noise.md}
Reads only committed run files of Stages 6b, 6c, 7 and the Stage 8 analysis. Descriptive; adopts nothing."""
import json
from pathlib import Path

from siftvqa.config import ROOT
from siftvqa.noise import BANNER, add_mdd16, paired_row, proxy_metrics

R = ROOT / "reports"
NAMES = {"sa_d030": "sift_d030", "shortcut_aware": "sift_d100", "sa_d050": "sift_d050"}


def load_stage(d, seeds, arms):
    out = {}
    for a in arms:
        out[a] = [json.loads((R / d / f"run_{a}_seed{s}.json").read_text()) for s in seeds]
    return out


def stage_metrics(d, runs, held_key):
    """Per arm, per metric, the list over seeds."""
    res = {}
    for arm, rs in runs.items():
        m = {"raw_trained_conflict": [r["conflict"]["all_with_a_shortcut"]["conflict_pct"] for r in rs]}
        if held_key:
            m["raw_heldout_conflict"] = [r["held_out_conflict"]["conflict_pct"] for r in rs]
        px = [proxy_metrics(r["diagnostics"]["relevant_edit"]["margins"], set(r.get("held_out_conflict_items") or {})) for r in rs]
        m["proxy_edit_auc"] = [p["auc"] for p in px]
        if held_key:
            m["proxy_edit_calibrated_acc_on_conflict_linked"] = [p["calibrated_acc"] for p in px]
            m["proxy_edit_raw_acc_on_conflict_linked"] = [p["raw_acc"] for p in px]
        res[arm] = m
    return res


def table(metrics, base="matched_random"):
    rows = []
    for arm, m in metrics.items():
        if arm == base:
            continue
        for k, v in m.items():
            rows.append({"arm": NAMES.get(arm, arm), "metric": k, **add_mdd16(paired_row(metrics[base][k], v))})
    return rows


def main():
    out = {"BANNER": BANNER, "stages": {}}
    spec = {"6b": ("stage6b", range(5), ["matched_random", "sa_d030", "shortcut_aware"], False),
            "6c": ("stage6c", range(5), ["matched_random", "sa_d030", "shortcut_aware"], True),
            "7": ("stage7", range(5, 21), ["matched_random", "sa_d030"], True)}
    for st, (d, seeds, arms, held) in spec.items():
        mets = stage_metrics(d, load_stage(d, seeds, arms), held)
        out["stages"][st] = {"k": len(list(seeds)), "baseline_seed_sd": {k: round(__import__("statistics").stdev(v), 3) for k, v in mets["matched_random"].items()},
                             "rows": table(mets)}
    a = json.loads((R / "stage8" / "analysis.json").read_text())
    m8 = {arm: {"raw_heldout_conflict": a["per_arm"]["heldout_conflict[compare_cx]"][arm]["per_seed"],
                "raw_trained_conflict": a["per_arm"]["trained_conflict_all"][arm]["per_seed"]} for arm in a["arms"]}
    out["stages"]["8"] = {"k": 5, "baseline_seed_sd": {k: round(__import__("statistics").stdev(v), 3) for k, v in m8["matched_random"].items()},
                          "rows": table(m8), "note": "Stage 8 saved no margins: raw accuracy only."}
    d = ROOT / "reports" / "noise"
    d.mkdir(exist_ok=True)
    (d / "noise.json").write_text(json.dumps(out, indent=1) + "\n")
    L = [f"# Noise diagnostic", "", f"**{BANNER}**", "",
         "Per stage: seed sd of matched_random, then each arm minus matched_random paired by seed. dz = mean difference / paired sd "
         "(scale-free: the larger |dz|, the easier to detect). MDD16 = seed-noise-only minimum detectable paired difference at 16 seeds, "
         "80% power, two-sided 5%, using that comparison's own paired sd (point and upper-95 bound); item sampling noise is not added. "
         "`proxy_*` metrics use held-out relevant-edit IMAGES, not the original conflict items (margins were never saved for those); "
         "calibrated = threshold fitted on non-conflict-linked edit items (balanced error), scored on edits of conflict items.", ""]
    for st, s in out["stages"].items():
        L += [f"## Stage {st} (k={s['k']})", "", f"matched_random seed sd: {s['baseline_seed_sd']}", ""]
        if "note" in s:
            L += [s["note"], ""]
        L += ["| arm | metric | mean diff | paired sd | dz | paired sd / matched sd | MDD16 point | MDD16 upper95 |", "|---|---|---|---|---|---|---|---|"]
        for r in s["rows"]:
            L.append(f"| {r['arm']} | {r['metric']} | {r['mean_diff']} | {r['paired_sd']} | {r['dz']} | {r['paired_over_matched_sd']} | "
                     f"{r['mdd_k16_seed_noise']['point']} | {r['mdd_k16_seed_noise']['upper95']} |")
        L.append("")
    (d / "noise.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
