"""Plan of the Stage 7 test study (CPU only; reads reports/stage6c, never a test file). Writes
reports/stage6c/test_study_plan.json and .md: paired MDD at k = 12, 16, 20 for several test sizes, seeds needed for an
8-point MDD, and GPU hours. Timings are measured on the Stage 6c runs; item counts and setup are ASSUMED (marked)."""
import json
from math import sqrt

from siftvqa import power
from siftvqa.config import ROOT
from siftvqa.followup import measured_timing, paired_mdd, run_hours

R = ROOT / "reports" / "stage6c"
BANNER = "DEV / PILOT ONLY - NOT RESULTS (planning numbers from the dev check)"
SCENES = (500, 1000, 1500, 2000)
KS = (12, 16, 20)
ITEMS_PER_SCENE = 5.676            # ASSUMED: 4 originals + ~1.676 held-out edit images per scene (Stage 6b dev: 2838 / 500 scenes)
SETUP_H, FROZEN_RUNS = 0.5, 1      # ASSUMED setup hours; frozen model evaluated once
STEPS = 100


def main():
    a = json.load(open(R / "analysis.json"))
    pp = a["primary_paired"]["sa_d030"]
    sd, ci, psi = pp["sd_paired_difference"], pp["sd_paired_ci95"], pp["psi_item_discordance"]
    rate = a["test_items_per_scene_used"]
    runs = [json.load(open(p)) for p in sorted(R.glob("run_*_seed*.json"))]
    timing = measured_timing(runs)
    za, zb = power._z(0.05, 0.8)
    out = {"BANNER": BANNER, "paired_sd_sa_d030": sd, "paired_sd_ci95": ci, "psi": psi, "test_conflict_items_per_scene": rate,
           "timing": {k: round(v, 4) for k, v in timing.items()}, "mdd": {}, "seed_noise_floor": {}, "k_for_mdd_8": {}, "gpu": {}}
    for lab, s in (("point", sd), ("upper95", ci[1])):
        out["seed_noise_floor"][lab] = {k: round((za + zb) * s / sqrt(k), 2) for k in KS}
        for sc in SCENES:
            n = round(sc * rate)
            out["mdd"][f"{lab}|{sc}"] = {"conflict_items": n, **{f"k={k}": paired_mdd(n, psi, s, k) for k in KS}}
            ks = [k for k in range(2, 400) if (paired_mdd(n, psi, s, k) or 99) <= 8]
            out["k_for_mdd_8"][f"{lab}|{sc}"] = ks[0] if ks else None
    for sc in SCENES:
        h = run_hours(timing, STEPS, round(sc * ITEMS_PER_SCENE))
        out["gpu"][str(sc)] = {"eval_items_per_run_ASSUMED": round(sc * ITEMS_PER_SCENE), "hours_per_run": round(h, 3),
                               **{f"k={k}_3arms": round(3 * k * h + FROZEN_RUNS * h + SETUP_H, 1) for k in KS},
                               **{f"k={k}_2arms": round(2 * k * h + FROZEN_RUNS * h + SETUP_H, 1) for k in KS}}
    (R / "test_study_plan.json").write_text(json.dumps(out, indent=1))
    L = [f"# Test study plan (primary: sa_d030 minus matched_random, held-out conflict accuracy on compare_cs)", "", f"**{BANNER}**", "",
         f"Paired sd of the primary on dev (5 seeds, 4 df): {sd} points, 95% interval {ci}; psi {psi}; test conflict items per scene {rate} (what-if rate on dev-scene compare_cs, ASSUMED to carry to test).", "",
         "## Paired MDD in points (80% power, alpha 0.05; None = unreachable)", "",
         "| paired sd | test scenes | conflict items | k=12 | k=16 | k=20 | seeds for MDD 8 |", "|---|---|---|---|---|---|---|"]
    for key, v in out["mdd"].items():
        lab, sc = key.split("|")
        L.append(f"| {lab} | {sc} | {v['conflict_items']} | {v['k=12']} | {v['k=16']} | {v['k=20']} | {out['k_for_mdd_8'][key]} |")
    L += ["", "Seed-noise floor (infinitely many test items), points: " + json.dumps(out["seed_noise_floor"]), "",
          "## GPU hours (timings measured on Stage 6c; eval item counts and 0.5 h setup ASSUMED)", "",
          "| test scenes | hours per run | k=12 3 arms | k=16 3 arms | k=20 3 arms | k=16 2 arms |", "|---|---|---|---|---|---|"]
    for sc, g in out["gpu"].items():
        L.append(f"| {sc} | {g['hours_per_run']} | {g['k=12_3arms']} | {g['k=16_3arms']} | {g['k=20_3arms']} | {g['k=16_2arms']} |")
    (R / "test_study_plan.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
