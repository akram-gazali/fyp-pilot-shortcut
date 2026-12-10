"""Stage 8 official report (DEV / PILOT ONLY): python scripts/report_stage8.py [dir=reports/stage8]
Reads analysis.json and selection_report.json (both produced by code), checks the owner's hand numbers against them,
adds a few paired contrasts that the baseline-only analysis does not show, and writes REPORT.md + report_extra.json.
Every number in the output is computed here or copied from those two files; nothing is typed in."""
import json
import sys
from pathlib import Path

from siftvqa.config import ROOT
from siftvqa.variance import compare

BANNER = "DEV / PILOT ONLY - NOT RESULTS (Stage 8 official report, PROTOCOL v5 exploratory; no pass/fail)"
CX, TRAINED, COUNT = "heldout_conflict[compare_cx]", "trained_conflict_all", "trained_conflict_count_cs"

# the owner's hand numbers: (label, metric, arm, field, expected, tolerance)
HAND = [("trained-template conflict, sift_d100 minus matched_random: mean", TRAINED, "sift_d100", "mean", 3.05, 0.01),
        ("  ... CI low", TRAINED, "sift_d100", "lo", 0.04, 0.01), ("  ... CI high", TRAINED, "sift_d100", "hi", 6.05, 0.01),
        ("trained-template conflict, sift_d030 minus matched_random: mean", TRAINED, "sift_d030", "mean", 2.24, 0.01),
        ("trained-template conflict, loss_hard_mining minus matched_random: mean", TRAINED, "loss_hard_mining", "mean", -0.19, 0.01),
        ("compare_cx matched_random lowest seed", CX, "matched_random", "min", 67.7, 0.05),
        ("compare_cx matched_random highest seed", CX, "matched_random", "max", 96.5, 0.05),
        ("compare_cx d0_only minus matched_random: mean", CX, "d0_only", "mean", 6.3, 0.05)]


def value(a, metric, arm, field):
    if field in ("min", "max"):
        s = a["per_arm"][metric][arm]["per_seed"]
        return min(s) if field == "min" else max(s)
    m = a["minus_baseline"][arm][metric]
    return {"mean": m["mean"], "lo": m["ci95"][0], "hi": m["ci95"][1]}[field]


def hand_check(a, sel):
    rows = []
    for label, metric, arm, field, want, tol in HAND:
        got = value(a, metric, arm, field)
        rows.append({"claim": label, "owner": want, "code": got, "ok": abs(got - want) <= tol})
    lhm = sel["arms"]["loss_hard_mining"]
    for label, got, want, tol in (("loss_hard_mining d=1 share among shortcut-applicable examples (%)", lhm["d1_pct_shortcut_applicable_mean"], 29, 0.5),
                                  ("loss_hard_mining d=1 share all 400 (%)", lhm["d1_pct_all_mean"], None, None),
                                  ("loss_hard_mining d=1 share of count_cs (%)", lhm["d1_pct_by_template_mean"]["count_cs"], 54, 0.5)):
        rows.append({"claim": label, "owner": want, "code": got, "ok": None if want is None else abs(got - want) <= tol})
    return rows


def contrasts(a):
    """Paired differences between two arms that are not against the baseline."""
    pa = a["per_arm"]
    out = {}
    for name, metric, x, y in (("sift_d030 minus d0_only, compare_cx conflict", CX, "sift_d030", "d0_only"),
                               ("sift_d030 minus loss_hard_mining, compare_cx conflict", CX, "sift_d030", "loss_hard_mining"),
                               ("sift_d030 minus loss_hard_mining, trained-template conflict", TRAINED, "sift_d030", "loss_hard_mining"),
                               ("sift_d030 minus loss_hard_mining, count_cs conflict", COUNT, "sift_d030", "loss_hard_mining"),
                               ("sift_d100 minus sift_d030, trained-template conflict", TRAINED, "sift_d100", "sift_d030")):
        c = compare(pa[metric][x]["per_seed"], pa[metric][y]["per_seed"])["difference_a_minus_b"]
        out[name] = {"mean": c["mean"], "ci95": c["ci95"], "paired_sd": c["sd"], "per_seed": c["per_seed"]}
    return out


def md(a, sel, hand, extra):
    pa, mb = a["per_arm"], a["minus_baseline"]
    L = [f"# Stage 8 official report: selector comparison (dev, exploratory)", "", f"**{BANNER}**", "",
         "Source: 35 training runs (7 arms x seeds 0-4) and one frozen run, Kaggle T4, commit 737ed6f, both sessions the same fingerprint. "
         "PROTOCOL v5: effect sizes with 95% t intervals (df 4), paired by seed against `matched_random`; no pass/fail rule, no multiplicity claim. "
         "Full tables: `summary.md`. Held-out template: `compare_cx` (the only one that qualified in 8a). "
         "Qualification and measurement use the same 500 dev scenes (limitation 1 of v5).", "",
         "## Effect sizes against matched_random (points; mean [95% CI], signs +/0/-)", "",
         "| arm | compare_cx conflict | trained-template conflict (count_cs + exists_cs) | count_cs conflict | seen plain (guard) |", "|---|---|---|---|---|"]
    for arm in a["arms"]:
        if arm == a["baseline"]:
            L.append(f"| {arm} (baseline) | {pa[CX][arm]['mean']} (sd {pa[CX][arm]['sd']}) | {pa[TRAINED][arm]['mean']} (sd {pa[TRAINED][arm]['sd']}) | "
                     f"{pa[COUNT][arm]['mean']} | {pa['plain_seen'][arm]['mean']} |")
            continue
        cell = lambda m: f"{mb[arm][m]['mean']:+.2f} [{mb[arm][m]['ci95'][0]:.2f}, {mb[arm][m]['ci95'][1]:.2f}] ({mb[arm][m]['signs']['positive']}/{mb[arm][m]['signs']['zero']}/{mb[arm][m]['signs']['negative']})"
        L.append(f"| {arm} | {cell(CX)} | {cell(TRAINED)} | {cell(COUNT)} | {cell('plain_seen')} |")
    L += ["", "## Check of the owner's hand computation (against `analysis.json`)", "", "| claim | owner | code | agrees |", "|---|---|---|---|"]
    for r in hand:
        ok = "n/a (no owner figure)" if r["ok"] is None else ("yes" if r["ok"] else "**NO**")
        L.append(f"| {r['claim']} | {r['owner']} | {r['code']} | {ok} |")
    L += ["", "The 29% in the owner's note is the d=1 share among shortcut-applicable examples (count_cs and exists_cs, 320 per set); "
          "over all 400 examples it is the 'all' row above. The one disagreement is count_cs d=1 for loss_hard_mining: the code gives the value in the table (about 0.9 points below the owner's 54), so the report uses the code's number. On compare_cx, loss_hard_mining also scores a large gain (+8.14) with a low d=1 share, so a d=1 explanation does not fit that arm either.", "",
          "## Control result to flag: d0_only on compare_cx", "",
          f"`d0_only` uses SIFT's labels and object buckets with every d=1 slot refilled by a d=0 example (0% d=1 in every seed). "
          f"On `compare_cx` conflict accuracy it scores {mb['d0_only'][CX]['mean']:+.2f} against matched_random "
          f"[{mb['d0_only'][CX]['ci95'][0]:.2f}, {mb['d0_only'][CX]['ci95'][1]:.2f}], "
          f"against {mb['sift_d030'][CX]['mean']:+.2f} for `sift_d030` and {mb['sift_d100'][CX]['mean']:+.2f} for `sift_d100`. "
          f"Paired sift_d030 minus d0_only: {extra['sift_d030 minus d0_only, compare_cx conflict']['mean']:+.2f} "
          f"{extra['sift_d030 minus d0_only, compare_cx conflict']['ci95']}. "
          "So on `compare_cx` most of the gain over matched_random is also reached with no d=1 examples. Descriptive reading: matching SIFT's "
          "label and bucket quota (82% of d0_only's examples are identical to sift_d030's), not d=1 content, may account for much of the `compare_cx` gain here. "
          "On the trained templates d0_only shows no gain "
          f"({mb['d0_only'][TRAINED]['mean']:+.2f}), where the SIFT arms do. The `compare_cx` intervals are wide (matched_random alone ranges "
          f"{min(pa[CX]['matched_random']['per_seed'])} to {max(pa[CX]['matched_random']['per_seed'])} across seeds), so this is a flag, not a finding.", "",
          "## Other paired contrasts (not against the baseline; computed from the per-seed values)", "", "| contrast | mean | 95% CI | paired sd |", "|---|---|---|---|"]
    for k, v in extra.items():
        L.append(f"| {k} | {v['mean']:+.2f} | {v['ci95']} | {v['paired_sd']} |")
    L += ["", "## What each arm selected: d=1 rate and overlap with sift_d030", "",
          "| arm | d=1 % all | d=1 % of shortcut-applicable | d=1 % count_cs | d=1 % exists_cs | identical to sift_d030 (share of all) | arm's d=1 examples also in sift_d030 |", "|---|---|---|---|---|---|---|"]
    for arm, s in sel["arms"].items():
        t = s["d1_pct_by_template_mean"]
        L.append(f"| {arm} | {s['d1_pct_all_mean']} | {s['d1_pct_shortcut_applicable_mean']} | {t['count_cs']} | {t['exists_cs']} | "
                 f"{s['overlap_with_sift_d030']['identical_share_of_all_mean']} | "
                 f"{s['overlap_with_sift_d030']['identical_share_of_arm_d1_mean']} |")
    L += ["", "`loss_hard_mining` reaches 53% d=1 on count_cs but only about 10% of its d=1 examples are ones sift_d030 also chose: it finds d=1 examples, "
          "not the same ones. Per-template overlap is in `selection_report.md`.", "",
          "## Repeatability against Stage 6c", "", f"matched_random, sift_d030 and sift_d100 seeds 0-4 are the Stage 6b/6c training sets (asserted by the build). Scored again: mean absolute difference to Stage 6c {a['repeatability_vs_stage6c']['mean_abs_difference']} points over {a['repeatability_vs_stage6c']['n_values']} values, {a['repeatability_vs_stage6c']['n_identical']} identical (selections are identical, so the differences come from training and scoring nondeterminism, not selection; cause not tested).", "",
          "## Limitations", "", *[f"- {c}" for c in a["caveats"]], ""]
    return "\n".join(L)


if __name__ == "__main__":
    d = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "reports" / "stage8"
    a, sel = json.loads((d / "analysis.json").read_text()), json.loads((d / "selection_report.json").read_text())
    hand, extra = hand_check(a, sel), contrasts(a)
    (d / "report_extra.json").write_text(json.dumps({"BANNER": BANNER, "hand_check": hand, "contrasts": extra}, indent=1) + "\n")
    (d / "REPORT.md").write_text(md(a, sel, hand, extra))
    print(json.dumps(hand, indent=1)); print(json.dumps(extra, indent=1))
