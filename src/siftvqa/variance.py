"""Stage 6 analysis: seed variance, shortcut-aware minus matched random, minimum detectable difference and a
test-size recommendation. Pure Python; reads only the per-run result files (DEV split). Never touches test.

Statistics (fixed before any run):
  per arm        mean and sample sd (n-1) over seeds
  difference     paired by seed (same seed, same shared base), mean with a 95% t interval, df = k-1
  sigma_seed     pooled within-arm sd, df = 2(k-1), with a 95% chi-square interval
  psi            share of paired held-out items on which the two arms' joint correctness differs (mean over seeds)
  MDD / sizes    siftvqa.power (normal approximation), 80% power, two-sided alpha 0.05
  recommendation smallest k in (3, 5, 8) for which SOME test size reaches 80% power for the 3-point margin
                 using the point estimate of sigma; the value at sigma's upper bound is reported beside it
"""
from math import ceil, sqrt
from statistics import mean, stdev

from .cost import arm_hours
from .power import min_detectable_delta, n_with_seed_noise

BANNER = "DEV / PILOT ONLY - NOT RESULTS"
MARGIN, GUARD = 0.03, 2.0
KS = (3, 5, 8)
# two-sided 95% Student t, by degrees of freedom
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 23: 2.069}
# chi-square (2.5% and 97.5% points), by degrees of freedom
CHI2 = {1: (0.000982, 5.024), 2: (0.0506, 7.378), 3: (0.216, 9.348), 4: (0.484, 11.143),
        6: (1.237, 14.449), 8: (2.180, 17.535), 14: (5.629, 26.119),
        10: (3.247, 20.483), 15: (6.262, 27.488), 16: (6.908, 28.845), 30: (16.791, 46.979), 46: (29.160, 66.617)}
METRICS = {"joint_heldout": "joint score, held-out (primary analogue)", "plain_heldout": "plain accuracy, held-out",
           "plain_seen": "plain accuracy, seen (guard)", "joint_seen": "joint score, seen",
           "conflict": "accuracy on conflict items (count, exists)", "consistent": "accuracy on consistent items (count, exists)"}


def metrics_of(run):
    return {"joint_heldout": run["joint"]["held_out"]["joint_pct"], "joint_seen": run["joint"]["seen"]["joint_pct"],
            "plain_heldout": run["plain"]["held_out_pct"], "plain_seen": run["plain"]["seen_pct"],
            "conflict": run["conflict"]["all_with_a_shortcut"]["conflict_pct"],
            "consistent": run["conflict"]["all_with_a_shortcut"]["consistent_pct"]}


def sd_interval(s, df):
    lo, hi = CHI2[df]
    return [round(s * sqrt(df / hi), 3), round(s * sqrt(df / lo), 3)]


def compare(a, b):
    """a, b: scores of arm A and arm B, in the same seed order. -> per-arm summaries and the paired difference A - B."""
    k = len(a)
    if k != len(b) or k < 2:
        raise ValueError("need the same seeds (at least 2) for both arms")
    d = [x - y for x, y in zip(a, b)]
    md, sdd = mean(d), stdev(d)
    half = T975[k - 1] * sdd / sqrt(k)
    pooled = sqrt((stdev(a) ** 2 + stdev(b) ** 2) / 2)
    r = lambda x: round(x, 3)
    return {"a": {"per_seed": a, "mean": r(mean(a)), "sd": r(stdev(a))},
            "b": {"per_seed": b, "mean": r(mean(b)), "sd": r(stdev(b))},
            "difference_a_minus_b": {"per_seed": [r(x) for x in d], "mean": r(md), "sd": r(sdd),
                                     "ci95": [r(md - half), r(md + half)], "df": k - 1},
            "sigma_seed_pooled": {"points": r(pooled), "df": 2 * (k - 1), "ci95": sd_interval(pooled, 2 * (k - 1))}}


def discordance(joint_a, joint_b):
    """Share of items on which two runs differ (one joint-correct, the other not). Dicts qid -> 0/1."""
    if set(joint_a) != set(joint_b):
        raise ValueError("runs were scored on different items")
    return sum(joint_a[q] != joint_b[q] for q in joint_a) / len(joint_a)


def mdd_points(n, psi, sigma_points, k):
    if psi <= 2e-4:
        return None
    d = min_detectable_delta(n, psi, sigma_points / 100, k)
    return None if d is None else round(100 * d, 2)


def size_table(psi, sigma_point, sigma_upper, coverage, step_cost=None):
    """Paired held-out items and test scenes needed for the 3-point margin. psi below the margin is raised to it
    (a 3-point gain needs at least 3% discordant items)."""
    psi_used = max(psi, MARGIN)
    rows = []
    for k in KS:
        for label, sig in (("point", sigma_point), ("upper95", sigma_upper)):
            n = n_with_seed_noise(MARGIN, psi_used, sig / 100, k)
            row = {"k_seeds": k, "sigma": label, "sigma_points": sig, "paired_items": n,
                   "test_scenes": None if n is None else ceil(n / coverage)}
            if n is not None and step_cost:
                evals = round(step_cost["eval_items_per_500_scenes"] * max(row["test_scenes"], 500) / 500)
                a = arm_hours(step_cost["sec_per_step"], step_cost["batch"], step_cost["n_train"], step_cost["epochs"],
                              step_cost["sec_per_eval"], evals)
                row["gpu_hours_4_arms_ESTIMATE"] = round(4 * k * a["total_hours"], 1)
            rows.append(row)
    return {"psi_measured": round(psi, 4), "psi_used": round(psi_used, 4), "psi_floor_applied": psi < MARGIN, "rows": rows}


def recommend(table):
    for k in KS:
        point = next(r for r in table["rows"] if r["k_seeds"] == k and r["sigma"] == "point")
        if point["paired_items"] is not None:
            upper = next(r for r in table["rows"] if r["k_seeds"] == k and r["sigma"] == "upper95")
            return {"reachable": True, "k_seeds": k, "paired_items": point["paired_items"], "test_scenes": point["test_scenes"],
                    "at_sigma_upper95": {"paired_items": upper["paired_items"], "test_scenes": upper["test_scenes"]}}
    return {"reachable": False, "note": "seed noise at its point estimate exceeds the ceiling for every k in %s: no test size "
                                       "gives 80%% power for a 3-point margin" % (KS,)}


def analyse(runs, frozen, arms, seeds, n_test_paired, coverage, step_cost=None):
    """runs: list of per-run result dicts. Every (arm, seed) must be present: nothing is dropped."""
    by = {(r["arm"], r["seed"]): r for r in runs}
    missing = [(a, s) for a in arms for s in seeds if (a, s) not in by]
    if missing or len(by) != len(runs):
        raise ValueError(f"runs missing or duplicated; missing: {missing}")
    a, b = "shortcut_aware", "matched_random"
    out = {"BANNER": BANNER, "arms": {"a": a, "b": b}, "seeds": seeds, "metrics": {}}
    for m, desc in METRICS.items():
        out["metrics"][m] = {"description": desc, **compare([metrics_of(by[a, s])[m] for s in seeds],
                                                            [metrics_of(by[b, s])[m] for s in seeds])}
    psi = mean(discordance(by[a, s]["joint_items"], by[b, s]["joint_items"]) for s in seeds)
    sig = out["metrics"]["joint_heldout"]["sigma_seed_pooled"]
    k = len(seeds)
    n_dev = len(by[a, seeds[0]]["joint_items"])
    out["minimum_detectable_difference_points"] = {
        "note": f"joint held-out, k={k} seeds, 80% power; null = not reachable at this size",
        f"current_test_n={n_test_paired}": {"sigma_point": mdd_points(n_test_paired, psi, sig["points"], k),
                                            "sigma_upper95": mdd_points(n_test_paired, psi, sig["ci95"][1], k)},
        f"dev_n={n_dev}": {"sigma_point": mdd_points(n_dev, psi, sig["points"], k),
                           "sigma_upper95": mdd_points(n_dev, psi, sig["ci95"][1], k)}}
    table = size_table(psi, sig["points"], sig["ci95"][1], coverage, step_cost)
    rec = recommend(table)
    why = []
    if sig["points"] == 0:
        why.append("measured seed sd is exactly 0 (all seeds scored the same, e.g. at ceiling)")
    if table["psi_floor_applied"]:
        why.append("measured discordance is below the margin, so sizing rests on an assumed floor")
    if why:
        rec["UNRELIABLE"] = "; ".join(why) + ": do not fix a test size from this run"
    out["test_size"] = {"margin_points": 100 * MARGIN, "paired_coverage_of_test_scenes": coverage, **table,
                        "recommendation": rec}
    gd = out["metrics"]["plain_seen"]["difference_a_minus_b"]["mean"]
    out["seen_guard"] = {"mean_difference_points": gd, "within_2_points": gd >= -GUARD}
    out["frozen_model_on_dev"] = {m: v for m, v in metrics_of(frozen).items()} if frozen else None
    out["caveats"] = [f"{k} seeds give a very rough sd; read the interval, not the point estimate",
                      "dev held-out is compare_cc, not the test held-out compare_cs: carry-over of sigma and psi is ASSUMED",
                      "sigma over a fixed item set includes training and selection randomness"]
    return out


def summary_md(an):
    L = [f"# Stage 6 variance study", "", f"**{BANNER}**", "",
         f"Arms: A = {an['arms']['a']}, B = {an['arms']['b']}; seeds {an['seeds']}. All values in accuracy points.", "",
         "| metric | A per seed | A mean (sd) | B per seed | B mean (sd) | A-B per seed | A-B mean [95% CI] |", "|---|---|---|---|---|---|---|"]
    for v in an["metrics"].values():
        d = v["difference_a_minus_b"]
        L.append(f"| {v['description']} | {v['a']['per_seed']} | {v['a']['mean']} ({v['a']['sd']}) | {v['b']['per_seed']} | "
                 f"{v['b']['mean']} ({v['b']['sd']}) | {d['per_seed']} | {d['mean']} [{d['ci95'][0]}, {d['ci95'][1]}] |")
    s = an["metrics"]["joint_heldout"]["sigma_seed_pooled"]
    t = an["test_size"]
    L += ["", f"Seed sd of the joint held-out score (pooled): {s['points']} points, 95% interval {s['ci95']} (df {s['df']}).",
          f"Measured discordance psi: {t['psi_measured']}" + (" (raised to the margin for sizing)" if t["psi_floor_applied"] else "") + ".", "",
          "## Minimum detectable difference (points)", "```", str(an["minimum_detectable_difference_points"]), "```",
          "## Test size for a 3-point margin", "", "| seeds | sigma | sd (points) | paired items | test scenes | GPU-h, 4 arms (estimate) |", "|---|---|---|---|---|---|"]
    for r in t["rows"]:
        L.append(f"| {r['k_seeds']} | {r['sigma']} | {r['sigma_points']} | {r['paired_items'] or 'unreachable'} | {r['test_scenes'] or 'unreachable'} | {r.get('gpu_hours_4_arms_ESTIMATE', '')} |")
    L += ["", f"Recommendation (rule fixed before the run): `{t['recommendation']}`", "",
          f"Seen guard: mean difference {an['seen_guard']['mean_difference_points']} points (within 2: {an['seen_guard']['within_2_points']}).",
          f"Frozen model on dev: `{an['frozen_model_on_dev']}`", "", "## Caveats"] + [f"- {c}" for c in an["caveats"]]
    return "\n".join(L) + "\n"


# ----------------------------------------------------------------------------- Stage 6b: dose sweep (rules in PROTOCOL.md v3)
DOSE_METRICS = {m: METRICS[m] for m in ("joint_heldout", "plain_heldout", "plain_seen", "conflict", "consistent")}


def dose_metrics_of(run):
    """Like metrics_of, without the seen joint score (not computed in Stage 6b)."""
    return {"joint_heldout": run["joint"]["held_out"]["joint_pct"], "plain_heldout": run["plain"]["held_out_pct"],
            "plain_seen": run["plain"]["seen_pct"], "conflict": run["conflict"]["all_with_a_shortcut"]["conflict_pct"],
            "consistent": run["conflict"]["all_with_a_shortcut"]["consistent_pct"]}


def dose_rule(comparisons, doses, guard):
    """Highest mean joint held-out among doses that pass the seen guard (mean paired difference >= -guard) and whose
    conflict accuracy is not below the baseline (mean paired difference >= 0). Equal means: lower dose."""
    rows = []
    for arm, c in comparisons.items():
        seen = c["plain_seen"]["difference_a_minus_b"]["mean"]
        conf = c["conflict"]["difference_a_minus_b"]["mean"]
        rows.append({"arm": arm, "dose": doses[arm], "mean_joint_heldout": c["joint_heldout"]["a"]["mean"],
                     "seen_difference": seen, "seen_guard_passed": seen >= -guard, "conflict_difference": conf,
                     "conflict_not_below_baseline": conf >= 0, "qualifies": seen >= -guard and conf >= 0})
    ok = [r for r in rows if r["qualifies"]]
    chosen = min(ok, key=lambda r: (-r["mean_joint_heldout"], r["dose"]))["arm"] if ok else None
    return {"candidates": rows, "chosen": chosen,
            "statement": f"dose carried forward: {chosen}" if chosen else "no dose qualifies: none is carried forward"}


def analyse_dose(runs, frozen, cfg, n_test_paired, previous_sd=None):
    """runs: per-run result dicts of Stage 6b. Every (arm, seed) must be present: nothing is dropped."""
    arms, seeds, base = cfg["arms"], cfg["seeds"], cfg["baseline"]
    by = {(r["arm"], r["seed"]): r for r in runs}
    missing = [(a, s) for a in arms for s in seeds if (a, s) not in by]
    if missing or len(by) != len(runs) or len(runs) != len(arms) * len(seeds):
        raise ValueError(f"runs missing, duplicated or unexpected; missing: {missing}")
    for s in seeds:                                   # the design guarantee: same labels in every arm of a seed
        labels = [{t: v["answer_counts"] for t, v in by[a, s]["selected_d1"]["by_template"].items()} for a in arms]
        if any(x != labels[0] for x in labels):
            raise ValueError(f"seed {s}: arms differ in their answer counts")
    k = len(seeds)
    values = {m: {a: [dose_metrics_of(by[a, s])[m] for s in seeds] for a in arms} for m in DOSE_METRICS}
    out = {"BANNER": BANNER, "baseline": base, "arms": arms, "seeds": seeds, "doses": cfg["doses"],
           "config": {x: cfg[x] for x in ("epochs", "batch_size", "lr")}}
    out["per_arm"] = {m: {a: {"per_seed": v, "mean": round(mean(v), 3), "sd": round(stdev(v), 3)} for a, v in values[m].items()}
                      for m in DOSE_METRICS}
    comps = {a: {m: compare(values[m][a], values[m][base]) for m in DOSE_METRICS} for a in arms if a != base}
    out["minus_baseline"] = {a: {m: c[m]["difference_a_minus_b"] for m in DOSE_METRICS} for a, c in comps.items()}

    pooled = sqrt(mean(stdev(v) ** 2 for v in values["joint_heldout"].values()))
    df = len(arms) * (k - 1)
    ceiling = cfg["sd_ceiling_points"]
    sd = {"pooled_points": round(pooled, 3), "df": df, "ci95": sd_interval(pooled, df),
          "per_arm": {a: {"points": round(stdev(v), 3), "ci95": sd_interval(stdev(v), k - 1)}
                      for a, v in values["joint_heldout"].items()},
          "ceiling_points": ceiling, "promising": pooled <= ceiling,
          "consequence": "pooled sd is within the ceiling" if pooled <= ceiling else
                         f"pooled sd above the ceiling: the study uses {cfg['fallback_seeds']} seeds and reports the effect size "
                         "with its CI as is (no metric or design change after results)",
          "stage6_3_seeds_for_reference": previous_sd}
    if pooled == 0:
        sd["UNRELIABLE"] = "measured seed sd is exactly 0 (all seeds scored the same, e.g. at ceiling)"
    out["seed_sd_joint_heldout"] = sd
    psi = {a: mean(discordance(by[a, s]["joint_items"], by[base, s]["joint_items"]) for s in seeds) for a in comps}
    out["discordance_vs_baseline"] = {a: round(v, 4) for a, v in psi.items()}
    out["mdd_points_at_current_test_size"] = {
        "note": f"joint held-out, n={n_test_paired} pairs, 80% power, pooled sd point estimate, discordance of shortcut_aware; null = not reachable",
        **{f"k={n}": mdd_points(n_test_paired, psi["shortcut_aware"], pooled, n) for n in (5, 8)}}
    out["dose_rule"] = dose_rule(comps, cfg["doses"], cfg["seen_guard_points"])

    out["training"] = {a: {"realised_d1_pct_shortcut_applicable": [by[a, s]["selected_d1"]["shortcut_applicable"]["d1_pct"] for s in seeds],
                           "loss_last10": [by[a, s].get("loss_last10") for s in seeds]} for a in arms}
    out["frozen_model_on_dev"] = {m: dose_metrics_of(frozen)[m] for m in DOSE_METRICS} if frozen else None
    diag = {}
    for a in arms:
        d = [by[a, s]["diagnostics"] for s in seeds]
        diag[a] = {"relevant_edit_correct_true_yes": [f"{x['relevant_edit']['true_yes']['correct']}/{x['relevant_edit']['true_yes']['n']}" for x in d],
                   "relevant_edit_correct_true_no": [f"{x['relevant_edit']['true_no']['correct']}/{x['relevant_edit']['true_no']['n']}" for x in d],
                   "relevant_edit_auc_yes_vs_no": [x["relevant_edit"]["auc"] for x in d],
                   "count_conflict": [x["count_conflict"] for x in d]}
    out["diagnostics_descriptive"] = diag
    out["caveats"] = [f"{k} seeds per arm: read intervals, not point estimates",
                      "three dose comparisons without multiplicity correction",
                      "epochs and lr changed together relative to Stage 6",
                      "dev held-out is compare_cc, not the test held-out compare_cs: carry-over is ASSUMED"]
    return out


def dose_summary_md(an):
    arms, base = an["arms"], an["baseline"]
    c = an["config"]
    L = ["# Stage 6b: noise reduction and d=1 dose sweep", "", f"**{an['BANNER']}**", "",
         f"{c['epochs']} epoch(s), lr {c['lr']}, batch {c['batch_size']}; seeds {an['seeds']}; baseline {base}. Accuracy points.", "",
         "| metric | arm | per seed | mean (sd) | minus baseline [95% CI] |", "|---|---|---|---|---|"]
    for m, per in an["per_arm"].items():
        for a in arms:
            v = per[a]
            d = "" if a == base else "{mean} [{ci95[0]}, {ci95[1]}]".format(**an["minus_baseline"][a][m])
            L.append(f"| {DOSE_METRICS[m]} | {a} | {v['per_seed']} | {v['mean']} ({v['sd']}) | {d} |")
    sd = an["seed_sd_joint_heldout"]
    L += ["", "## Seed sd of the joint held-out score",
          f"Pooled over arms: {sd['pooled_points']} points, 95% interval {sd['ci95']} (df {sd['df']}). Ceiling {sd['ceiling_points']}: "
          f"{sd['consequence']}.", f"Stage 6 (3 seeds), for reference: {sd['stage6_3_seeds_for_reference']}"]
    if "UNRELIABLE" in sd:
        L.append(f"UNRELIABLE: {sd['UNRELIABLE']}")
    L += ["", "| arm | sd | 95% interval |", "|---|---|---|"]
    L += [f"| {a} | {v['points']} | {v['ci95']} |" for a, v in sd["per_arm"].items()]
    L += ["", f"Minimum detectable difference: `{an['mdd_points_at_current_test_size']}`", "", "## Dose-selection rule (fixed in PROTOCOL.md v3)",
          "| arm | dose | mean joint held-out | seen diff | conflict diff | qualifies |", "|---|---|---|---|---|---|"]
    L += [f"| {r['arm']} | {r['dose']} | {r['mean_joint_heldout']} | {r['seen_difference']} | {r['conflict_difference']} | {r['qualifies']} |"
          for r in an["dose_rule"]["candidates"]]
    L += ["", f"**{an['dose_rule']['statement']}**", "", "## Training", "| arm | d=1 % (count, exists) per seed | final loss per seed |", "|---|---|---|"]
    L += [f"| {a} | {v['realised_d1_pct_shortcut_applicable']} | {v['loss_last10']} |" for a, v in an["training"].items()]
    L += ["", f"Frozen model on dev (Stage 6 run): `{an['frozen_model_on_dev']}`", "", "## Diagnostics (descriptive, per seed)",
          "| arm | relevant edit, true yes | relevant edit, true no | AUC yes vs no | count conflict, true 3+ (correct/under/over of n) |",
          "|---|---|---|---|---|"]
    for a, v in an["diagnostics_descriptive"].items():
        cc = [x["true_3_plus"] for x in v["count_conflict"]]
        L.append(f"| {a} | {v['relevant_edit_correct_true_yes']} | {v['relevant_edit_correct_true_no']} | {v['relevant_edit_auc_yes_vs_no']} | "
                 + ", ".join(f"{x['correct']}/{x['under']}/{x['over']} of {x['n']}" for x in cc) + " |")
    L += ["", "## Caveats"] + [f"- {x}" for x in an["caveats"]]
    return "\n".join(L) + "\n"
