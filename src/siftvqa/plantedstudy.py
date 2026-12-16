"""Stage 10b analysis (DEV / PILOT ONLY, PROTOCOL.md "Stage 10b (dev): planted shortcut"): readings paired by seed (mean, paired sd, 95% t interval df 2,
signs); NO pass/fail and no claim. The next-step rule only decides whether a test is PROPOSED. Pure Python."""
from statistics import mean, stdev

from .lengthstudy import _diff
from .planted import BANNER

METRICS = {"cue_conflict": "cue-conflict accuracy (tint disagrees with the answer), tinted compare_shape",
           "cue_aligned": "cue-aligned accuracy (tint agrees with the answer), tinted compare_shape",
           "gap": "cue gap (aligned minus conflict)",
           "plain_count_cs": "plain accuracy, untinted count_cs (guard)", "plain_exists_cs": "plain accuracy, untinted exists_cs (guard)",
           "plain_compare_shape": "plain accuracy, untinted compare_shape", "loss_last10": "final training loss (mean of the last 10 steps)"}


def metrics_of(run):
    c, p = run["cue"], run["plain"]["by_template_pct"]
    return {"cue_conflict": c["conflict_pct"], "cue_aligned": c["aligned_pct"], "gap": c["gap"], "plain_count_cs": p["count_cs"],
            "plain_exists_cs": p["exists_cs"], "plain_compare_shape": p["compare_shape"], "loss_last10": run.get("loss_last10")}


def next_step_rule(cfg, gap_base, sift_minus_base):
    """Fixed in PROTOCOL.md before any run: at the longest length (1) matched_random's cue gap >= rule_gap_points in every seed AND (2) sift_d030 minus
    matched_random on cue-conflict accuracy > 0 in at least rule_min_seeds_sift seeds. A proposal, not a claim."""
    c1 = all(g >= cfg["rule_gap_points"] for g in gap_base)
    above = [d > 0 for d in sift_minus_base]
    c2 = sum(above) >= cfg["rule_min_seeds_sift"]
    return {"gap_matched_random_per_seed": gap_base, "condition_1_met": c1, "sift_minus_matched_random_per_seed": sift_minus_base,
            "sift_above_zero_per_seed": above, "condition_2_met": c2, "propose_test": c1 and c2}


def analyse_planted(runs, frozen, cfg):
    arms, seeds, eps, base = cfg["arms"], cfg["seeds"], cfg["epochs_list"], cfg["baseline"]
    by = {(r["arm"], r["epochs"], r["seed"]): r for r in runs}
    want = [(a, e, s) for a in arms for e in eps for s in seeds]
    missing = [k for k in want if k not in by]
    if missing or len(by) != len(runs) or len(runs) != len(want) or frozen is None:
        raise ValueError(f"runs missing, duplicated or unexpected (or no frozen run); missing: {missing[:6]}")
    if len({r["dry_run"] for r in runs} | {frozen["dry_run"]}) != 1 or len({r["fingerprint"] for r in runs} | {frozen["fingerprint"]}) != 1:
        raise ValueError("runs mix dry and real results or come from different fingerprints")
    long_ = max(eps)
    vals = {m: {(a, e): [metrics_of(by[a, e, s])[m] for s in seeds] for a in arms for e in eps} for m in METRICS}
    fz = metrics_of(frozen)
    st = lambda v: {"per_seed": v, "mean": None if None in v else round(mean(v), 3), "sd": None if None in v else round(stdev(v), 3)}
    per = {m: {a: {str(e): st(vals[m][a, e]) for e in eps} for a in arms} for m in METRICS}
    diff_m = [m for m in METRICS if m != "loss_last10"]
    out = {"BANNER": BANNER, "baseline": base, "arms": arms, "seeds": seeds, "epochs": eps, "template": cfg["template"], "metrics": METRICS,
           "config": {k: cfg[k] for k in ("batch_size", "lr", "lora_r", "resolution")}, "per_arm": per, "frozen_model": fz,
           "minus_baseline": {a: {str(e): {m: _diff(vals[m][a, e], vals[m][base, e]) for m in diff_m} for e in eps} for a in arms if a != base}}
    out["harm_H_frozen_minus_arm_cue_conflict"] = {a: {str(e): _diff([fz["cue_conflict"]] * len(seeds), vals["cue_conflict"][a, e]) for e in eps} for a in arms}
    s_d = out["minus_baseline"]["sift_d030"][str(long_)]["cue_conflict"]["per_seed"]
    out["next_step_rule"] = next_step_rule(cfg, vals["gap"][base, long_], s_d)
    out["training"] = {a: {"steps": {str(e): by[a, e, seeds[0]].get("steps") for e in eps},
                           "tinted_d1_of_200_per_seed": [by[a, min(eps), s]["tinted_d1"] for s in seeds]} for a in arms}
    out["caveats"] = [f"{len(seeds)} seeds per arm and length: paired sd has {len(seeds) - 1} df; read the intervals, not the sign counts",
                      "dev/pilot study: no pass/fail, no claim; the next-step rule only decides whether a test is PROPOSED",
                      "one model (SmolVLM2 at 384 px), one planted cue (a background tint), one template, one budget (200 tinted + 200 untinted examples)",
                      "tinted evaluation items are the same dev questions under each tint: aligned and conflict items are paired within item"]
    return out


def summary_md(an):
    eps, base, long_ = an["epochs"], an["baseline"], max(an["epochs"])
    row = lambda label, e, d: (f"| {label} | {e} | {d['mean']} [{d['ci95'][0]}, {d['ci95'][1]}] | {d['per_seed']} | "
                               f"{d['signs']['positive']}/{d['signs']['zero']}/{d['signs']['negative']} |")
    L = ["# Stage 10b: planted tint shortcut on SmolVLM2 (dev, exploratory)", "", f"**{an['BANNER']}**", "",
         f"Template {an['template']}; epochs {eps}; seeds {an['seeds']}; lr {an['config']['lr']}, batch {an['config']['batch_size']}. Accuracy in points. Differences "
         f"are paired by seed against {base}: mean [95% interval, df {len(an['seeds']) - 1}] and signs +/0/-. No pass/fail rule.", "",
         "## Readings", "", "| reading | epochs | mean [95% CI] | per seed | signs +/0/- |", "|---|---|---|---|---|"]
    fz = an["frozen_model"]
    L.append(f"| (G) frozen model cue gap (reference) | | {fz['gap']} | | |")
    for a in an["arms"]:
        for e in eps:
            v = an["per_arm"]["gap"][a][str(e)]
            L.append(f"| (G) cue gap, {a} | {e} | {v['mean']} (sd {v['sd']}) | {v['per_seed']} | |")
    for a in an["arms"]:
        for e in eps:
            L.append(row(f"(H) harm = frozen minus {a}, cue-conflict (non-gating)", e, an["harm_H_frozen_minus_arm_cue_conflict"][a][str(e)]))
    for a in ("sift_d030", "d0_only"):
        for e in eps:
            L.append(row(f"(S) {a} minus {base}, cue-conflict", e, an["minus_baseline"][a][str(e)]["cue_conflict"]))
    n = an["next_step_rule"]
    L += ["", "## Next-step rule (fixed in PROTOCOL.md before any run; a proposal, not a claim)", "",
          f"- (1) at {long_} epochs the cue gap of {base} per seed {n['gap_matched_random_per_seed']} (needs at least 5.0 in all seeds): met = **{n['condition_1_met']}**",
          f"- (2) sift_d030 minus {base} on cue-conflict accuracy per seed {n['sift_minus_matched_random_per_seed']} (above 0 in at least 2 seeds): met = **{n['condition_2_met']}**",
          f"- **Propose a pre-registered test: {'YES' if n['propose_test'] else 'NO'}**"
          + ("" if n["propose_test"] else " (by the rule; no test is run)"), "",
          "## All metrics per arm and length", "", "| metric | arm | epochs | per seed | mean (sd) | minus baseline [95% CI] | signs +/0/- |", "|---|---|---|---|---|---|---|"]
    for m, per in an["per_arm"].items():
        for a, byep in per.items():
            for e, v in byep.items():
                if a == base or m == "loss_last10":
                    cell = ["", ""]
                else:
                    d = an["minus_baseline"][a][e][m]
                    cell = [f"{d['mean']} [{d['ci95'][0]}, {d['ci95'][1]}]", f"{d['signs']['positive']}/{d['signs']['zero']}/{d['signs']['negative']}"]
                L.append(f"| {an['metrics'][m]} | {a} | {e} | {v['per_seed']} | {v['mean']} ({v['sd']}) | {cell[0]} | {cell[1]} |")
    L += ["", f"Frozen model on this evaluation: `{fz}`", "", "## Training", "| arm | tinted d=1 (of 200) per seed | steps per length |", "|---|---|---|"]
    L += [f"| {a} | {v['tinted_d1_of_200_per_seed']} | {v['steps']} |" for a, v in an["training"].items()]
    L += ["", "## Caveats"] + [f"- {c}" for c in an["caveats"]]
    return "\n".join(L) + "\n"
