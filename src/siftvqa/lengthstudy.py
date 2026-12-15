"""Stage 10a analysis (DEV / PILOT ONLY, PROTOCOL.md "Stage 10a"): training-length sweep. Every difference is paired by seed; mean with a 95% t interval and
sign counts; NO pass/fail rule and no claim. The next-step rule only decides whether we PROPOSE a test. Pure Python."""
from statistics import mean, stdev

from .followup import sign_counts
from .variance import compare

BANNER = "DEV / PILOT ONLY - NOT RESULTS (Stage 10a: training-length sweep, SmolVLM2)"
TRAINED = "trained_conflict"
METRICS = {TRAINED: "conflict accuracy, count_cs and exists_cs (trained templates)",
           "trained_non_conflict": "accuracy on trained-template items where the shortcut agrees with the truth",
           "plain_seen": "plain accuracy, seen templates",
           "loss_last10": "final training loss (mean of the last 10 steps)",
           "heldout_conflict": "compare_cx conflict accuracy (reported, not read)",
           "non_conflict_yes": "compare_cx non-conflict items, intended yes (reported, not read)"}


def metrics_of(run, template):
    h = run["held_out"][template]
    return {TRAINED: run["conflict"]["all_with_a_shortcut"]["conflict_pct"],
            "trained_non_conflict": run["conflict"]["all_with_a_shortcut"]["consistent_pct"],
            "plain_seen": run["plain"]["seen_pct"], "loss_last10": run.get("loss_last10"),
            "heldout_conflict": h["conflict_pct"], "non_conflict_yes": h["non_conflict_yes"]["pct"]}


def _diff(a, b):
    c = compare(a, b)["difference_a_minus_b"]
    return {**c, "signs": sign_counts(c["per_seed"])}


def next_step_rule(cfg, harm, b_long, b_short):
    """Fixed in PROTOCOL.md before any run: at the longer length (a) mean <= -harm_points AND below 0 in every seed, AND (b) strictly larger at the longer
    than at the shorter length in at least min_seeds_b seeds. Uses the per-seed values as reported (3 decimals). A proposal, not a claim."""
    h = cfg["rule_harm_points"]
    cond_a = harm["mean"] <= -h and all(d < 0 for d in harm["per_seed"])
    larger = [x > y for x, y in zip(b_long, b_short)]
    cond_b = sum(larger) >= cfg["rule_min_seeds_b"]
    return {"harm_at_longest": harm["mean"], "harm_per_seed": harm["per_seed"], "condition_a_met": cond_a,
            "sift_gain_larger_at_longest_per_seed": larger, "condition_b_met": cond_b, "propose_test": cond_a and cond_b}


def analyse_lengths(runs, frozen, cfg):
    arms, seeds, eps, base, t = cfg["arms"], cfg["seeds"], cfg["epochs_list"], cfg["baseline"], cfg["held_out_templates"][0]
    by = {(r["arm"], r["epochs"], r["seed"]): r for r in runs}
    want = [(a, e, s) for a in arms for e in eps for s in seeds]
    missing = [k for k in want if k not in by]
    if missing or len(by) != len(runs) or len(runs) != len(want) or frozen is None:
        raise ValueError(f"runs missing, duplicated or unexpected (or no frozen run); missing: {missing[:6]}")
    if len({r["dry_run"] for r in runs} | {frozen["dry_run"]}) != 1 or len({r["fingerprint"] for r in runs} | {frozen["fingerprint"]}) != 1:
        raise ValueError("runs mix dry and real results or come from different fingerprints")
    short, long_ = min(eps), max(eps)
    vals = {m: {(a, e): [metrics_of(by[a, e, s], t)[m] for s in seeds] for a in arms for e in eps} for m in METRICS}
    per = {m: {a: {str(e): {"per_seed": v, "mean": round(mean(v), 3), "sd": round(stdev(v), 3)} for (aa, e), v in d.items() if aa == a} for a in arms}
           for m, d in vals.items() if m != "loss_last10"}
    per["loss_last10"] = {a: {str(e): {"per_seed": v, "mean": None if None in v else round(mean(v), 3), "sd": None if None in v else round(stdev(v), 3)}
                              for (aa, e), v in vals["loss_last10"].items() if aa == a} for a in arms}      # None only in a dry run (no training)
    out = {"BANNER": BANNER, "baseline": base, "arms": arms, "seeds": seeds, "epochs": eps, "held_out_template": t, "metrics": METRICS,
           "config": {k: cfg[k] for k in ("batch_size", "lr", "lora_r", "resolution")}, "per_arm": per,
           "minus_baseline": {a: {str(e): {m: _diff(vals[m][a, e], vals[m][base, e]) for m in METRICS if m != "loss_last10"} for e in eps}
                              for a in arms if a != base}}
    harm, gain = out["minus_baseline"]["d0_only"], out["minus_baseline"]["sift_d030"]
    out["readings"] = {
        "a_shortcut_harm_d0_only_minus_matched_random": {str(e): harm[str(e)][TRAINED] for e in eps},
        "b_sift_d030_minus_matched_random": {str(e): gain[str(e)][TRAINED] for e in eps},
        "c_change_in_b_longest_minus_shortest": _diff([gain[str(long_)][TRAINED]["per_seed"][i] for i in range(len(seeds))],
                                                      [gain[str(short)][TRAINED]["per_seed"][i] for i in range(len(seeds))])}
    out["next_step_rule"] = next_step_rule(cfg, harm[str(long_)][TRAINED], gain[str(long_)][TRAINED]["per_seed"], gain[str(short)][TRAINED]["per_seed"])
    out["frozen_model"] = metrics_of(frozen, t)
    out["training"] = {a: {"realised_d1_pct_all": [by[a, short, s]["selected_d1"]["all"]["d1_pct"] for s in seeds],
                           "steps": {str(e): by[a, e, seeds[0]].get("steps") for e in eps}} for a in arms}
    out["caveats"] = [f"{len(seeds)} seeds per arm and length: paired sd has {len(seeds) - 1} df; read the intervals, not the sign counts",
                      "dev/pilot study: no pass/fail, no claim; the next-step rule only decides whether a test is PROPOSED",
                      "one model (SmolVLM2 at 384 px), one pool, one budget (400 examples), constant learning rate; 4 epochs repeat the same 400 examples",
                      "compare_cx is reported, not read: conflict items are all intended 'no' and the frozen model leans towards 'no'"]
    return out


def summary_md(an):
    eps, base = an["epochs"], an["baseline"]
    L = [f"# Stage 10a: training-length sweep on SmolVLM2 (dev, exploratory)", "", f"**{an['BANNER']}**", "",
         f"Epochs {eps}; seeds {an['seeds']}; lr {an['config']['lr']}, batch {an['config']['batch_size']}. Accuracy in points. Differences are paired by seed against "
         f"{base}: mean [95% interval, df {len(an['seeds']) - 1}] and signs +/0/-. No pass/fail rule.", "",
         "## Readings (trained-template conflict accuracy)", "", "| reading | epochs | mean [95% CI] | per seed | signs +/0/- |", "|---|---|---|---|---|"]
    r = an["readings"]
    for key, label in (("a_shortcut_harm_d0_only_minus_matched_random", "(a) d0_only minus matched_random"),
                       ("b_sift_d030_minus_matched_random", "(b) sift_d030 minus matched_random")):
        for e in eps:
            d = r[key][str(e)]
            L.append(f"| {label} | {e} | {d['mean']} [{d['ci95'][0]}, {d['ci95'][1]}] | {d['per_seed']} | {d['signs']['positive']}/{d['signs']['zero']}/{d['signs']['negative']} |")
    c = r["c_change_in_b_longest_minus_shortest"]
    L.append(f"| (c) change in (b), {max(eps)} minus {min(eps)} epochs | | {c['mean']} [{c['ci95'][0]}, {c['ci95'][1]}] | {c['per_seed']} | "
             f"{c['signs']['positive']}/{c['signs']['zero']}/{c['signs']['negative']} |")
    n = an["next_step_rule"]
    L += ["", "## Next-step rule (fixed in PROTOCOL.md before the run; a proposal, not a claim)", "",
          f"- (a) at {max(eps)} epochs: mean {n['harm_at_longest']}, per seed {n['harm_per_seed']}: condition met = **{n['condition_a_met']}**",
          f"- (b) larger at {max(eps)} than at {min(eps)} epochs, per seed {n['sift_gain_larger_at_longest_per_seed']}: condition met = **{n['condition_b_met']}**",
          f"- **Propose a pre-registered SIFT-versus-random test: {'YES' if n['propose_test'] else 'NO'}**"
          + ("" if n["propose_test"] else " (this setup does not produce shortcut learning at these lengths, by the rule; no test is run)"), "",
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
    L += ["", f"Frozen model on this evaluation: `{an['frozen_model']}`", "", "## Training", "| arm | realised d=1 % (all) per seed | steps per length |", "|---|---|---|"]
    L += [f"| {a} | {v['realised_d1_pct_all']} | {v['steps']} |" for a, v in an["training"].items()]
    L += ["", "## Caveats"] + [f"- {c_}" for c_ in an["caveats"]]
    return "\n".join(L) + "\n"
