"""Stage 8b analysis (DEV / PILOT ONLY, PROTOCOL.md version 5 draft): every selector minus matched_random, paired by seed, per metric.
Effect sizes with 95% intervals and sign counts; NO pass/fail rule, no multiplicity claim. Guards are reported as flags only. Pure Python."""
from statistics import mean, stdev

from .followup import sign_counts
from .variance import compare

BANNER = "DEV / PILOT ONLY - NOT RESULTS (Stage 8b selector comparison; PROTOCOL.md version 5 draft, exploratory)"


def metric_names(templates):
    m = {}
    for t in templates:
        m[f"heldout_conflict[{t}]"] = f"held-out conflict accuracy, {t}"
        m[f"heldout_plain[{t}]"] = f"plain accuracy, all {t} questions"
        m[f"non_conflict_yes[{t}]"] = f"{t} non-conflict items, intended yes (guard)"
        m[f"non_conflict_no[{t}]"] = f"{t} non-conflict items, intended no"
    m["trained_conflict_count_cs"] = "conflict accuracy, count_cs (trained template, frozen shortcuts)"
    m["trained_conflict_all"] = "conflict accuracy, count_cs and exists_cs (trained templates)"
    m["plain_seen"] = "plain accuracy, seen templates (guard)"
    return m


def metrics_of(run, templates):
    out = {"trained_conflict_count_cs": run["conflict"]["by_template"]["count_cs"]["conflict_pct"],
           "trained_conflict_all": run["conflict"]["all_with_a_shortcut"]["conflict_pct"], "plain_seen": run["plain"]["seen_pct"]}
    for t in templates:
        h = run["held_out"][t]
        out[f"heldout_conflict[{t}]"] = h["conflict_pct"]
        out[f"heldout_plain[{t}]"] = run["plain"]["by_template_pct"][t]
        out[f"non_conflict_yes[{t}]"] = h["non_conflict_yes"]["pct"]
        out[f"non_conflict_no[{t}]"] = h["non_conflict_no"]["pct"]
    return out


def guard_flags(diffs, cfg, templates):
    """Descriptive flags (not criteria): the mean seen-plain change is no worse than -seen_guard_points; the non-conflict yes change is no
    worse than -yes_guard_points."""
    f = {"seen_plain_within_guard": diffs["plain_seen"]["mean"] >= -cfg["seen_guard_points"]}
    for t in templates:
        f[f"non_conflict_yes_within_guard[{t}]"] = diffs[f"non_conflict_yes[{t}]"]["mean"] >= -cfg["yes_guard_points"]
    return f


def repeatability(runs, prior, templates, names):
    """Seeds 0-4 of arms that repeat Stage 6b/6c selections: the same training sets scored again. prior: {(stage6c arm, seed): run}."""
    out = {}
    for (arm, seed), r in sorted(runs.items()):
        p = prior.get((names.get(arm), seed))
        if p is None:
            continue
        out[f"{arm}_seed{seed}"] = {"heldout_conflict_difference": round(r["held_out"][templates[0]]["conflict_pct"] - p["held_out_conflict"]["conflict_pct"], 3),
                                    "plain_seen_difference": round(r["plain"]["seen_pct"] - p["plain"]["seen_pct"], 3)}
    d = [abs(x) for v in out.values() for x in v.values()]
    return {"per_run": out, "mean_abs_difference": round(mean(d), 3) if d else None, "n_identical": sum(x == 0 for x in d), "n_values": len(d)}


def analyse_selectors(runs, frozen, cfg, selection_report=None, prior_runs=None, repeat_names=None):
    arms, seeds, base, templates = cfg["arms"], cfg["seeds"], cfg["baseline"], cfg["held_out_templates"]
    by = {(r["arm"], r["seed"]): r for r in runs}
    missing = [(a, s) for a in arms for s in seeds if (a, s) not in by]
    if missing or len(by) != len(runs) or len(runs) != len(arms) * len(seeds):
        raise ValueError(f"runs missing, duplicated or unexpected; missing: {missing}")
    names = metric_names(templates)
    values = {m: {a: [metrics_of(by[a, s], templates)[m] for s in seeds] for a in arms} for m in names}
    out = {"BANNER": BANNER, "baseline": base, "arms": arms, "seeds": seeds, "held_out_templates": templates,
           "config": {x: cfg[x] for x in ("epochs", "batch_size", "lr")}, "metrics": names,
           "per_arm": {m: {a: {"per_seed": v, "mean": round(mean(v), 3), "sd": round(stdev(v), 3)} for a, v in values[m].items()} for m in names}}
    comps = {a: {m: compare(values[m][a], values[m][base]) for m in names} for a in arms if a != base}
    out["minus_baseline"] = {a: {m: {**c[m]["difference_a_minus_b"], "signs": sign_counts(c[m]["difference_a_minus_b"]["per_seed"])} for m in names}
                             for a, c in comps.items()}
    out["guard_flags"] = {a: guard_flags(out["minus_baseline"][a], cfg, templates) for a in comps}
    out["frozen_model"] = metrics_of(frozen, templates) if frozen else None
    out["training"] = {a: {"realised_d1_pct_all": [by[a, s]["selected_d1"]["all"]["d1_pct"] for s in seeds],
                           "loss_last10": [by[a, s].get("loss_last10") for s in seeds]} for a in arms}
    out["selection_report"] = selection_report
    out["repeatability_vs_stage6c"] = repeatability(by, prior_runs, templates, repeat_names or {}) if prior_runs else None
    out["caveats"] = [f"{len(seeds)} seeds per arm: paired sd has {len(seeds) - 1} df; read the intervals, not the p-like sign counts",
                      "exploratory dev study: no pass/fail rule, no success claim, no multiplicity correction across arms and metrics",
                      "qualification of the held-out template and the measurement use the same 500 dev eval scenes; any confirmatory study must check "
                      "headroom on dev scenes and measure on test scenes",
                      "held-out conflict items are all intended 'no': a bias toward 'no' would look like a gain (see the non-conflict yes guard)",
                      "two compare_cx questions per eval scene: items on one scene are not independent",
                      "one held-out template qualified: nothing here says whether another template would behave the same"]
    return out


def summary_md(an):
    arms, base = an["arms"], an["baseline"]
    L = [f"# Stage 8b: selector comparison on {', '.join(an['held_out_templates'])} (dev, exploratory)", "", f"**{an['BANNER']}**", "",
         f"{an['config']['epochs']} epoch, lr {an['config']['lr']}, batch {an['config']['batch_size']}; seeds {an['seeds']}; paired against {base}. Accuracy points. "
         "No pass/fail rule: effect sizes with 95% intervals only.", "",
         "| metric | arm | per seed | mean (sd) | minus baseline [95% CI] | signs +/0/- |", "|---|---|---|---|---|---|"]
    for m, per in an["per_arm"].items():
        for a in arms:
            v = per[a]
            if a == base:
                L.append(f"| {an['metrics'][m]} | {a} | {v['per_seed']} | {v['mean']} ({v['sd']}) | | |")
            else:
                d = an["minus_baseline"][a][m]
                L.append(f"| {an['metrics'][m]} | {a} | {v['per_seed']} | {v['mean']} ({v['sd']}) | {d['mean']} [{d['ci95'][0]}, {d['ci95'][1]}] | "
                         f"{d['signs']['positive']}/{d['signs']['zero']}/{d['signs']['negative']} |")
    L += ["", "## Guard flags (descriptive, not criteria)", "", "| arm | flags |", "|---|---|"] + [f"| {a} | {f} |" for a, f in an["guard_flags"].items()]
    L += ["", f"Frozen model on this evaluation: `{an['frozen_model']}`", "", "## Training", "| arm | realised d=1 % (all) per seed | final loss per seed |", "|---|---|---|"]
    L += [f"| {a} | {v['realised_d1_pct_all']} | {v['loss_last10']} |" for a, v in an["training"].items()]
    sr = an.get("selection_report")
    if sr:
        ref = "sift_d030"
        L += ["", "## What each arm selected (d=1 rate and overlap with sift_d030)", "",
              "| arm | d=1 % all | d=1 % count_cs | d=1 % exists_cs | identical to sift_d030 (share of all) | arm's d=1 examples also in sift_d030 |", "|---|---|---|---|---|---|"]
        for a, v in sr["arms"].items():
            o = v["overlap_with_" + ref]
            L.append(f"| {a} | {v['d1_pct_all_mean']} | {v['d1_pct_by_template_mean'].get('count_cs')} | {v['d1_pct_by_template_mean'].get('exists_cs')} | "
                     f"{o['identical_share_of_all_mean']} | {o['identical_share_of_arm_d1_mean']} |")
        L += ["", "Reading: the share of the arm's d=1 examples that are also in sift_d030 shows whether loss_hard_mining or diversity recover SIFT's d=1 examples; "
              "d0_only shows the overlap that the shared base and the common label and bucket slots give on their own."]
    r = an.get("repeatability_vs_stage6c")
    if r:
        L += ["", "## Repeatability", f"Seeds 0-4 of sift_d030, matched_random and sift_d100 are the same training sets as Stage 6b/6c (the build asserts it). Scored again here: mean absolute "
              f"difference {r['mean_abs_difference']} points over {r['n_values']} values ({r['n_identical']} identical)."]
    L += ["", "## Caveats"] + [f"- {c}" for c in an["caveats"]]
    return "\n".join(L) + "\n"
