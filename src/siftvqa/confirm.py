"""PROTOCOL v6 / 6.1 / 6.2 analysis (confirmatory test study). Pure Python; reads per-run result files only. Written and committed before any Stage 9 run.
Primary: conflict accuracy on the trained templates (count_cs + exists_cs), sift_d030 minus loss_hard_mining, paired by seed.
Success only if ALL hold: mean >= margin; 95% t interval excludes 0; seen guard; trained-template non-conflict guard (version 6.1: margin 1.0).
Pre-declared reference (does not gate success): the result is called practically meaningful only if it succeeds and the CI lower bound is >= 2.0."""
from math import sqrt
from statistics import mean, stdev

from .followup import sign_counts
from .variance import T975, compare, discordance

BANNER = "TEST STUDY - PROTOCOL v6 - RESULTS (read with the success rule in PROTOCOL.md)"
T80 = {15: 0.866, 23: 0.858}
PRIMARY = "trained_conflict_all"
METRICS = {"trained_conflict_all": "conflict accuracy, trained templates (count_cs + exists_cs) (PRIMARY)",
           "trained_conflict_count_cs": "conflict accuracy, count_cs", "trained_conflict_exists_cs": "conflict accuracy, exists_cs",
           "trained_consistent": "non-conflict accuracy, trained templates (guard)", "plain_seen": "plain accuracy, seen templates (guard)",
           "cx_conflict": "held-out compare_cx conflict accuracy (secondary 2, exploratory)",
           "cx_non_conflict_yes": "compare_cx non-conflict, intended yes", "cx_non_conflict_no": "compare_cx non-conflict, intended no"}


def metrics_of(run, held):
    c, h = run["conflict"], run["held_out"][held]
    return {"trained_conflict_all": c["all_with_a_shortcut"]["conflict_pct"], "trained_conflict_count_cs": c["by_template"]["count_cs"]["conflict_pct"],
            "trained_conflict_exists_cs": c["by_template"]["exists_cs"]["conflict_pct"], "trained_consistent": c["all_with_a_shortcut"]["consistent_pct"],
            "plain_seen": run["plain"]["seen_pct"], "cx_conflict": h["conflict_pct"], "cx_non_conflict_yes": h["non_conflict_yes"]["pct"],
            "cx_non_conflict_no": h["non_conflict_no"]["pct"]}


def success_rule(diffs, cfg):
    p = diffs[PRIMARY]
    c = {"primary_mean_at_least_margin": p["mean"] >= cfg["margin_points"], "primary_interval_excludes_zero": p["ci95"][0] > 0,
         "seen_guard_passed": diffs["plain_seen"]["mean"] >= -cfg["seen_guard_points"],
         "non_conflict_guard_passed": diffs["trained_consistent"]["mean"] >= -cfg["consistent_guard_points"]}
    c["success"] = all(c.values())
    return c


def practical(diffs, cfg, success):
    """The 2.0-point reference of version 6.1: effect and interval against it. Never changes `success`."""
    p, ref = diffs[PRIMARY], cfg["practical_reference_points"]
    return {"reference_points": ref, "mean_minus_reference": round(p["mean"] - ref, 3),
            "ci95_minus_reference": [round(x - ref, 3) for x in p["ci95"]], "ci_lower_at_least_reference": p["ci95"][0] >= ref,
            "practically_meaningful": bool(success and p["ci95"][0] >= ref)}


def item_report(a_runs, b_runs):
    """Item-level paired report on the trained-template conflict items, averaged over seeds: share on which the arms differ, and each direction."""
    psi, a_only, b_only = [], [], []
    for a, b in zip(a_runs, b_runs):
        x, y = a["trained_conflict_items"], b["trained_conflict_items"]
        psi.append(discordance(x, y))
        a_only.append(sum(x[q] > y[q] for q in x) / len(x))
        b_only.append(sum(y[q] > x[q] for q in x) / len(x))
    return {"n_items": len(a_runs[0]["trained_conflict_items"]), "discordant_share_mean": round(mean(psi), 4),
            "first_only_correct_share_mean": round(mean(a_only), 4), "second_only_correct_share_mean": round(mean(b_only), 4)}


def validate(runs, frozen, cfg):
    """Version 6.2: everything or nothing. Raises unless every arm x seed run AND the frozen run are present exactly once, complete, from one
    commit and one fingerprint, scored on the same items (and, for a real run, from a clean tree)."""
    want = {(a, s) for a in cfg["arms"] for s in cfg["seeds"]}
    got = [(r["arm"], r["seed"]) for r in runs]
    problems = []
    if want - set(got):
        problems.append(f"{len(want - set(got))} runs missing, e.g. {sorted(want - set(got))[:3]}")
    if set(got) - want:
        problems.append(f"unexpected runs: {sorted(set(got) - want)[:3]}")
    if len(got) != len(set(got)):
        problems.append("duplicated runs")
    if not frozen or frozen.get("arm") != "frozen":
        problems.append("the frozen run is missing")
    recs = runs + ([frozen] if frozen else [])
    for key, label in (("git_commit", "commit"), ("fingerprint", "fingerprint"), ("dry_run", "dry-run setting"), ("n_eval_items", "evaluation item count")):
        values = {r.get(key) for r in recs}
        if len(values) > 1 or None in values:
            problems.append(f"not one {label}: {sorted(map(str, values))[:4]}")
    if any(not r.get("complete") for r in recs):
        problems.append("incomplete run record")
    if any(r.get("git_dirty") and not r.get("dry_run") for r in recs):
        problems.append("a real run came from a modified tree")
    if len({tuple(sorted(r.get("trained_conflict_items", {}))) for r in recs}) > 1 or any(not r.get("trained_conflict_items") for r in recs):
        problems.append("runs were not scored on the same trained-template conflict items")
    if problems:
        raise ValueError("refusing to merge or report: " + "; ".join(problems))


def analyse(runs, frozen, cfg):
    arms, seeds, held = cfg["arms"], cfg["seeds"], cfg["held_out_template"]
    validate(runs, frozen, cfg)
    by = {(r["arm"], r["seed"]): r for r in runs}
    values = {m: {a: [metrics_of(by[a, s], held)[m] for s in seeds] for a in arms} for m in METRICS}
    out = {"BANNER": BANNER, "arms": arms, "seeds": seeds, "metrics": METRICS, "n_conflict_items_trained": len(runs[0]["trained_conflict_items"]),
           "per_arm": {m: {a: {"per_seed": v, "mean": round(mean(v), 3), "sd": round(stdev(v), 3)} for a, v in values[m].items()} for m in METRICS}}
    a = cfg["primary_arm"]
    for key, base in (("primary", cfg["primary_baseline"]), ("replication", cfg["replication_baseline"])):
        d = {m: compare(values[m][a], values[m][base])["difference_a_minus_b"] for m in METRICS}
        for v in d.values():
            v["signs"] = sign_counts(v["per_seed"])
        k = len(seeds)
        out[key] = {"comparison": f"{a} minus {base}", "differences": d,
                    "mdd_observed_points": round((T975[k - 1] + T80.get(k - 1, 0.866)) * d[PRIMARY]["sd"] / sqrt(k), 3),
                    "items": item_report([by[a, s] for s in seeds], [by[base, s] for s in seeds])}
    out["success_rule"] = success_rule(out["primary"]["differences"], cfg)
    out["practical_reference"] = practical(out["primary"]["differences"], cfg, out["success_rule"]["success"])
    out["frozen_model"] = metrics_of(frozen, held)
    out["git_commit"], out["fingerprint"], out["n_runs"] = runs[0]["git_commit"], runs[0]["fingerprint"], len(runs)
    out["caveats"] = [f"{len(seeds)} seeds; planning sd came from 5 dev seeds; item noise does not shrink with more seeds",
                      "compare_cx conflict items are all intended 'no': a bias toward 'no' would look like a gain (read it with non-conflict yes)",
                      "items on one scene are not independent", "the secondaries carry no pass/fail and no multiplicity claim"]
    return out


def summary_md(an):
    L = ["# TEST STUDY (PROTOCOL v6)", "", f"**{an['BANNER']}**", "",
         f"{an['n_runs']} runs and the frozen run, commit `{an['git_commit'][:7]}`, fingerprint `{an['fingerprint']}`. Seeds {an['seeds']}; {an['n_conflict_items_trained']} trained-template conflict items; accuracy points.", "",
         "## Success rule (primary)", "", "| condition | met |", "|---|---|"]
    L += [f"| {k} | {v} |" for k, v in an["success_rule"].items()]
    r = an["practical_reference"]
    L += ["", f"## Reference of {r['reference_points']} points (pre-declared; does not gate success)", "",
          f"Effect minus reference: {r['mean_minus_reference']}; CI minus reference: [{r['ci95_minus_reference'][0]}, {r['ci95_minus_reference'][1]}]. "
          f"Practically meaningful (success and CI lower bound >= {r['reference_points']}): **{r['practically_meaningful']}**."]
    for key, title in (("primary", "Primary comparison"), ("replication", "Secondary 1: replication (descriptive)")):
        c = an[key]
        L += ["", f"## {title}: {c['comparison']}", "", "| metric | mean [95% CI] | paired sd | signs +/0/- |", "|---|---|---|---|"]
        L += [f"| {an['metrics'][m]} | {d['mean']} [{d['ci95'][0]}, {d['ci95'][1]}] | {d['sd']} | {d['signs']['positive']}/{d['signs']['zero']}/{d['signs']['negative']} |"
              for m, d in c["differences"].items()]
        L += ["", f"MDD from the observed paired sd: {c['mdd_observed_points']} points. Items: {c['items']}"]
    L += ["", "## Per arm", "", "| metric | arm | mean (sd) | per seed |", "|---|---|---|---|"]
    L += [f"| {an['metrics'][m]} | {a} | {v['mean']} ({v['sd']}) | {v['per_seed']} |" for m, per in an["per_arm"].items() for a, v in per.items()]
    L += ["", f"Frozen model: `{an['frozen_model']}`", "", "## Caveats"] + [f"- {c}" for c in an["caveats"]]
    return "\n".join(L) + "\n"
