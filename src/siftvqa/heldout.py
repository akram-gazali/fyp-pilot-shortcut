"""Stage 6c analysis (DEV / PILOT ONLY, PROTOCOL.md version 4 draft): held-out conflict accuracy as the primary, paired by seed.
Pure Python; reads per-run result files only."""
from statistics import mean, stdev

from .followup import metric_block, sign_counts
from .variance import BANNER, compare, discordance

METRICS = {"primary_heldout_conflict": "held-out conflict accuracy (PRIMARY under option a)",
           "joint_heldout": "joint score, held-out (paired)", "conflict_overall": "conflict accuracy, count and exists (frozen shortcuts)",
           "plain_heldout": "plain accuracy, all held-out questions", "plain_seen": "plain accuracy, seen templates (guard)",
           "non_conflict_yes": "held-out non-conflict items, intended yes", "non_conflict_no": "held-out non-conflict items, intended no"}


def metrics_of(run):
    h = run["held_out_conflict"]
    return {"primary_heldout_conflict": h["conflict_pct"], "joint_heldout": run["joint"]["held_out"]["joint_pct"],
            "conflict_overall": run["conflict"]["all_with_a_shortcut"]["conflict_pct"], "plain_heldout": run["plain"]["held_out_pct"],
            "plain_seen": run["plain"]["seen_pct"], "non_conflict_yes": h["non_conflict_yes"]["pct"], "non_conflict_no": h["non_conflict_no"]["pct"]}


def reading_rule(diffs, cfg):
    """Dev reading rule fixed in PROTOCOL.md version 4: primary difference >= margin with a 95% interval excluding 0, seen guard,
    and the proposed yes-accuracy guard."""
    p = diffs["primary_heldout_conflict"]
    c = {"primary_mean_at_least_margin": p["mean"] >= cfg["margin_points"], "primary_interval_excludes_zero": p["ci95"][0] > 0,
         "seen_guard_passed": diffs["plain_seen"]["mean"] >= -cfg["seen_guard_points"],
         "non_conflict_yes_guard_passed": diffs["non_conflict_yes"]["mean"] >= -cfg["yes_guard_points"]}
    c["supported_on_dev"] = all(c.values())
    return c


def repeatability(runs, prior):
    """Same training as Stage 6b: how far the seen accuracy and the overall conflict accuracy moved on re-evaluation."""
    out = {}
    for (arm, seed), r in sorted(runs.items()):
        p = prior.get((arm, seed))
        if p:
            out[f"{arm}_seed{seed}"] = {
                "plain_seen_difference": round(r["plain"]["seen_pct"] - p["plain"]["seen_pct"], 3),
                "conflict_overall_difference": round(r["conflict"]["all_with_a_shortcut"]["conflict_pct"]
                                                     - p["conflict"]["all_with_a_shortcut"]["conflict_pct"], 3)}
    d = [abs(v["plain_seen_difference"]) for v in out.values()] + [abs(v["conflict_overall_difference"]) for v in out.values()]
    return {"per_run": out, "mean_abs_difference": round(mean(d), 3) if d else None, "n_identical": sum(x == 0 for x in d), "n_values": len(d)}


def analyse_heldout(runs, frozen, cfg, test_items_per_scene, n_test_scenes=500, prior_runs=None):
    arms, seeds, base = cfg["arms"], cfg["seeds"], cfg["baseline"]
    by = {(r["arm"], r["seed"]): r for r in runs}
    missing = [(a, s) for a in arms for s in seeds if (a, s) not in by]
    if missing or len(by) != len(runs) or len(runs) != len(arms) * len(seeds):
        raise ValueError(f"runs missing, duplicated or unexpected; missing: {missing}")
    values = {m: {a: [metrics_of(by[a, s])[m] for s in seeds] for a in arms} for m in METRICS}
    out = {"BANNER": BANNER, "baseline": base, "arms": arms, "seeds": seeds, "config": {x: cfg[x] for x in ("epochs", "batch_size", "lr")},
           "per_arm": {m: {a: {"per_seed": v, "mean": round(mean(v), 3), "sd": round(stdev(v), 3)} for a, v in values[m].items()} for m in METRICS}}
    comps = {a: {m: compare(values[m][a], values[m][base]) for m in METRICS} for a in arms if a != base}
    out["minus_baseline"] = {a: {m: {**c[m]["difference_a_minus_b"], "signs": sign_counts(c[m]["difference_a_minus_b"]["per_seed"])}
                                 for m in METRICS} for a, c in comps.items()}
    n_dev = by[base, seeds[0]]["held_out_conflict"]["n_conflict"]
    n_test = round(n_test_scenes * test_items_per_scene)
    ns = {f"dev_n={n_dev}": n_dev, f"test_n={n_test} (what-if rate, ASSUMED)": n_test}
    out["primary_paired"] = {}
    for a in comps:
        psi = mean(discordance(by[a, s]["held_out_conflict_items"], by[base, s]["held_out_conflict_items"]) for s in seeds)
        out["primary_paired"][a] = metric_block(values["primary_heldout_conflict"][a], values["primary_heldout_conflict"][base], psi, ns,
                                                coverage=test_items_per_scene)
    for a, b in out["primary_paired"].items():
        if b["sd_paired_difference"] == 0 or b["psi_item_discordance"] == 0:
            b["UNRELIABLE"] = "paired sd or item discordance is exactly 0 (e.g. all runs at ceiling): do not size a test from this"
    out["reading_rule"] = {a: reading_rule(out["minus_baseline"][a], cfg) for a in comps}
    out["frozen_model_on_dev"] = metrics_of(frozen) if frozen else None
    out["training"] = {a: {"realised_d1_pct_shortcut_applicable": [by[a, s]["selected_d1"]["shortcut_applicable"]["d1_pct"] for s in seeds],
                           "loss_last10": [by[a, s].get("loss_last10") for s in seeds]} for a in arms}
    out["diagnostics_descriptive"] = {a: {"relevant_edit_auc_yes_vs_no": [by[a, s]["diagnostics"]["relevant_edit"]["auc"] for s in seeds],
                                          "original_auc_yes_vs_no": [by[a, s]["diagnostics"].get("original_auc") for s in seeds],
                                          "conflict_items_correct": [by[a, s]["held_out_conflict"]["conflict_pct"] for s in seeds]} for a in arms}
    out["repeatability_vs_stage6b"] = repeatability(by, prior_runs) if prior_runs else None
    out["test_items_per_scene_used"] = test_items_per_scene
    out["caveats"] = [f"{len(seeds)} seeds per arm: the paired sd has {len(seeds) - 1} df (interval about 0.6x to 2.9x); read intervals",
                      "conflict items are all intended 'no': a bias toward 'no' would look like a gain (see the non-conflict yes guard)",
                      "test items per scene is the what-if rate measured on dev-scene compare_cs questions; the test file was not read",
                      "dev held-out compare_cx has the structure of compare_cs, not its signature; transfer to compare_cs is assumed",
                      "two compare_cx questions per eval scene: items on one scene are not independent"]
    return out


def summary_md(an):
    arms, base = an["arms"], an["baseline"]
    L = ["# Stage 6c: dev check of option (a), held-out conflict accuracy", "", f"**{an['BANNER']}**", "",
         f"{an['config']['epochs']} epoch, lr {an['config']['lr']}, batch {an['config']['batch_size']}; seeds {an['seeds']}; baseline {base}. Accuracy points.", "",
         "| metric | arm | per seed | mean (sd) | minus baseline [95% CI] | signs +/0/- |", "|---|---|---|---|---|---|"]
    for m, per in an["per_arm"].items():
        for a in arms:
            v = per[a]
            if a == base:
                L.append(f"| {METRICS[m]} | {a} | {v['per_seed']} | {v['mean']} ({v['sd']}) | | |")
            else:
                d = an["minus_baseline"][a][m]
                L.append(f"| {METRICS[m]} | {a} | {v['per_seed']} | {v['mean']} ({v['sd']}) | {d['mean']} [{d['ci95'][0]}, {d['ci95'][1]}] | "
                         f"{d['signs']['positive']}/{d['signs']['zero']}/{d['signs']['negative']} |")
    L += ["", "## Paired detectable difference for the primary", "MDD in points (80% power, alpha 0.05); items and test scenes for a 3-point margin. "
          "`paired` uses the sd of same-seed differences; `upper95` its upper 95% bound.", "",
          "| arm | sd paired [95%] | psi | n | k | MDD paired | MDD paired upper95 |", "|---|---|---|---|---|---|---|"]
    for a, b in an["primary_paired"].items():
        for nl, rows in b["mdd_points"].items():
            for k, v in rows.items():
                L.append(f"| {a} | {b['sd_paired_difference']} {b['sd_paired_ci95']} | {b['psi_item_discordance']} | {nl} | {k[2:]} | {v['paired_sd_point']} | {v['paired_sd_upper95']} |")
    L += [f"UNRELIABLE ({a}): {b['UNRELIABLE']}" for a, b in an["primary_paired"].items() if "UNRELIABLE" in b]
    L += ["", "| arm | k | conflict items (test scenes), paired sd | paired sd upper95 |", "|---|---|---|---|"]
    fmt = lambda x: "not reachable" if x["items"] is None else f"{x['items']} ({x['scenes']})"
    for a, b in an["primary_paired"].items():
        for k, v in b["items_for_3_point_margin"].items():
            L.append(f"| {a} | {k[2:]} | {fmt(v['paired_sd_point'])} | {fmt(v['paired_sd_upper95'])} |")
    L += ["", "## Dev reading rule (PROTOCOL.md version 4 draft)", "| arm | mean >= 3 | interval excludes 0 | seen guard | non-conflict yes guard | supported on dev |", "|---|---|---|---|---|---|"]
    L += [f"| {a} | {r['primary_mean_at_least_margin']} | {r['primary_interval_excludes_zero']} | {r['seen_guard_passed']} | {r['non_conflict_yes_guard_passed']} | **{r['supported_on_dev']}** |"
          for a, r in an["reading_rule"].items()]
    L += ["", f"Frozen model on this evaluation: `{an['frozen_model_on_dev']}`", "", "## Training", "| arm | d=1 % per seed | final loss per seed |", "|---|---|---|"]
    L += [f"| {a} | {v['realised_d1_pct_shortcut_applicable']} | {v['loss_last10']} |" for a, v in an["training"].items()]
    L += ["", "## Descriptive: AUC of yes vs no margin", "| arm | relevant edits | originals |", "|---|---|---|"]
    L += [f"| {a} | {v['relevant_edit_auc_yes_vs_no']} | {v['original_auc_yes_vs_no']} |" for a, v in an["diagnostics_descriptive"].items()]
    if an["repeatability_vs_stage6b"]:
        r = an["repeatability_vs_stage6b"]
        L += ["", f"Repeatability against the identical Stage 6b runs (seen accuracy and overall conflict accuracy): mean absolute difference {r['mean_abs_difference']} points; "
              f"{r['n_identical']} of {r['n_values']} values identical."]
    L += ["", "## Caveats"] + [f"- {c}" for c in an["caveats"]]
    return "\n".join(L) + "\n"
