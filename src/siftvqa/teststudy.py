"""TEST STUDY analysis (PROTOCOL.md version 4.1). Pure Python; reads per-run result files only.
Primary: sa_d030 minus matched_random on held-out conflict accuracy of compare_cs, paired by seed. Success rule fixed in version 4:
mean difference >= margin AND the 95% t interval (df k-1) excludes 0 AND the seen guard AND the non-conflict yes guard."""
from statistics import mean

from .followup import sign_counts
from .heldout import METRICS, analyse_heldout, summary_md as _summary
from .variance import compare

BANNER = "TEST STUDY - PROTOCOL v4.1/4.2 - RESULTS (read with the success rule in PROTOCOL.md)"
PRIMARY_ARM = "sa_d030"


def success_rule(diffs, cfg):
    p = diffs["primary_heldout_conflict"]
    c = {"primary_mean_at_least_margin": p["mean"] >= cfg["margin_points"], "primary_interval_excludes_zero": p["ci95"][0] > 0,
         "seen_guard_passed": diffs["plain_seen"]["mean"] >= -cfg["seen_guard_points"],
         "non_conflict_yes_guard_passed": diffs["non_conflict_yes"]["mean"] >= -cfg["yes_guard_points"]}
    c["success"] = all(c.values())
    return c


def analyse_test(runs, frozen, cfg):
    """All 16 seeds x 2 arms must be present (analyse_heldout refuses otherwise)."""
    by = {(r["arm"], r["seed"]): r for r in runs}
    n_conf = by[cfg["baseline"], cfg["seeds"][0]]["held_out_conflict"]["n_conflict"]
    an = analyse_heldout(runs, frozen, cfg, n_conf / cfg["n_test_scenes"], n_test_scenes=cfg["n_test_scenes"])
    an["BANNER"] = BANNER
    an["primary_paired"] = {a: {**b, "mdd_points": {k.replace("dev_n=", "realised_conflict_n=").replace(" (what-if rate, ASSUMED)", ""): v
                                                    for k, v in b["mdd_points"].items()}} for a, b in an["primary_paired"].items()}
    an["success_rule"] = {a: success_rule(an["minus_baseline"][a], cfg) for a in an["minus_baseline"]}
    an.pop("reading_rule", None)
    an["primary_arm"] = PRIMARY_ARM
    an["n_conflict_items_test"] = n_conf
    an["caveats"] = [f"{len(cfg['seeds'])} seeds per arm, 2 arms; conflict items are all intended 'no': a bias toward 'no' would look like a gain (non-conflict yes guard)",
                     "the dose was chosen on dev (Stage 6b) with seeds 0-4; this study uses fresh seeds 5-20, but all seeds draw on one dev pool, so their d=1 examples overlap (see the manifest and PROTOCOL v4.2)",
                     "the dev check (Stage 6c) did not meet its own reading rule; this study is the pre-registered test of the transfer",
                     "items on one scene are not independent (one compare_cs question per scene)"]
    return an


def summary_md(an):
    md = _summary({**an, "reading_rule": {}})
    md = md.replace("# Stage 6c: dev check of option (a), held-out conflict accuracy", "# TEST STUDY (PROTOCOL v4.1/4.2): held-out conflict accuracy on compare_cs, sa_d030 vs matched_random")
    md = md.replace("(PRIMARY under option a)", "(PRIMARY)")
    head, _, rest = md.partition("## Dev reading rule")
    body = rest.split("Frozen model on this evaluation", 1)[1]
    L = [head.rstrip(), "", "## Success rule (PROTOCOL v4, unchanged in v4.1)",
         "| arm | mean >= 3 | interval excludes 0 | seen guard | non-conflict yes guard | SUCCESS |", "|---|---|---|---|---|---|"]
    L += [f"| {a} | {r['primary_mean_at_least_margin']} | {r['primary_interval_excludes_zero']} | {r['seen_guard_passed']} | "
          f"{r['non_conflict_yes_guard_passed']} | **{r['success']}** |" for a, r in an["success_rule"].items()]
    L += ["", f"Realised conflict items on the test: {an['n_conflict_items_test']}.", "", "Frozen model on this evaluation" + body]
    return "\n".join(L)
