"""Stage 6b follow-up (CPU, DEV / PILOT ONLY): detectable differences from the sd of seed-PAIRED differences, sign counts,
and which shortcut programs apply to the held-out templates. Reads dev files only; no test file, no GPU."""
from math import ceil, comb, sqrt
from statistics import mean, stdev

from . import dsl
from .shortcuts import apply_rule
from .splits import template_signature
from .power import n_with_seed_noise
from .variance import MARGIN, discordance, mdd_points, sd_interval

BANNER = "DEV / PILOT ONLY - NOT RESULTS"


def paired_differences(a, b):
    return [round(x - y, 4) for x, y in zip(a, b)]


def correlation(a, b):
    ma, mb = mean(a), mean(b)
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    den = sqrt(sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b))
    return None if den == 0 else round(num / den, 3)


def sign_counts(diffs):
    """(+, 0, -) counts and the exact two-sided sign-test p (zeros dropped). Descriptive."""
    pos, neg = sum(d > 0 for d in diffs), sum(d < 0 for d in diffs)
    zero = len(diffs) - pos - neg
    n = pos + neg
    p = None if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(pos, neg) + 1)) / 2 ** n)
    return {"positive": pos, "zero": zero, "negative": neg, "sign_test_p": None if p is None else round(p, 4)}


def paired_mdd(n, psi, sd_diff_points, k):
    """Minimum detectable difference (points, 80% power) when the seed noise of the DIFFERENCE is sd_diff_points per
    seed pair: SE^2 = (psi - delta^2)/n + sd_diff^2/k. siftvqa.power uses 2*sigma^2/k for two independent arms, so
    sigma = sd_diff / sqrt(2) reproduces it. None if not reachable."""
    return mdd_points(n, psi, sd_diff_points / sqrt(2), k)


def items_for_margin(psi, sd_diff_points, k, coverage):
    """Paired items (or conflict items) and test scenes for 80% power at the 3-point margin; None if seed noise alone
    prevents it. psi below the margin is raised to it (a 3-point gain needs at least 3% discordant items)."""
    n = n_with_seed_noise(MARGIN, max(psi, MARGIN), sd_diff_points / sqrt(2) / 100, k)
    return {"items": n, "scenes": None if n is None else ceil(n / coverage)}


def metric_block(per_seed_arm, per_seed_base, psi, ns, ks=(5, 8), coverage=None):
    """One arm against the baseline for one metric: paired and independent seed noise, and the MDD for each rule."""
    d = paired_differences(per_seed_arm, per_seed_base)
    df = len(d) - 1
    sd_pair = stdev(d)
    sd_ind = sqrt((stdev(per_seed_arm) ** 2 + stdev(per_seed_base) ** 2) / 2)
    lo, hi = sd_interval(sd_pair, df)
    block = {"per_seed_difference": d, "mean_difference": round(mean(d), 3), "sd_paired_difference": round(sd_pair, 3),
             "sd_paired_ci95": [lo, hi], "sd_independent_pooled": round(sd_ind, 3),
             "equivalent_sigma_if_paired": round(sd_pair / sqrt(2), 3),
             "seed_correlation_arm_vs_baseline": correlation(per_seed_arm, per_seed_base), "psi_item_discordance": round(psi, 4),
             "signs": sign_counts(d), "mdd_points": {}}
    for label, n in ns.items():
        row = {}
        for k in ks:
            row[f"k={k}"] = {"paired_sd_point": paired_mdd(n, psi, sd_pair, k), "paired_sd_upper95": paired_mdd(n, psi, hi, k),
                             "independent_sd_point": mdd_points(n, psi, sd_ind, k)}
        block["mdd_points"][label] = row
    if coverage:
        block["items_for_3_point_margin"] = {f"k={k}": {"paired_sd_point": items_for_margin(psi, sd_pair, k, coverage),
                                                         "paired_sd_upper95": items_for_margin(psi, hi, k, coverage),
                                                         "independent_sd_point": items_for_margin(psi, sd_ind * sqrt(2), k, coverage)}
                                             for k in ks}
    return block


def conflict_discordance(correct_arm, correct_base):
    """Item-level comparison of two runs on the same conflict items. Dicts qid -> 0/1."""
    both = discordance(correct_arm, correct_base)
    gain = sum(correct_arm[q] > correct_base[q] for q in correct_arm)
    loss = sum(correct_arm[q] < correct_base[q] for q in correct_arm)
    return {"psi": round(both, 5), "arm_right_baseline_wrong": gain, "arm_wrong_baseline_right": loss, "n_items": len(correct_arm)}


# ----------------------------------------------------------------------------- which shortcut programs touch which template
def count_terms(p):
    """Count sub-programs of a program."""
    if isinstance(p, dsl.Count):
        return [p]
    if isinstance(p, dsl.GreaterThan):
        return count_terms(p.left) + count_terms(p.right)
    if isinstance(p, dsl.Exists):
        return []
    return []


def has_both_filters(p):
    seen = set()
    while not isinstance(p, dsl.Scene):
        seen.add(type(p).__name__)
        p = p.child
    return {"FilterColor", "FilterShape"} <= seen


def structure(template):
    """Does the template's program contain a colour+shape count (the program the count shortcuts are defined on)?"""
    from .templates import build_program, _candidates
    from .config import ROOT, load_config
    gcfg = load_config(ROOT / "configs" / "generator.yaml")
    prog = build_program(template, _candidates(template, gcfg)[0])
    terms = count_terms(prog) if not isinstance(prog, dsl.Exists) else []
    if isinstance(prog, dsl.Count):
        terms = [prog]
    return {"signature": template_signature(template), "n_count_terms": len(terms),
            "n_terms_with_colour_and_shape": sum(has_both_filters(t.child) for t in terms),
            "contains_count_cs_program": template_signature("count_cs") in template_signature(template)}


def _swap_left(p, rule):
    return dsl.GreaterThan(apply_rule(p.left, rule), p.right)


def hypothetical_conflict(program, scene, executor_answer, rules=("drop_color", "drop_shape")):
    """For a compare program whose LEFT term is a colour+shape count: the answer when a count shortcut is applied to that
    term only, and whether it differs from the intended answer. Not a shortcut of the frozen file: a what-if."""
    from .executor import answer_to_str, execute
    out = {}
    for rule in rules:
        ans = answer_to_str(execute(_swap_left(program, rule), scene))
        out[rule] = {"answer": ans, "differs": int(ans != executor_answer)}
    out["any_differs"] = int(any(v["differs"] for v in out.values()))
    return out


# ----------------------------------------------------------------------------- GPU estimates for the PROTOCOL v4 options
EVAL_ITEMS_PER_TEST_SCENE = 7266 / 500         # Stage 4 count: all templates plus paired edits (reports/stage4_power.json lineage)
SETUP_HOURS_ASSUMED = 0.25


def measured_timing(runs):
    """Mean seconds per training step, per eval item and fixed overhead per run, from the Stage 6b run files."""
    rs = list(runs)
    step = mean(r["train_seconds"] / r["steps"] for r in rs)
    item = mean(r["sec_per_eval_item"] for r in rs)
    over = mean(r["wall_seconds"] - r["train_seconds"] - r["sec_per_eval_item"] * r["n_eval_items"] for r in rs)
    return {"sec_per_step": step, "sec_per_eval_item": item, "overhead_sec": over}


def run_hours(timing, steps, items):
    return (steps * timing["sec_per_step"] + items * timing["sec_per_eval_item"] + timing["overhead_sec"]) / 3600


def option_costs(timing, steps=100):
    """GPU-hours (extrapolated from measured timings; setup ASSUMED) for dev confirmation and for a test study."""
    r = lambda x: round(x, 2)
    dev_trim = 2838                                   # Stage 6b dev items: 2000 originals + 838 held-out edit images
    a_items = 2500 + 2 * 360                          # + 500 new held-out questions and ~360 pairs (ASSUMED from compare_cs coverage)
    out = {"timing": {k: round(v, 4) for k, v in timing.items()}, "setup_hours_assumed": SETUP_HOURS_ASSUMED,
           "per_run_hours": {"dev_6b_eval": r(run_hours(timing, steps, dev_trim)), "dev_option_a_eval": r(run_hours(timing, steps, a_items))}}
    h = out["per_run_hours"]
    out["dev_confirmation_hours"] = {
        "a_matched_random_and_shortcut_aware_8_seeds": r(16 * h["dev_option_a_eval"] + SETUP_HOURS_ASSUMED),
        "a_plus_dose_0.3_8_seeds": r(24 * h["dev_option_a_eval"] + SETUP_HOURS_ASSUMED),
        "b_seeds_5_to_7_matched_random_and_shortcut_aware": r(6 * h["dev_6b_eval"] + SETUP_HOURS_ASSUMED),
        "c_none": 0.0}
    study = {}
    for scenes in (500, 1000, 1600, 2000):
        per = run_hours(timing, steps, EVAL_ITEMS_PER_TEST_SCENE * scenes)
        study[f"{scenes}_scenes"] = {"hours_per_run": r(per), "k8_two_arms_16_runs": r(16 * per + SETUP_HOURS_ASSUMED),
                                     "k8_four_arms_32_runs": r(32 * per + SETUP_HOURS_ASSUMED)}
    out["test_study_hours"] = study
    out["note"] = "extrapolated; training 400 examples x 1 epoch; eval items per test scene from the Stage 4 count; setup ASSUMED"
    return out
