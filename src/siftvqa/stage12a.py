"""Stage 12A analysis (PROTOCOL.md "Stage 12" and its clarifications). Pure Python: no model, no numpy, no scipy.

Inputs are plain dicts:
  rows      the question rows of one split (siftvqa.stage12data.question_rows)
  logps     {key: {answer: log-prob}} of one model: every row's qid, every edited scene id, and "blank::<question>"
  edits     the edit records of stage12_test
The margin of a yes/no item is m = log p(yes) - log p(no); "yes" is predicted when m > 0, and when calibrated, when
m_cal = m(I, q) - lambda * m(I_grey, q) - tau > 0."""
import bisect
import hashlib
import json
import math
import random
import re
from collections import Counter

from .diagnostics import auc
from .stage12data import BANNER, CASES
from .templates import WORDINGS

BARE = "bare::"                                     # key prefix of SmolVLM2's secondary bare-digit count scores
MORE_MEANING = ("w_more", "w_scope", "w_order")     # wordings whose answer is c1 > c2: the only ones AUC_tie / AUC_lt are defined for


# ------------------------------------------------------------------ statistics
def wilson(k, n, z=1.959963984540054):
    """95% Wilson score interval of k / n, as proportions."""
    if not n:
        return None
    p, z2 = k / n, z * z
    mid = (p + z2 / (2 * n)) / (1 + z2 / n)
    half = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / (1 + z2 / n)
    return [max(0.0, mid - half), min(1.0, mid + half)]


def fisher_exact(a, b, c, d):
    """Two-sided Fisher exact p of the table [[a, b], [c, d]]: the sum of all tables with the same margins that are no more likely."""
    r1, r2, c1 = a + b, c + d, a + c
    n = r1 + r2
    if not n:
        return 1.0
    total = math.comb(n, c1)
    prob = lambda x: math.comb(r1, x) * math.comb(r2, c1 - x)
    seen = prob(a)
    return min(1.0, sum(p for p in (prob(x) for x in range(max(0, c1 - r2), min(r1, c1) + 1)) if p <= seen) / total)


def mcnemar_exact(n01, n10):
    """Two-sided exact McNemar p from the two discordant counts."""
    n = n01 + n10
    if not n:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(n01, n10) + 1)) / 2 ** n)


def cmh(strata):
    """Cochran-Mantel-Haenszel test without continuity correction over 2x2 strata {name: (a, b, c, d)}, rows = flagged / unflagged,
    columns = error / right. Strata with an empty margin (no flagged, no unflagged, or no error variation) are skipped and listed."""
    used, skipped = [], {}
    for name, (a, b, c, d) in strata.items():
        why = ("no flagged" if a + b == 0 else "no unflagged" if c + d == 0 else
               "no error variation" if a + c == 0 or b + d == 0 else None)
        if why:
            skipped[name] = why
        else:
            used.append((a, b, c, d))
    if not used:
        return {"p": 1.0, "chi2": None, "or_mh": None, "direction": False, "n_strata": 0, "skipped": skipped}
    diff = var = num = den = 0.0
    for a, b, c, d in used:
        n = a + b + c + d
        diff += a - (a + b) * (a + c) / n
        var += (a + b) * (c + d) * (a + c) * (b + d) / (n * n * (n - 1))
        num += a * d / n
        den += b * c / n
    chi2 = diff * diff / var
    return {"p": math.erfc(math.sqrt(chi2 / 2)), "chi2": chi2, "or_mh": (num / den) if den else ("inf" if num else None),
            "direction": num > den, "n_strata": len(used), "skipped": skipped}


def holm(pvalues):
    """{name: p} -> {name: Holm-adjusted p}."""
    out, running = {}, 0.0
    for i, (name, p) in enumerate(sorted(pvalues.items(), key=lambda kv: kv[1])):
        running = max(running, min(1.0, (len(pvalues) - i) * p))
        out[name] = running
    return out


def _percentile(sorted_values, q):
    x = q * (len(sorted_values) - 1)
    lo = math.floor(x)
    hi = min(lo + 1, len(sorted_values) - 1)
    return sorted_values[lo] + (x - lo) * (sorted_values[hi] - sorted_values[lo])


def paired_bootstrap(a, b, draws, seed):
    """Difference mean(a) - mean(b) of paired 0/1 outcomes, percentile 95% interval over resampled units."""
    d = [x - y for x, y in zip(a, b)]
    rng, n = random.Random(seed), len(d)
    boot = sorted(sum(rng.choices(d, k=n)) / n for _ in range(draws))
    return {"diff": sum(d) / n, "ci": [_percentile(boot, 0.025), _percentile(boot, 0.975)]}


def worst_case_bootstrap(a_by_case, b_by_case, draws, seed):
    """Difference in worst-case accuracy (arm a minus arm b); scenes are resampled WITHIN each case, arms paired.
    p = min(1, 2 * (min(#(diff* <= 0), #(diff* >= 0)) + 1) / (B + 1))."""
    rng = random.Random(seed)
    worst = lambda by_case: min(sum(v) / len(v) for v in by_case.values())
    pairs = {c: list(zip(a_by_case[c], b_by_case[c])) for c in a_by_case}
    boot = []
    for _ in range(draws):
        sample = {c: rng.choices(p, k=len(p)) for c, p in pairs.items()}
        boot.append(worst({c: [x for x, _y in s] for c, s in sample.items()}) - worst({c: [y for _x, y in s] for c, s in sample.items()}))
    boot.sort()
    le, ge = sum(d <= 1e-12 for d in boot), sum(d >= -1e-12 for d in boot)
    return {"diff": worst(a_by_case) - worst(b_by_case), "ci": [_percentile(boot, 0.025), _percentile(boot, 0.975)],
            "p": min(1.0, 2 * (min(le, ge) + 1) / (draws + 1))}


# ------------------------------------------------------------------ margins and calibration
def margin(logp):
    return logp["yes"] - logp["no"]


def blank_key(question):
    return f"blank::{question}"


def tau_grid(cfg):
    n = round((cfg["tau_max"] - cfg["tau_min"]) / cfg["tau_step"])
    return [round(cfg["tau_min"] + i * cfg["tau_step"], 6) for i in range(n + 1)]


def predict_yes(m, m_blank, cal=None):
    return m > 0 if cal is None else m - cal["lambda"] * m_blank - cal["tau"] > 0


def _balanced(yes_sorted, no_sorted, tau):
    """Balanced accuracy of "yes iff x > tau"."""
    return ((len(yes_sorted) - bisect.bisect_right(yes_sorted, tau)) / len(yes_sorted) + bisect.bisect_right(no_sorted, tau) / len(no_sorted)) / 2


def fit_one(triples, cfg):
    """triples: (m, m_blank, truth) of the dev scenes of one model and wording. Highest balanced accuracy; ties: smallest lambda, then
    smallest |tau| (then the lower tau)."""
    grid, best = tau_grid(cfg), None
    for lam in sorted(cfg["lambdas"]):
        yes = sorted(m - lam * mb for m, mb, t in triples if t == "yes")
        no = sorted(m - lam * mb for m, mb, t in triples if t == "no")
        if not yes or not no:
            raise ValueError("calibration needs both answers on dev")
        for tau in grid:
            key = (-round(_balanced(yes, no, tau), 12), lam, abs(tau), tau)
            if best is None or key < best[0]:
                best = (key, lam, tau, yes, no)
    (neg_ba, *_), lam, tau, yes, no = best
    w = cfg["curve_half_width"]
    curve = [[t, round(_balanced(yes, no, t), 6)] for t in grid if tau - w - 1e-9 <= t <= tau + w + 1e-9]
    flat = sum(abs(_balanced(yes, no, t) + neg_ba) < 1e-12 for t in grid)
    m = [x[0] for x in triples]
    return {"lambda": lam, "tau": tau, "balanced_accuracy": -neg_ba, "n": {"yes": len(yes), "no": len(no)},
            "tau_near_grid_edge": tau - cfg["tau_min"] <= cfg["tau_edge"] + 1e-9 or cfg["tau_max"] - tau <= cfg["tau_edge"] + 1e-9,
            "dev_margin_range": [min(m), max(m)], "dev_blank_margin_range": [min(x[1] for x in triples), max(x[1] for x in triples)],
            "n_grid_taus_at_best": flat, "curve": curve}


def fit_calibration(rows, logps_by_model, cfg):
    """One (lambda, tau) per model and wording, from dev rows only. Refuses any row that is not from the dev split."""
    other = sorted({r["split"] for r in rows} - {"dev"})
    if other:
        raise ValueError(f"calibration must be fitted on dev only; got rows of split {other}")
    out = {}
    for model, logps in logps_by_model.items():
        out[model] = {}
        for w in WORDINGS:
            triples = [(margin(logps[r["qid"]]), margin(logps[blank_key(r["question"])]), r["answer"]) for r in rows if r["kind"] == w]
            out[model][w] = fit_one(triples, cfg)
    return out


def scores_digest(logps):
    return hashlib.sha256(json.dumps(logps, sort_keys=True).encode()).hexdigest()


# ------------------------------------------------------------------ per model
def index_scenes(rows, logps, cal, count_prefix=""):
    """One dict per scene: metadata and, for every wording, the margin, the blank margin, the raw and calibrated prediction and truth."""
    scenes = {}
    for r in rows:
        s = scenes.setdefault(r["scene_id"], {k: r[k] for k in ("scene_id", "case", "sub", "c1", "c2", "n_objects", "flag_drop_color",
                                                                "flag_drop_shape")} | {"w": {}, "count": {}})
        if r["kind"].startswith("count"):
            lp = logps[count_prefix + r["qid"]]
            s["count"][r["kind"]] = int(max(lp, key=lp.get))
            continue
        m, mb = margin(logps[r["qid"]]), margin(logps[blank_key(r["question"])])
        yes = r["answer"] == "yes"
        s["w"][r["kind"]] = {"m": m, "blank": mb, "truth": yes, "raw": predict_yes(m, mb), "cal": predict_yes(m, mb, cal[r["kind"]]),
                             "blind": predict_yes(mb, 0.0)}
    return [scenes[k] for k in sorted(scenes)]


def right(s, wording, mode):
    return int(s["w"][wording][mode] == s["w"][wording]["truth"])


def rate(flags):
    k, n = sum(flags), len(flags)
    return {"n": n, "k": k, "pct": 100 * k / n if n else None, "ci": [100 * x for x in wilson(k, n)] if n else None}


def auc100(pos, neg):
    a = auc(pos, neg)
    return None if a is None else 100 * a


def wording_report(scenes, w, mode):
    """Accuracy per case, per k and by total objects on the original image."""
    acc = lambda keep: rate([right(s, w, mode) for s in scenes if keep(s)])
    by_case = {c: acc(lambda s, c=c: s["case"] == c) for c in CASES}
    worst = min(by_case, key=lambda c: by_case[c]["pct"])
    return {"by_case": by_case, "B1_near": acc(lambda s: s["sub"] == "near"), "B1_far": acc(lambda s: s["sub"] == "far"),
            "B2_by_k": {k: acc(lambda s, k=k: s["sub"] == f"k{k}") for k in (1, 2, 3)},
            "B1_near_by_c2": {k: acc(lambda s, k=k: s["sub"] == "near" and s["c2"] == k) for k in (1, 2, 3)},
            "worst_case": {"case": worst, "pct": by_case[worst]["pct"]},
            "by_total_objects": {n: acc(lambda s, n=n: s["n_objects"] == n) for n in range(3, 9)},
            "B2_6to8_by_k": {k: acc(lambda s, k=k: s["sub"] == f"k{k}" and 6 <= s["n_objects"] <= 8) for k in (1, 3)}}


def auc_report(scenes, w, mode):
    """AUCs (0 to 100) on the margin; mode "cal" uses the calibrated margin."""
    def m(s):
        x = s["w"][w]
        return x["m"] if mode == "raw" else x["m"] - x["lam"] * x["blank"] - x["tau"]

    pick = lambda keep: [m(s) for s in scenes if keep(s)]
    near = pick(lambda s: s["sub"] == "near")
    return {"AUC_tie": auc100(near, pick(lambda s: s["case"] == "B2_eq")), "AUC_lt": auc100(near, pick(lambda s: s["case"] == "B3_lt")),
            "AUC_by_k": {k: auc100(pick(lambda s, k=k: s["sub"] == "near" and s["c2"] == k), pick(lambda s, k=k: s["sub"] == f"k{k}"))
                         for k in (1, 2, 3)}}


def edit_outcomes(scenes, edits, logps, cal, mode):
    """Per test scene, w_more: right on the original, on the relevant and on the irrelevant edit, and whether the irrelevant edit moved the answer."""
    by_scene = {e["scene_id"]: e for e in edits}
    out = []
    for s in scenes:
        e, x = by_scene[s["scene_id"]], s["w"]["w_more"]
        preds = {name: predict_yes(margin(logps[e[name]["scene_id"]]), x["blank"], None if mode == "raw" else cal["w_more"])
                 for name in ("relevant", "irrelevant")}
        orig = right(s, "w_more", mode)
        rel = int(preds["relevant"] == (e["relevant"]["answer"] == "yes"))
        irr = int(preds["irrelevant"] == (e["irrelevant"]["answer"] == "yes"))
        out.append({"case": s["case"], "orig": orig, "rel": rel, "irr": irr, "joint": orig & rel & irr,
                    "invariant_flip": int(preds["irrelevant"] != x[mode]), "relevant": e["relevant"]})
    return out


def edit_report(outcomes):
    landing = {}
    for o in outcomes:
        e = o["relevant"]
        for key in (e["case"], f"{e['case']}:{'multi' if e['kind'] == 'multi' else 'single'}"):
            landing.setdefault(key, []).append(o["rel"])
    return {"joint": rate([o["joint"] for o in outcomes]),
            "invariant_flip": rate([o["invariant_flip"] for o in outcomes]),
            "covariant_flip": rate([o["rel"] for o in outcomes if o["orig"]]),
            "covariant_flip_unconditional": rate([o["orig"] & o["rel"] for o in outcomes]),
            "relevant_by_landing_case": {k: rate(v) for k, v in sorted(landing.items())}}


def count_report(scenes, mode):
    """Count accuracy and self-consistency of the w_more answer with the model's own two counts."""
    ok = lambda s, which: int(s["count"][f"count_{which}"] == s[which])
    both = lambda s: bool(ok(s, "c1") and ok(s, "c2"))
    consistent = lambda s: int(s["w"]["w_more"][mode] == (s["count"]["count_c1"] > s["count"]["count_c2"]))
    groups = {**{c: [s for s in scenes if s["case"] == c] for c in CASES}, **{f"k{k}": [s for s in scenes if s["sub"] == f"k{k}"] for k in (1, 2, 3)}}
    b2_right = [s for s in scenes if s["case"] == "B2_eq" and both(s)]
    k3 = [s for s in scenes if s["sub"] == "k3"]
    return {"count_accuracy": {g: {w: rate([ok(s, w) for s in ss]) for w in ("c1", "c2")} for g, ss in groups.items()},
            "self_consistency": {"all": rate([consistent(s) for s in scenes]),
                                 "both_counts_right": rate([consistent(s) for s in scenes if both(s)]),
                                 "some_count_wrong": rate([consistent(s) for s in scenes if not both(s)])},
            "B2_both_counts_right_w_more": rate([right(s, "w_more", mode) for s in b2_right]),
            "B2_k3_with_a_wrong_count": rate([int(not both(s)) for s in k3])}


def yes_both(scenes, mode):
    return {c: rate([int(s["w"]["w_more"][mode] and s["w"]["w_fewer"][mode]) for s in scenes if s["case"] == c]) for c in CASES}


def disagreement(scenes, a, b, mode):
    return {c: rate([int(s["w"][a][mode] != s["w"][b][mode]) for s in scenes if s["case"] == c]) for c in CASES}


# ------------------------------------------------------------------ attribution (RQ2)
def attribution(scenes, mode):
    """Five named rules; see PROTOCOL.md. Errors are those of w_more on the original image."""
    err = lambda s: 1 - right(s, "w_more", mode)
    table = lambda cases: (lambda xs: (sum(xs), len(xs) - sum(xs)))([err(s) for s in scenes if s["case"] in cases])
    pct = lambda t: 100 * t[0] / (t[0] + t[1])
    out = {}
    for name, first, second in (("ties_mean_yes", ("B2_eq",), ("B5_zero",)), ("more_or_equal", ("B5_zero",), ("B4_lt0",)),
                                ("existence", ("B3_lt",), ("B4_lt0", "B5_zero"))):
        a, b = table(first), table(second)
        out[name] = {"err_pct": [pct(a), pct(b)], "compare": [list(first), list(second)], "p": fisher_exact(*a, *b),
                     "direction": pct(a) > pct(b)}
    for rule in ("drop_color", "drop_shape"):
        def cells(keep):
            c = Counter((bool(s[f"flag_{rule}"]), err(s)) for s in scenes if keep(s))
            return (c[True, 1], c[True, 0], c[False, 1], c[False, 0])

        strata = {f"{case}:{n}": cells(lambda s, case=case, n=n: s["case"] == case and s["n_objects"] == n)
                  for case, n in sorted({(s["case"], s["n_objects"]) for s in scenes})}
        per_case = {}
        for case in CASES:
            a, b, c, d = cells(lambda s, case=case: s["case"] == case)
            per_case[case] = {"table": [a, b, c, d], "fisher_p": fisher_exact(a, b, c, d) if a + b and c + d else None}
        out[rule] = {**cmh(strata), "per_case": per_case}
    adjusted = holm({k: v["p"] for k, v in out.items()})
    for k, v in out.items():
        v["p_holm"] = adjusted[k]
        v["supported"] = bool(v["direction"] and adjusted[k] < 0.05)
    return out


# ------------------------------------------------------------------ outcomes
SAME_BA_MIN = 70.0                                  # amendment 2026-12-30: kept here, not in the config, so session 1 stays valid


def outcome(v, same_ba_min=SAME_BA_MIN):
    """PROTOCOL.md Stage 12A table, checked in order. v: percentages (and AUC_tie) of one model. The `w_same` clauses of H2 and H3 can be
    met only if the model's calibrated `w_same` balanced accuracy (v["same_ba"]) is at least same_ba_min; 0 gives the original rule."""
    cal, raw = v["cal"], v["raw"]
    notes = []
    same_counts = v["same_ba"] >= same_ba_min - 1e-9
    if raw["B2"] >= 80 and raw["B1_near"] >= 80:
        return "H0", notes
    if cal["B2"] <= 65 and cal["B3"] <= 65 and cal["B4"] >= 80:
        return "H1", notes
    if cal["B3"] >= 80 and cal["B2"] <= 65 and (v["yesboth_B2"] - v["yesboth_B3"] >= 20 or (same_counts and v["same_B2"] >= 80)):
        if cal["B2_k1"] >= 80 and cal["B2_k3"] <= 50:
            notes.append("also a counting limit: calibrated B2 at k=1 >= 80 and at k=3 <= 50")
        return "H2", notes
    if cal["B2"] <= 65 and cal["B2_k1"] >= 80 and cal["B2_k3"] <= 50 and same_counts and v["same_B2_k1"] - v["same_B2_k3"] >= 20:
        return "H3", notes
    if (raw["B2"] <= 65 and v["auc_tie"] >= 90.0 and cal["B2"] >= 70 and cal["B2"] - raw["B2"] >= 15
            and cal["B1_near"] - raw["B1_near"] >= -5):
        return "H4", notes
    return "H5", notes


def balanced_accuracy(scenes, w, mode):
    """Mean of the accuracy on the true-"yes" scenes and on the true-"no" scenes of one wording, per cent."""
    side = lambda truth: [right(s, w, mode) for s in scenes if s["w"][w]["truth"] is truth]
    return 50 * sum(sum(x) / len(x) for x in (side(True), side(False)))


def outcome_inputs(report):
    """The numbers the outcome table reads, from one model's report."""
    def side(mode):
        r = report["wordings"]["w_more"][mode]
        return {"B1_near": r["B1_near"]["pct"], "B2": r["by_case"]["B2_eq"]["pct"], "B3": r["by_case"]["B3_lt"]["pct"],
                "B4": r["by_case"]["B4_lt0"]["pct"], "B2_k1": r["B2_by_k"][1]["pct"], "B2_k3": r["B2_by_k"][3]["pct"]}

    same = report["wordings"]["w_same"]["cal"]
    yb = report["yes_both"]["cal"]
    return {"raw": side("raw"), "cal": side("cal"), "auc_tie": report["wordings"]["w_more"]["auc"]["raw"]["AUC_tie"],
            "yesboth_B2": yb["B2_eq"]["pct"], "yesboth_B3": yb["B3_lt"]["pct"], "same_B2": same["by_case"]["B2_eq"]["pct"],
            "same_B2_k1": same["B2_by_k"][1]["pct"], "same_B2_k3": same["B2_by_k"][3]["pct"], "same_ba": report["same_balanced_accuracy"]}


def model_report(rows, logps, edits, cal, draws, seed):
    """Every Stage 12A measure of one model on stage12_test. cal: {wording: {lambda, tau}}."""
    scenes = index_scenes(rows, logps, cal)
    for s in scenes:
        for w, x in s["w"].items():
            x["lam"], x["tau"] = cal[w]["lambda"], cal[w]["tau"]
    rep = {"wordings": {}, "n_scenes": len(scenes)}
    for w in WORDINGS:
        rep["wordings"][w] = {mode: wording_report(scenes, w, mode) for mode in ("raw", "cal")}
        rep["wordings"][w]["blind"] = {c: rate([right(s, w, "blind") for s in scenes if s["case"] == c]) for c in CASES}
        if w in MORE_MEANING:
            rep["wordings"][w]["auc"] = {mode: auc_report(scenes, w, mode) for mode in ("raw", "cal")}
    outs = {mode: edit_outcomes(scenes, edits, logps, cal, mode) for mode in ("raw", "cal")}
    rep["edits"] = {mode: edit_report(o) for mode, o in outs.items()}
    rep["counts"] = {mode: count_report(scenes, mode) for mode in ("raw", "cal")}
    if any(k.startswith(BARE) for k in logps):      # secondary only: nothing below, and no outcome or pass rule, reads it
        bare = index_scenes(rows, logps, cal, count_prefix=BARE)
        rep["counts_bare_digit"] = {mode: count_report(bare, mode) for mode in ("raw", "cal")}
    rep["yes_both"] = {mode: yes_both(scenes, mode) for mode in ("raw", "cal")}
    rep["order_check"] = {mode: disagreement(scenes, "w_order", "w_more", mode) for mode in ("raw", "cal")}
    rep["order_limitation_cases"] = [c for c in CASES if rep["order_check"]["raw"][c]["pct"] >= 15]
    rep["scope_check"] = {mode: {c: rep["wordings"]["w_scope"][mode]["by_case"][c]["pct"] - rep["wordings"]["w_more"][mode]["by_case"][c]["pct"]
                                 for c in CASES} for mode in ("raw", "cal")}
    rep["scope_limitation"] = any(abs(rep["scope_check"]["raw"][c]) >= 10 for c in ("B2_eq", "B3_lt"))
    wrong = [1 / (1 + math.exp(-abs(s["w"]["w_more"]["m"]))) for s in scenes if not right(s, "w_more", "raw")]
    rep["mean_confidence_on_wrong_raw"] = sum(wrong) / len(wrong) if wrong else None
    rep["attribution"] = {mode: attribution(scenes, mode) for mode in ("cal", "raw")}

    # calibrated against raw
    joint = {m: [o["joint"] for o in outs[m]] for m in outs}
    by_case = {m: {c: [right(s, "w_more", m) for s in scenes if s["case"] == c] for c in CASES} for m in ("raw", "cal")}
    disc = lambda a, b: mcnemar_exact(sum(x and not y for x, y in zip(a, b)), sum(y and not x for x, y in zip(a, b)))
    rep["calibrated_vs_raw"] = {
        "joint": {**paired_bootstrap(joint["cal"], joint["raw"], draws, seed), "p": disc(joint["cal"], joint["raw"])},
        "B2_accuracy": {**paired_bootstrap(by_case["cal"]["B2_eq"], by_case["raw"]["B2_eq"], draws, seed),
                        "p": disc(by_case["cal"]["B2_eq"], by_case["raw"]["B2_eq"])},
        "worst_case": worst_case_bootstrap(by_case["cal"], by_case["raw"], draws, seed)}
    rep["same_balanced_accuracy"] = balanced_accuracy(scenes, "w_same", "cal")
    values = outcome_inputs(rep)
    code, notes = outcome(values)
    rep["outcome"] = {"code": code, "notes": notes, "inputs": values}
    code, notes = outcome(values, same_ba_min=0)    # as written before the amendment; reported beside, decides nothing
    rep["outcome_original"] = {"code": code, "notes": notes}
    return rep


def pass_rules(models):
    """Adds Holm over the four primary tests and returns the two pass rules."""
    raw_p = {f"{m}:{k}": models[m]["calibrated_vs_raw"][k]["p"] for m in models for k in ("joint", "worst_case")}
    adjusted = holm(raw_p)
    out = {"p_holm": adjusted, "headroom": {}, "calibration_helps": {}}
    for name, rep in models.items():
        cvr = rep["calibrated_vs_raw"]
        out["headroom"][name] = bool(rep["edits"]["raw"]["joint"]["pct"] <= 80 or rep["wordings"]["w_more"]["raw"]["worst_case"]["pct"] <= 70)
        gain = lambda key, floor: bool(100 * cvr[key]["diff"] >= floor - 1e-9 and cvr[key]["ci"][0] > 0 and adjusted[f"{name}:{key}"] < 0.05)
        flip_up = rep["edits"]["cal"]["invariant_flip"]["pct"] - rep["edits"]["raw"]["invariant_flip"]["pct"]
        out["calibration_helps"][name] = {"by_joint": gain("joint", 3.0), "by_worst_case": gain("worst_case", 5.0), "invariant_flip_up": flip_up,
                                          "passes": bool((gain("joint", 3.0) or gain("worst_case", 5.0)) and flip_up <= 1.5 + 1e-9)}
    out["headroom_passes"] = any(out["headroom"].values())
    return out


def decision(outcomes, raw_joint):
    """PROTOCOL.md "Decision after 12A". outcomes: {model: H code}; raw_joint: {model: per cent}."""
    codes = list(outcomes.values())
    if all(c == "H4" for c in codes):
        return "H4 on both models: the story becomes calibration and threshold drift; Stage 12B still runs."
    if any(c in ("H1", "H2", "H3", "H5") for c in codes):
        return "H1, H2, H3 or H5 on at least one model: Stage 12B runs."
    if all(c == "H0" for c in codes):
        if all(v > 80 for v in raw_joint.values()):
            return "H0 on both models and raw joint score above 80% on both: Stage 12B is not run."
        return "H0 on original images but raw joint score at most 80%: the failure lies in the edits; 12B only after a written amendment."
    return "Not covered by the draft's rules (one model H0, the other H4): the owner decides."


# ------------------------------------------------------------------ count_then_answer
NUMBER_WORDS = {"no": 0, "zero": 0, "none": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8}
_NUM = r"(\d+|" + "|".join(NUMBER_WORDS) + r")"


def parse_yes_no(text, cut_off=False):
    """The last standalone yes or no; None (unparseable) if the output was cut off or has none."""
    found = re.findall(r"\b(yes|no)\b", text, flags=re.IGNORECASE)
    return None if cut_off or not found else found[-1].lower()


def parse_count(text, noun):
    """The count written for a plural noun phrase such as 'red squares', or None. An explicit "red squares: 3" (or =, is, are) is read first,
    then a number directly before the noun on the same line ("3 red squares", "there are no circles")."""
    stem = re.escape(noun[:-1]) + r"s?\b"
    for pat in (rf"\b{stem}[ \t*]*(?::|=|\bis\b|\bare\b)[ \t*]*{_NUM}\b", rf"\b{_NUM}[ \t*]+{stem}"):
        m = re.search(pat, text, flags=re.IGNORECASE)
        if m:
            tok = m.group(1).lower()
            return int(tok) if tok.isdigit() else NUMBER_WORDS[tok]
    return None


def cta_report(outputs, rows):
    """outputs: {scene_id: {"text", "cut_off", "answer", "count_1", "count_2"}} of one model."""
    truth = {r["scene_id"]: r for r in rows if r["kind"] == "w_more"}
    good = {sid: int(o["answer"] == truth[sid]["answer"]) for sid, o in outputs.items()}
    have = lambda key, true: [int(o[key] == truth[sid][true]) for sid, o in outputs.items() if o[key] is not None]
    return {"n": len(outputs), "unparseable": sum(o["answer"] is None for o in outputs.values()),
            "cut_off": sum(bool(o["cut_off"]) for o in outputs.values()),
            "by_case": {c: rate([v for sid, v in good.items() if truth[sid]["case"] == c]) for c in CASES},
            "overall": rate(list(good.values())),
            "written_count_1_accuracy": rate(have("count_1", "c1")), "written_count_2_accuracy": rate(have("count_2", "c2")),
            "per_scene_right": good}


def cta_against_raw(cta, rows, logps):
    """McNemar on the B2 scenes of the subset: count_then_answer against frozen raw."""
    pairs = []
    for r in rows:
        if r["kind"] == "w_more" and r["case"] == "B2_eq" and r["scene_id"] in cta["per_scene_right"]:
            raw = int(("yes" if margin(logps[r["qid"]]) > 0 else "no") == r["answer"])
            pairs.append((cta["per_scene_right"][r["scene_id"]], raw))
    return {"n": len(pairs), "cta_pct": 100 * sum(a for a, _b in pairs) / len(pairs), "raw_pct": 100 * sum(b for _a, b in pairs) / len(pairs),
            "p": mcnemar_exact(sum(a and not b for a, b in pairs), sum(b and not a for a, b in pairs))}


# ------------------------------------------------------------------ report text
LIMITATION = ("Known limitation: the distractor design limits c2 to 2 or 3 in B3 and to 1 to 3 in B4.")


def summary_md(an):
    f = lambda x: "-" if x is None else f"{x:.1f}"
    L = [f"# Stage 12A: frozen five-case diagnostic", "", f"**{BANNER}**", "", LIMITATION, "", f"Decision: {an['decision']}", ""]
    if "decision_original" in an:
        L += [f"Decision under the original H2/H3 rule (reported beside, decides nothing): {an['decision_original']}", ""]
    for name, rep in an["models"].items():
        cal = an["calibration"][name]
        L += [f"## {name}", "", f"Outcome **{rep['outcome']['code']}**. {' '.join(rep['outcome']['notes'])}", "",
              f"Original rule (before the 2026-12-30 amendment): {rep['outcome_original']['code']}. "
              f"{' '.join(rep['outcome_original']['notes'])} Calibrated `w_same` balanced accuracy {f(rep['same_balanced_accuracy'])}% "
              f"(the `w_same` clauses of H2 and H3 count from {SAME_BA_MIN:g}%).", "",
              "Calibration (dev): " + "; ".join(f"{w} λ={c['lambda']}, τ={c['tau']}" + (" (NEAR GRID EDGE)" if c["tau_near_grid_edge"] else "")
                                               for w, c in cal.items()), "",
              "| Wording | Mode | " + " | ".join(CASES) + " | B2 k=1 | k=2 | k=3 | worst |", "|" + "---|" * 11]
        for w, x in rep["wordings"].items():
            for mode in ("raw", "cal"):
                r = x[mode]
                L.append(f"| {w} | {mode} | " + " | ".join(f(r["by_case"][c]["pct"]) for c in CASES) + " | "
                         + " | ".join(f(r["B2_by_k"][k]["pct"]) for k in (1, 2, 3)) + f" | {f(r['worst_case']['pct'])} |")
            L.append(f"| {w} | blind | " + " | ".join(f(x["blind"][c]["pct"]) for c in CASES) + " | | | | |")
        L += ["", "| w_more | Joint | Invariant flip | Covariant flip | Unconditional covariant | AUC_tie | AUC_lt |", "|---|---|---|---|---|---|---|"]
        for mode in ("raw", "cal"):
            e, a = rep["edits"][mode], rep["wordings"]["w_more"]["auc"][mode]
            cells = [f"{f(e[k]['pct'])} (n={e[k]['n']})" for k in ("joint", "invariant_flip", "covariant_flip", "covariant_flip_unconditional")]
            L.append(f"| {mode} | " + " | ".join(cells) + f" | {f(a['AUC_tie'])} | {f(a['AUC_lt'])} |")
        L += ["", "Attribution (calibrated decides; raw beside):", "", "| Rule | p (Holm), calibrated | Supported | p (Holm), raw | Supported raw |",
              "|---|---|---|---|---|"]
        for rule, x in rep["attribution"]["cal"].items():
            y = rep["attribution"]["raw"][rule]
            L.append(f"| {rule} | {x['p_holm']:.3g} | {x['supported']} | {y['p_holm']:.3g} | {y['supported']} |")
        for rule in ("drop_color", "drop_shape"):
            skipped = rep["attribution"]["cal"][rule]["skipped"]
            L.append(f"\n{rule}: skipped strata (case:objects): " + (", ".join(f"{k} ({v})" for k, v in skipped.items()) or "none"))
        L += ["", "Counts (accuracy, %):", "", "| Scoring | " + " | ".join(f"{g} c1 / c2" for g in rep["counts"]["cal"]["count_accuracy"])
              + " | Self-consistency (calibrated) |", "|" + "---|" * (len(rep["counts"]["cal"]["count_accuracy"]) + 2)]
        spaced = "after the space (decides)" if "counts_bare_digit" in rep else "digit (decides)"
        for label, key in ((spaced, "counts"), ("bare digit (secondary)", "counts_bare_digit")):
            if key in rep:
                x = rep[key]["cal"]
                L.append(f"| {label} | " + " | ".join(f"{f(v['c1']['pct'])} / {f(v['c2']['pct'])}" for v in x["count_accuracy"].values())
                         + f" | {f(x['self_consistency']['all']['pct'])} |")
        c = an["cta"].get(name)
        if c:
            L += ["", f"count_then_answer (n={c['n']}): accuracy {f(c['overall']['pct'])}; unparseable {c['unparseable']}, "
                      f"of which cut off {c['cut_off']}."]
        L.append("")
    p = an["pass_rules"]
    L += ["## Pass rules", "", f"Headroom: {p['headroom_passes']} ({p['headroom']}).", ""]
    L += [f"Calibration helps, {m}: {v['passes']} (by joint {v['by_joint']}, by worst case {v['by_worst_case']}, invariant flip "
          f"change {v['invariant_flip_up']:+.1f})." for m, v in p["calibration_helps"].items()]
    return "\n".join(L) + "\n"
