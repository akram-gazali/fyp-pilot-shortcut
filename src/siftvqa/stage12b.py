"""Stage 12B analysis (PROTOCOL.md "Stage 12", amendment 2 and clarifications). Pure Python; the statistics are Stage 12A's.

Per run: the cut-off of w_more is re-fitted on stage12_dev (lambda, tau) with the run's OWN scores and grey-image margins; everything else is
raw. compare_cs joint score = the average of the five per-case joint scores. "B1_near/B2 mean" = (B1_near accuracy + B2 accuracy) / 2.
Scores are percentages. No significance is claimed from 3 seeds."""
from . import stage12a as an
from . import stage12data as s12
from .stage12bdata import ARMS, BANNER
from .vlm_eval import plain_accuracy_report

GATE_KEYS = ("joint", "bm_raw", "bm_cal", "auc_tie", "cc_joint", "fewer_b1", "fewer_b3", "retention")
INCONCLUSIVE = "inconclusive: none of the listed outcomes; no Stage 12D training study follows without a new written amendment"


def case_joint(outcomes):
    """Joint score per case and their unweighted average."""
    by_case = {c: an.rate([o["joint"] for o in outcomes if o["case"] == c]) for c in s12.CASES}
    return {"by_case": by_case, "case_average": sum(v["pct"] for v in by_case.values()) / len(by_case)}


def distractors(scenes):
    """w_more raw error with and without each distractor flag, per case (secondary; not in the gate)."""
    out = {}
    for flag in ("flag_drop_color", "flag_drop_shape"):
        out[flag] = {c: {name: an.rate([1 - an.right(s, "w_more", "raw") for s in scenes if s["case"] == c and bool(s[flag]) is want])
                         for name, want in (("with", True), ("without", False))} for c in s12.CASES[1:]}
    return out


def fit(dev_rows, logps, cfg):
    triples = [(an.margin(logps[r["qid"]]), an.margin(logps[an.blank_key(r["question"])]), r["answer"]) for r in dev_rows if r["kind"] == "w_more"]
    return an.fit_one(triples, cfg)


def run_report(eval_rows, edits, dev_rows, retention_rows, logps, cfg):
    """Every measure of one run. logps holds the eval, edit, dev, retention and grey-image items."""
    fitted = fit(dev_rows, logps, cfg)
    cal = {"w_more": fitted, "w_fewer": {"lambda": 0.0, "tau": 0.0}}
    rep = {"calibration": {k: v for k, v in fitted.items() if k != "curve"}}
    for name in ("compare_cs", "compare_cc"):
        rows = [r for r in eval_rows if r["set"] == name]
        scenes = an.index_scenes(rows, logps, cal)
        for s in scenes:
            for w, x in s["w"].items():
                x["lam"], x["tau"] = cal[w]["lambda"], cal[w]["tau"]
        mine = [e for e in edits if e["set"] == name]
        modes = ("raw", "cal") if name == "compare_cs" else ("raw",)          # compare_cc has no dev set: raw and AUC_tie only
        outs = {m: an.edit_outcomes(scenes, mine, logps, cal, m) for m in modes}
        got = {"w_more": {m: an.wording_report(scenes, "w_more", m) for m in modes}, "w_fewer": an.wording_report(scenes, "w_fewer", "raw"),
               "auc": an.auc_report(scenes, "w_more", "raw"), "edits": {m: an.edit_report(o) for m, o in outs.items()},
               "joint": {m: case_joint(o) for m, o in outs.items()}, "counts": an.count_report(scenes, "raw")}
        if any(k.startswith(an.BARE) for k in logps):
            got["counts_bare_digit"] = an.count_report(an.index_scenes(rows, logps, cal, count_prefix=an.BARE), "raw")
        if name == "compare_cs":
            got["distractors"] = distractors(scenes)
        rep[name] = got
    preds = {r["qid"]: max(logps[r["qid"]], key=logps[r["qid"]].get) for r in retention_rows}
    rep["retention"] = plain_accuracy_report(retention_rows, preds, "compare_cc")
    bare = {r["qid"]: max(logps[an.BARE + r["qid"]], key=logps[an.BARE + r["qid"]].get) for r in retention_rows if an.BARE + r["qid"] in logps}
    if bare:
        rep["retention_bare_counts"] = plain_accuracy_report(retention_rows, {**preds, **bare}, "compare_cc")
    cs = rep["compare_cs"]
    bm = lambda m: (cs["w_more"][m]["B1_near"]["pct"] + cs["w_more"][m]["by_case"]["B2_eq"]["pct"]) / 2
    rep["gate_values"] = {"joint": cs["joint"]["raw"]["case_average"], "bm_raw": bm("raw"), "bm_cal": bm("cal"), "auc_tie": cs["auc"]["AUC_tie"],
                          "cc_joint": rep["compare_cc"]["joint"]["raw"]["case_average"], "fewer_b1": cs["w_fewer"]["by_case"]["B1_gt"]["pct"],
                          "fewer_b3": cs["w_fewer"]["by_case"]["B3_lt"]["pct"], "retention": rep["retention"]["seen_pct"]}
    return rep


def arm_summary(per_seed):
    """{key: {mean, min, max, seeds}} of the gate values over the seeds of one arm."""
    return {k: {"mean": sum(x[k] for x in per_seed) / len(per_seed), "min": min(x[k] for x in per_seed), "max": max(x[k] for x in per_seed),
                "seeds": [x[k] for x in per_seed]} for k in GATE_KEYS}


def gate(values):
    """values: {arm: [gate values per seed, same seed order]} -> conditions and every listed outcome that holds."""
    assert set(values) == set(ARMS) and len({len(v) for v in values.values()}) == 1
    mean = {a: {k: sum(x[k] for x in v) / len(v) for k in GATE_KEYS} for a, v in values.items()}
    sift, mr, gb, mu = (mean[a] for a in ("sift_pairs", "matched_random", "group_balanced", "matched_unpaired"))
    e = 1e-9
    at_least = lambda x, y: x >= y - e
    c1 = all(at_least(sift["joint"], other["joint"] + 3) and at_least(sift["bm_raw"], other["bm_raw"])
             and all(s["joint"] > o["joint"] + e for s, o in zip(values["sift_pairs"], values[name]))
             for name, other in (("group_balanced", gb), ("matched_unpaired", mu)))
    c2 = at_least(sift["bm_cal"], mr["bm_cal"] + 5) or at_least(sift["auc_tie"], mr["auc_tie"] + 3.0)
    c3 = (at_least(sift["cc_joint"], gb["cc_joint"] - 2) and at_least(sift["fewer_b1"], mr["fewer_b1"] - 3)
          and at_least(sift["fewer_b3"], mr["fewer_b3"] - 3))
    c4 = at_least(sift["retention"], mr["retention"] - 1.5)
    conditions = {"1_pairing_helps": c1, "2_more_than_a_cut_off_shift": c2, "3_transfer_holds": c3, "4_retention": c4}
    close = lambda x, y, tol: abs(x - y) <= tol + e
    found = []
    if all(conditions.values()):
        found.append("all four conditions hold: Stage 12C")
    if close(sift["joint"], gb["joint"], 3) and sift["bm_cal"] > mr["bm_cal"] + e and gb["bm_cal"] > mr["bm_cal"] + e:
        found.append("group_balanced ≈ sift_pairs, both above recalibrated random: coverage of the cases matters, not pairing (12D may test "
                     "group_balanced against matched_random)")
    if close(sift["joint"], mu["joint"], 3) and sift["bm_cal"] > mr["bm_cal"] + 5 + e and mu["bm_cal"] > mr["bm_cal"] + 5 + e:
        found.append("sift_pairs ≈ matched_unpaired, both far above recalibrated random: the mix of cases matters, not pairing")
    if not c2:
        for name, arm in (("sift_pairs", sift), ("group_balanced", gb)):
            if close(arm["bm_raw"], mr["bm_cal"], 5) and arm["bm_raw"] > mr["bm_raw"] + 5 + e and mr["bm_cal"] > mr["bm_raw"] + 5 + e:
                found.append(f"condition (2) fails, sub-case A ({name}): training improved the ranking and kept the cut-off in place without a dev "
                             "calibration set")
        if close(sift["bm_cal"], mr["bm_cal"], 5) and sift["bm_raw"] <= mr["bm_raw"] + e:
            found.append("condition (2) fails, sub-case B: pairing added nothing beyond random; no Stage 12D training study")
    return {"conditions": conditions, "outcomes": found or [INCONCLUSIVE]}


RETENTION_NOTE = ("Retention: counts are scored after the space but trained on bare digits, so a change from the frozen model is not evidence "
                  "of lost counting skill. Gate (4) compares two trained arms.")


def summary_md(result):
    f = lambda x: "-" if x is None else f"{x:.1f}"
    L = ["# Stage 12B: pair-training pilot (SmolVLM2)", "", f"**{BANNER}**", "",
         "3 seeds: no significance is claimed. Mean and range over seeds.", "",
         "| Arm | " + " | ".join(GATE_KEYS) + " |", "|" + "---|" * (len(GATE_KEYS) + 1)]
    for arm, s in result["arms"].items():
        L.append(f"| {arm} | " + " | ".join(f"{f(s[k]['mean'])} ({f(s[k]['min'])} to {f(s[k]['max'])})" for k in GATE_KEYS) + " |")
    L += ["", "Frozen: " + ", ".join(f"{k} {f(result['frozen'][k])}" for k in GATE_KEYS), "", RETENTION_NOTE, "", "## Gate", ""]
    L += [f"- {k}: {v}" for k, v in result["gate"]["conditions"].items()] + ["", "Outcome(s):"] + [f"- {o}" for o in result["gate"]["outcomes"]]
    L += ["", "## Distractors (secondary): w_more raw error %, with / without the flag, mean over seeds", "",
          "| Arm | Flag | " + " | ".join(s12.CASES[1:]) + " |", "|" + "---|" * 6]
    for arm, per in result["distractors"].items():
        for flag, cases in per.items():
            L.append(f"| {arm} | {flag} | " + " | ".join(f"{f(v['with'])} / {f(v['without'])}" for v in cases.values()) + " |")
    return "\n".join(L) + "\n"


def analysis(runs, frozen, seeds):
    """runs: {(arm, seed): run_report}; frozen: run_report."""
    values = {a: [runs[a, s]["gate_values"] for s in seeds] for a in ARMS}
    spread = {}
    for a in ARMS:
        spread[a] = {}
        for flag in ("flag_drop_color", "flag_drop_shape"):
            spread[a][flag] = {}
            for c in s12.CASES[1:]:
                got = {side: [runs[a, s]["compare_cs"]["distractors"][flag][c][side]["pct"] for s in seeds] for side in ("with", "without")}
                spread[a][flag][c] = {side: (None if None in v else sum(v) / len(v)) for side, v in got.items()}
    return {"BANNER": BANNER, "seeds": list(seeds), "arms": {a: arm_summary(v) for a, v in values.items()}, "frozen": frozen["gate_values"],
            "gate": gate(values), "distractors": spread, "runs": {f"{a}_seed{s}": runs[a, s] for a in ARMS for s in seeds}}
