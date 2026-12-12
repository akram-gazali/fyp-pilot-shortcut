"""PROTOCOL v6 / 6.1 / 6.2 inputs (CPU, nothing scored, nothing trained): supply and d=1 rates for the planned seeds 21-44, power and MDD from
the Stage 7/8 paired sds (24 seeds, with the 16-seed figures beside), GPU estimate per session. -> reports/v6_plan/plan.{json,md}
Planning values come from committed dev/test results (Stage 7 timings and sds, Stage 8 sds); the item-discordance rate psi is ASSUMED."""
import importlib.util
import json
from itertools import combinations
from math import sqrt
from statistics import NormalDist, mean, stdev

from siftvqa.config import ROOT, load_config, sha256_file
from siftvqa.registry import SelectionContext, load_scores, select
from siftvqa.variance import CHI2, T975

BANNER = "PROTOCOL v6 - planning numbers only; nothing run, no test scene scored (DEV / PILOT ONLY data used for planning)"
SEEDS = list(range(21, 45))           # version 6.2: 24 seeds (21-36 before)
K_OLD, K_NEW = 16, len(SEEDS)
ARMS = ["sift_d030", "loss_hard_mining", "matched_random"]
T80 = {15: 0.866, 23: 0.858}         # t(0.80, df)
MARGIN = 1.0                       # owner, 2026-12-12 (version 6.1; 2.0 before)
REFERENCE = 2.0                    # pre-declared reference, does not gate success
GAINS = (1.0, 1.5, 2.0, 2.43)
GUARDS = {"seen plain accuracy": ("plain", "seen_pct", 2.0), "trained non-conflict accuracy": ("conflict", "consistent_pct", 1.0)}
PSI_ASSUMED = 0.06                 # ASSUMED share of conflict items on which sift_d030 and loss_hard_mining disagree (not measured: per-item data not saved)


def _bd():
    spec = importlib.util.spec_from_file_location("build_dev", ROOT / "scripts" / "build_dev.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def selections():
    bd = _bd()
    cfg, scfg = load_config(ROOT / "configs" / "stage8.yaml"), load_config(ROOT / "configs" / "selection.yaml")
    p = bd.DEV / f"pool_{bd.tag(cfg['study_rate'])}.jsonl"
    pool = [json.loads(line) for line in open(p)]
    by_id = {r["qid"]: r for r in pool}
    scores = load_scores(ROOT / "reports" / "stage8" / "pool_scores.npz")
    sel, d1 = {}, {a: [] for a in ARMS}
    for s in SEEDS:
        ctx = SelectionContext(pool, scfg, s, scores)              # raises on a SIFT shortfall
        sel[s] = {a: select(a, ctx)[0] for a in ARMS}
        for a in ARMS:
            assert len(sel[s][a]) == scfg["budget"] == len(set(sel[s][a]))
            d1[a].append(100.0 * sum(by_id[q]["d"] for q in sel[s][a]) / scfg["budget"])
    ident = [len(set(sel[a]["sift_d030"]) & set(sel[b]["sift_d030"])) / scfg["budget"] for a, b in combinations(SEEDS, 2)]
    return {"seeds": SEEDS, "d1_pct_mean": {a: round(mean(v), 2) for a, v in d1.items()},
            "sift_d030_identical_share_between_seeds_mean": round(mean(ident), 3),
            "pool_scores_sha256": sha256_file(ROOT / "reports" / "stage8" / "pool_scores.npz")}


def rule_power(delta, margin, se, t=None):
    """P(the success rule's two statistical conditions hold): estimate >= max(margin, t * se), normal approximation, SE treated as known."""
    return NormalDist().cdf((delta - max(margin, (t or T975[15]) * se)) / se)


def guard_power(k=K_NEW):
    """P(both guards pass) at k seeds, from the Stage 8 (5 dev seeds) paired differences sift_d030 - loss_hard_mining.
    `dev`: true difference and sd as observed. `pessimistic`: true difference 0 and the upper-95 sd. Guards taken as independent (ASSUMED)."""
    runs = {a: [json.loads((ROOT / "reports" / "stage8" / f"run_{a}_seed{s}.json").read_text()) for s in range(5)] for a in ARMS[:2]}
    out = {"guards": {}, "dev": 1.0, "pessimistic": 1.0}
    for name, (block, key, limit) in GUARDS.items():
        get = (lambda r: r["plain"][key]) if block == "plain" else (lambda r: r["conflict"]["all_with_a_shortcut"][key])
        d = [get(a) - get(b) for a, b in zip(runs["sift_d030"], runs["loss_hard_mining"])]
        sd = stdev(d)
        up = sd * sqrt(4 / CHI2[4][0])
        p_dev = NormalDist().cdf((mean(d) + limit) / (sd / sqrt(k)))
        p_bad = NormalDist().cdf(limit / (up / sqrt(k)))
        out["guards"][name] = {"limit": limit, "dev_mean": round(mean(d), 3), "dev_sd": round(sd, 3), "upper_sd": round(up, 3),
                               "p_pass_dev": round(p_dev, 3), "p_pass_pessimistic": round(p_bad, 3)}
        out["dev"] *= p_dev
        out["pessimistic"] *= p_bad
    out["dev"], out["pessimistic"] = round(out["dev"], 3), round(out["pessimistic"], 3)
    return out


def power_table(n_conflict_items, k=K_NEW):
    """The seed part of the variance shrinks with k; the item part (same test items for every seed) does not."""
    rows, nd, g, t = [], NormalDist(), guard_power(k), T975[k - 1]
    for sd_name, sd in (("Stage 8 point (sift_d030 - loss_hard_mining, df 4)", 1.108),
                        ("Stage 8 upper-95 of that sd", round(1.108 * sqrt(4 / CHI2[4][0]), 3))):
        for n in n_conflict_items:
            for psi in (0.03, PSI_ASSUMED):
                se = sqrt(sd ** 2 / k + psi / n * 1e4)          # points; item part sqrt(psi/n) in proportion units x 100
                mdd = (t + T80[k - 1]) * se
                for delta in GAINS:
                    rule = rule_power(delta, MARGIN, se, t)
                    rows.append({"seeds": k, "planning_sd": sd_name, "planning_sd_value": sd, "conflict_items": n, "psi": psi, "delta": delta,
                                 "se": round(se, 3), "mdd": round(mdd, 3), "power": round(nd.cdf(delta / se - t), 3), "power_of_rule": round(rule, 3),
                                 "success_dev_guards": round(rule * g["dev"], 3), "success_pessimistic_guards": round(rule * g["pessimistic"], 3),
                                 "p_practically_meaningful": round(nd.cdf((delta - REFERENCE - t * se) / se) * g["dev"], 3)})
    return rows


def gpu(n_scenes, items=None, sessions=None):
    """Per session. Measured in Stage 7: 121.5 s training, 0.0887 s per eval item, 1085 s wall for one run of 10,786 items (so about 7 s other).
    ASSUMED: 0.25 h setup per session (data rebuild on the CPU, installs, model download)."""
    cfg = load_config(ROOT / "configs" / "stage9.yaml")
    items = items or 5 * n_scenes
    sessions = sessions or cfg["sessions"]
    per_run_s = 1085 - (10786 - items) * 0.0887
    frozen_s = per_run_s - 121.5
    out = []
    for i, (a, b) in enumerate(sessions, 1):
        n = (b - a + 1) * len(ARMS)
        frozen = i == 1
        measured = (n * per_run_s + (frozen_s if frozen else 0)) / 3600
        out.append({"session": i, "seeds": f"{a}-{b}", "training_runs": n, "frozen": frozen, "measured_hours": round(measured, 2),
                    "assumed_setup_hours": 0.25, "hours": round(measured + 0.25, 2)})
    return {"eval_items_per_run": items, "hours_per_run": round(per_run_s / 3600, 3), "sessions": out, "total_hours": round(sum(s["hours"] for s in out), 2)}


def main():
    counts = json.loads((ROOT / "data" / "manifests" / "test_ext2_manifest.json").read_text())["counts"]
    n_conf = counts["trained_conflict_items"]
    out = {"BANNER": BANNER, "selection": selections(), "psi_assumed": PSI_ASSUMED, "margin_points": MARGIN, "practical_reference_points": REFERENCE,
           "test_scenes": counts["scenes"], "eval_items_per_run": counts["questions"], "trained_conflict_items": n_conf, "seeds": K_NEW}
    out["power"] = power_table([n_conf], K_NEW)
    out["power_16_seeds"] = power_table([n_conf], K_OLD)
    out["guard_power"], out["guard_power_16_seeds"] = guard_power(K_NEW), guard_power(K_OLD)
    out["gpu"] = gpu(counts["scenes"], counts["questions"])
    d = ROOT / "reports" / "v6_plan"
    d.mkdir(exist_ok=True)
    (d / "plan.json").write_text(json.dumps(out, indent=1) + "\n")
    old = {(r["delta"], r["planning_sd_value"], r["psi"]): r for r in out["power_16_seeds"]}
    L = ["# PROTOCOL v6 / 6.1 / 6.2: planning numbers", "", f"**{BANNER}**", "",
         f"Selections for seeds 21-44 (CPU, nothing scored): realised d=1 % of the 400 examples, mean over seeds: {out['selection']['d1_pct_mean']}; "
         f"two sift_d030 sets of different seeds share {out['selection']['sift_d030_identical_share_between_seeds_mean']} of their examples on average; no supply shortfall.", "",
         f"Test scenes `test_ext2`: {counts['scenes']} scenes, {counts['questions']} questions per run, {n_conf} trained-template conflict items (count_cs "
         f"{counts['trained_conflict_by_template']['count_cs']}, exists_cs {counts['trained_conflict_by_template']['exists_cs']}), {counts['heldout_conflict_items']} compare_cx conflict items.", "",
         f"Power: normal approximation, SE = sqrt(paired_seed_sd^2/k + psi/n_items) (points) for k seeds, psi (share of conflict items on which the two arms disagree) 0.03 and 0.06, both ASSUMED. "
         "Only the seed part shrinks with k: every seed is scored on the same items. (The dev sd already contains some item noise, so this counts part of it twice: conservative.) "
         f"`success` = P(estimate >= max({MARGIN}, t975 x SE)) x P(both guards pass), guards at their dev-observed differences; `pessimistic` uses guards with true difference 0 and the upper-95 sd; "
         f"guards taken as independent of the primary (ASSUMED). `meaningful` = P(CI lower bound >= {REFERENCE}) x P(guards, dev). At a true gain equal to the margin, `success` is at most 0.5. "
         "Each cell: **16 seeds -> 24 seeds**.", "",
         "| true gain | planning sd | psi | SE | MDD | success | success, pessimistic guards | meaningful |", "|---|---|---|---|---|---|---|---|"]
    for r in sorted(out["power"], key=lambda r: (r["delta"], r["planning_sd_value"], r["psi"])):
        o = old[r["delta"], r["planning_sd_value"], r["psi"]]
        cell = lambda k: f"{o[k]} -> {r[k]}"
        L.append(f"| {r['delta']} | {r['planning_sd_value']} | {r['psi']} | {cell('se')} | {cell('mdd')} | {cell('success_dev_guards')} | {cell('success_pessimistic_guards')} | {cell('p_practically_meaningful')} |")
    L += ["", f"Guards (Stage 8, sift_d030 minus loss_hard_mining, 5 dev seeds), 24 seeds: `{out['guard_power']['guards']}`. P(both pass): dev {out['guard_power']['dev']}, pessimistic "
          f"{out['guard_power']['pessimistic']} (16 seeds: {out['guard_power_16_seeds']['dev']}, {out['guard_power_16_seeds']['pessimistic']}).",
          "Planning sd 1.108 is the Stage 8 point paired sd (df 4); 3.185 its upper-95 bound.", "",
          "## GPU estimate", "",
          f"Measured (Stage 7): 121.5 s training, 0.0887 s per eval item, {out['gpu']['hours_per_run']} h per run of {out['gpu']['eval_items_per_run']} items. ASSUMED: 0.25 h setup per session.", "",
          "| session | seeds | training runs | frozen run | measured part h | assumed setup h | total h |", "|---|---|---|---|---|---|---|"]
    L += [f"| {s['session']} | {s['seeds']} | {s['training_runs']} | {'yes' if s['frozen'] else ''} | {s['measured_hours']} | {s['assumed_setup_hours']} | {s['hours']} |" for s in out["gpu"]["sessions"]]
    L += ["", f"Total: {out['gpu']['total_hours']} h."]
    (d / "plan.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
