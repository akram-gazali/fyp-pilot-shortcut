"""PROTOCOL v6 inputs (CPU, nothing scored, nothing trained): supply and d=1 rates for the planned seeds 21-36, power and MDD from
the Stage 7/8 paired sds, GPU estimate per session. -> reports/v6_plan/plan.{json,md}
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
SEEDS = list(range(21, 37))
ARMS = ["sift_d030", "loss_hard_mining", "matched_random"]
T80_15 = 0.866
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


def guard_power():
    """P(both guards pass) from the Stage 8 (5 dev seeds) paired differences sift_d030 - loss_hard_mining at 16 seeds.
    `dev`: true difference and sd as observed. `pessimistic`: true difference 0 and the upper-95 sd. Guards taken as independent (ASSUMED)."""
    runs = {a: [json.loads((ROOT / "reports" / "stage8" / f"run_{a}_seed{s}.json").read_text()) for s in range(5)] for a in ARMS[:2]}
    out = {"guards": {}, "dev": 1.0, "pessimistic": 1.0}
    for name, (block, key, limit) in GUARDS.items():
        get = (lambda r: r["plain"][key]) if block == "plain" else (lambda r: r["conflict"]["all_with_a_shortcut"][key])
        d = [get(a) - get(b) for a, b in zip(runs["sift_d030"], runs["loss_hard_mining"])]
        sd = stdev(d)
        up = sd * sqrt(4 / CHI2[4][0])
        p_dev = NormalDist().cdf((mean(d) + limit) / (sd / 4))
        p_bad = NormalDist().cdf(limit / (up / 4))
        out["guards"][name] = {"limit": limit, "dev_mean": round(mean(d), 3), "dev_sd": round(sd, 3), "upper_sd": round(up, 3),
                               "p_pass_dev": round(p_dev, 3), "p_pass_pessimistic": round(p_bad, 3)}
        out["dev"] *= p_dev
        out["pessimistic"] *= p_bad
    out["dev"], out["pessimistic"] = round(out["dev"], 3), round(out["pessimistic"], 3)
    return out


def power_table(n_conflict_items):
    rows, nd, g = [], NormalDist(), guard_power()
    for sd_name, sd in (("Stage 8 point (sift_d030 - loss_hard_mining, df 4)", 1.108),
                        ("Stage 8 upper-95 of that sd", round(1.108 * sqrt(4 / CHI2[4][0]), 3))):
        for n in n_conflict_items:
            for psi in (0.03, PSI_ASSUMED):
                se = sqrt(sd ** 2 / 16 + psi / n * 1e4)          # points; item part sqrt(psi/n) in proportion units x 100
                mdd = (T975[15] + T80_15) * se
                for delta in GAINS:
                    rows.append({"planning_sd": sd_name, "planning_sd_value": sd, "conflict_items": n, "psi": psi, "delta": delta, "se": round(se, 3),
                                 "mdd": round(mdd, 3), "power": round(nd.cdf(delta / se - T975[15]), 3),
                                 "power_of_rule": round(rule_power(delta, MARGIN, se), 3),
                                 "success_dev_guards": round(rule_power(delta, MARGIN, se) * g["dev"], 3),
                                 "success_pessimistic_guards": round(rule_power(delta, MARGIN, se) * g["pessimistic"], 3),
                                 "p_practically_meaningful": round(nd.cdf((delta - REFERENCE - T975[15] * se) / se) * g["dev"], 3)})
    return rows


def gpu(n_scenes, items=None):
    items = items or 5 * n_scenes             # count_cs, exists_cs, compare_shape + up to 2 compare_cx per scene, originals only
    per_run_h = (120 + 30 + items * 0.0866) / 3600      # train 120 s and eval 0.0866 s/item (Stage 7 measured), 30 s load ASSUMED
    splits = [(21, 25), (26, 30), (31, 36)]
    sess = []
    for a, b in splits:
        n = (b - a + 1) * len(ARMS)
        sess.append({"seeds": f"{a}-{b}", "runs": n + (1 if a == 21 else 0), "hours": round(n * per_run_h + (0.07 if a == 21 else 0) + 0.25, 2)})
    return {"eval_items_per_run": items, "hours_per_run": round(per_run_h, 3), "sessions": sess, "total_hours": round(sum(s["hours"] for s in sess), 2)}


def main():
    counts = json.loads((ROOT / "data" / "manifests" / "test_ext2_manifest.json").read_text())["counts"]
    n_conf = counts["trained_conflict_items"]
    out = {"BANNER": BANNER, "selection": selections(), "psi_assumed": PSI_ASSUMED, "margin_points": MARGIN,
           "test_scenes": counts["scenes"], "eval_items_per_run": counts["questions"], "trained_conflict_items": n_conf}
    out["power"] = power_table([n_conf])
    out["guard_power"] = guard_power()
    out["practical_reference_points"] = REFERENCE
    out["gpu"] = {str(counts["scenes"]): gpu(counts["scenes"], counts["questions"])}
    d = ROOT / "reports" / "v6_plan"
    d.mkdir(exist_ok=True)
    (d / "plan.json").write_text(json.dumps(out, indent=1) + "\n")
    L = [f"# PROTOCOL v6: planning numbers", "", f"**{BANNER}**", "",
         f"Selections for seeds 21-36 (CPU, nothing scored): realised d=1 % of the 400 examples, mean over seeds: {out['selection']['d1_pct_mean']}; "
         f"two sift_d030 sets of different seeds share {out['selection']['sift_d030_identical_share_between_seeds_mean']} of their examples on average; no supply shortfall.", "",
         f"Test scenes `test_ext2`: {counts['scenes']} scenes, {counts['questions']} questions per run, {n_conf} trained-template conflict items (count_cs "
         f"{counts['trained_conflict_by_template']['count_cs']}, exists_cs {counts['trained_conflict_by_template']['exists_cs']}), {counts['heldout_conflict_items']} compare_cx conflict items.", "",
         f"Power: normal approximation, SE = sqrt(paired_seed_sd^2/16 + psi/n_items) (points), psi (share of conflict items on which the two arms disagree) 0.03 and 0.06, both ASSUMED. "
         f"`CI` = P(95% interval excludes 0). `rule` = P(estimate >= max({MARGIN}, t975 x SE)): both statistical conditions. `success` = `rule` x P(both guards pass), once with the dev-observed "
         "guard differences and once pessimistic (true guard difference 0, upper-95 sd); guards taken as independent of the primary (ASSUMED). "
         f"`meaningful` = P(CI lower bound >= {REFERENCE}) x P(guards, dev). At a true gain equal to the margin, `rule` is at most 0.5.", "",
         "| true gain | planning sd | psi | SE | MDD | CI | rule | success (dev guards) | success (pessimistic guards) | meaningful |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(out["power"], key=lambda r: (r["delta"], r["planning_sd_value"], r["psi"])):
        L.append(f"| {r['delta']} | {r['planning_sd_value']} | {r['psi']} | {r['se']} | {r['mdd']} | {r['power']} | {r['power_of_rule']} | {r['success_dev_guards']} | {r['success_pessimistic_guards']} | {r['p_practically_meaningful']} |")
    L += ["", f"Guards (Stage 8, sift_d030 minus loss_hard_mining, 5 dev seeds): `{out['guard_power']['guards']}`. P(both pass): dev {out['guard_power']['dev']}, pessimistic {out['guard_power']['pessimistic']}.",
          "Planning sd 1.108 is the Stage 8 point paired sd (df 4); 3.185 its upper-95 bound."]
    L += ["", "## GPU estimate (Stage 7 timings: 120 s training, 0.0866 s per eval item; 30 s model load per run and 0.25 h setup per session ASSUMED)", "",
          "| test scenes | eval items per run | h per run | sessions (seeds: runs, hours) | total h |", "|---|---|---|---|---|"]
    for n, g in out["gpu"].items():
        L.append(f"| {n} | {g['eval_items_per_run']} | {g['hours_per_run']} | " + "; ".join(f"{s['seeds']}: {s['runs']} runs, {s['hours']} h" for s in g["sessions"]) + f" | {g['total_hours']} |")
    (d / "plan.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
