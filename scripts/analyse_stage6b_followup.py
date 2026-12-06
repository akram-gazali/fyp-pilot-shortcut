"""Stage 6b follow-up on the CPU (DEV / PILOT ONLY): paired-sd detectable differences, per-seed conflict differences with
sign counts, and which count shortcuts touch the dev and test held-out templates. No GPU, no test file.

  python scripts/analyse_stage6b_followup.py --preds-zip ~/Downloads/stage6b_results.zip   # first time: also writes conflict_items.json
  python scripts/analyse_stage6b_followup.py                                             # afterwards: committed files only
Writes reports/stage6b/followup.json and followup.md.
"""
import argparse
import json
import zipfile
from collections import Counter

from siftvqa import dsl
from siftvqa.config import ROOT, load_config
from siftvqa.devdata import dev_scenes, main_scene_hashes, make_question
from siftvqa.followup import (BANNER, conflict_discordance, hypothetical_conflict, measured_timing, metric_block, option_costs,
                              paired_differences, sign_counts, structure)
from siftvqa.formats import write_json_atomic
from siftvqa.seeding import make_rng
from siftvqa.variance import discordance

REP = ROOT / "reports" / "stage6b"
CFG = load_config(ROOT / "configs" / "stage6b.yaml")
DEV = ROOT / "data" / "dev"
N_TEST_PAIRED = 355                       # reports/stage3_edits.json (pair counts only)
N_TEST_CONFLICT_ASSUMED = 449             # ASSUMED: 500 count_cs x 64.3% + 500 exists_cs x 25.3% (Stage 3 pool rates); test file not read


def runs():
    return {(r["arm"], r["seed"]): r for r in (json.loads(p.read_text()) for p in sorted(REP.glob("run_*_seed*.json")))}


def conflict_items_from_zip(zip_path):
    """Item-level correctness on the dev conflict items from the (uncommitted) prediction files -> small committed summary."""
    rows = [json.loads(line) for line in open(DEV / "eval.jsonl")]
    conflict = [r for r in rows if r.get("shortcuts") and r["d"]]
    z = zipfile.ZipFile(zip_path)
    base = CFG["baseline"]
    correct = {}
    for arm in CFG["arms"]:
        for s in CFG["seeds"]:
            p = json.loads(z.read(f"stage6b_results/preds_run_{arm}_seed{s}.json"))["predictions"]
            correct[arm, s] = {r["qid"]: int(p.get(r["qid"]) == r["answer"]) for r in conflict}
    out = {"BANNER": BANNER, "n_conflict_items": len(conflict), "by_arm": {}}
    for arm in CFG["arms"]:
        if arm != base:
            out["by_arm"][arm] = {str(s): conflict_discordance(correct[arm, s], correct[base, s]) for s in CFG["seeds"]}
    out["source"] = "per-run prediction files of the Kaggle job (not committed)"
    return out


def applicability(gcfg):
    """Counts per template on DEV data, plus what-if conflict rates for compare_cs generated on dev scenes."""
    out = {"structure": {t: structure(t) for t in ("count_cs", "exists_cs", "compare_shape", "compare_cs", "compare_cc")}}
    frozen = [json.loads(line) for line in open(DEV / "eval.jsonl")]
    out["dev_eval_questions"] = {t: {"n": sum(r["template"] == t for r in frozen),
                                     "with_a_frozen_shortcut": sum(r["template"] == t and bool(r.get("shortcuts")) for r in frozen),
                                     "d1": sum(r["template"] == t and r["d"] == 1 for r in frozen)}
                                 for t in sorted({r["template"] for r in frozen})}
    pool = [json.loads(line) for line in open(DEV / "pool_r95.jsonl")]
    out["dev_pool_r95_questions"] = {t: {"n": sum(r["template"] == t for r in pool),
                                         "with_a_frozen_shortcut": sum(r["template"] == t and bool(r.get("shortcuts")) for r in pool),
                                         "d1": sum(r["template"] == t and r["d"] == 1 for r in pool)}
                                     for t in sorted({r["template"] for r in pool})}
    dcfg = load_config(ROOT / "configs" / "dev.yaml")
    forbidden = main_scene_hashes(gcfg)
    pool_scenes, _ = dev_scenes(gcfg, dcfg["seed_namespace"], "pool", dcfg["n_pool_scenes"], forbidden)
    eval_scenes, _ = dev_scenes(gcfg, dcfg["seed_namespace"], "eval", dcfg["n_eval_scenes"], forbidden)
    scenes = eval_scenes + pool_scenes[:2500]
    n = Counter()
    for sc in scenes:
        q = make_question(sc, "compare_cs", gcfg, make_rng("followup", "compare_cs", sc["scene_id"]), sc["scene_id"], [])
        prog = dsl.from_dict(q["program"])
        h = hypothetical_conflict(prog, sc, q["answer"])
        n["n"] += 1
        n[f"answer_{q['answer']}"] += 1
        n["drop_color_differs"] += h["drop_color"]["differs"]
        n["drop_shape_differs"] += h["drop_shape"]["differs"]
        n["any_differs"] += h["any_differs"]
        n["both_differ"] += h["drop_color"]["differs"] * h["drop_shape"]["differs"]
        n[f"any_differs_when_{q['answer']}"] += h["any_differs"]
    out["compare_cs_what_if"] = {
        "note": "compare_cs questions generated with the main generator settings on 3000 DEV scenes (500 eval + 2500 pool scenes); "
                "a count shortcut applied to the left term only. A what-if, not a frozen shortcut; the test file was not read.",
        "n": n["n"], "answer_counts": {"yes": n["answer_yes"], "no": n["answer_no"]},
        "drop_color_differs_pct": round(100 * n["drop_color_differs"] / n["n"], 2),
        "drop_shape_differs_pct": round(100 * n["drop_shape_differs"] / n["n"], 2),
        "either_differs_pct": round(100 * n["any_differs"] / n["n"], 2), "both_differ_pct": round(100 * n["both_differ"] / n["n"], 2),
        "either_differs_when_intended_yes_pct": round(100 * n["any_differs_when_yes"] / max(1, n["answer_yes"]), 2),
        "either_differs_when_intended_no_pct": round(100 * n["any_differs_when_no"] / max(1, n["answer_no"]), 2),
        "counts": dict(n)}
    out["test_held_out_compare_cs"] = {
        "frozen_shortcut_file": "no shortcut is defined for compare_cs: d=0 by definition, no conflict items",
        "what_if_expected_items_of_500_test_questions": round(500 * out["compare_cs_what_if"]["either_differs_pct"] / 100)}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preds-zip")
    args = ap.parse_args()
    R, base, seeds = runs(), CFG["baseline"], CFG["seeds"]
    assert len(R) == len(CFG["arms"]) * len(seeds), "Stage 6b run files missing"
    if args.preds_zip:
        write_json_atomic(REP / "conflict_items.json", conflict_items_from_zip(args.preds_zip))
    ci = json.loads((REP / "conflict_items.json").read_text())
    arms = [a for a in CFG["arms"] if a != base]
    ns_joint = {"dev_n=419": 419, f"test_n={N_TEST_PAIRED}": N_TEST_PAIRED}
    ns_conf = {f"dev_n={ci['n_conflict_items']}": ci["n_conflict_items"], f"test_n={N_TEST_CONFLICT_ASSUMED} (ASSUMED)": N_TEST_CONFLICT_ASSUMED}
    get = {"joint_heldout": lambda r: r["joint"]["held_out"]["joint_pct"],
           "conflict": lambda r: r["conflict"]["all_with_a_shortcut"]["conflict_pct"],
           "conflict_count_cs": lambda r: r["conflict"]["by_template"]["count_cs"]["conflict_pct"],
           "conflict_exists_cs": lambda r: r["conflict"]["by_template"]["exists_cs"]["conflict_pct"],
           "consistent": lambda r: r["conflict"]["all_with_a_shortcut"]["consistent_pct"]}
    out = {"BANNER": BANNER, "baseline": base, "seeds": seeds, "paired_mdd": {}, "per_seed_differences": {}}
    for m, f in get.items():
        out["per_seed_differences"][m] = {}
        for a in arms:
            d = paired_differences([f(R[a, s]) for s in seeds], [f(R[base, s]) for s in seeds])
            out["per_seed_differences"][m][a] = {"per_seed": d, "mean": round(sum(d) / len(d), 3), "signs": sign_counts(d)}
    for a in arms:
        psi_j = sum(discordance(R[a, s]["joint_items"], R[base, s]["joint_items"]) for s in seeds) / len(seeds)
        out["paired_mdd"].setdefault("joint_heldout", {})[a] = metric_block([get["joint_heldout"](R[a, s]) for s in seeds],
                                                                           [get["joint_heldout"](R[base, s]) for s in seeds], psi_j, ns_joint,
                                                                           coverage=N_TEST_PAIRED / 500)
        psi_c = sum(v["psi"] for v in ci["by_arm"][a].values()) / len(seeds)
        out["paired_mdd"].setdefault("conflict", {})[a] = metric_block([get["conflict"](R[a, s]) for s in seeds],
                                                                      [get["conflict"](R[base, s]) for s in seeds], psi_c, ns_conf,
                                                                      coverage=N_TEST_CONFLICT_ASSUMED / 500)
    out["conflict_item_discordance"] = ci["by_arm"]
    out["option_costs"] = option_costs(measured_timing(R.values()))
    out["applicability"] = applicability(load_config(ROOT / "configs" / "generator.yaml"))
    out["caveats"] = ["5 seeds: the paired sd has 4 df (95% interval about 0.6x to 2.9x of the estimate)",
                      "pairing assumes the future study also uses the same seed for both arms (shared init, shared base, same order)",
                      f"test conflict item count {N_TEST_CONFLICT_ASSUMED} is ASSUMED from pool d=1 rates; the test file was not read",
                      "dev held-out is compare_cc; transfer to compare_cs is not measured here"]
    write_json_atomic(REP / "followup.json", out)
    (REP / "followup.md").write_text(render(out))
    print((REP / "followup.md").read_text())


def render(o):
    L = ["# Stage 6b follow-up (CPU)", "", f"**{o['BANNER']}**", "", "## 1. Minimum detectable difference from the sd of seed-paired differences",
         "MDD in points, 80% power, alpha 0.05, normal approximation. `paired` uses the sd of (arm - matched_random) over seeds; "
         "`independent` is the earlier rule (pooled sd of the two arms, doubled variance). psi = item discordance of the two arms.", ""]
    for m in ("joint_heldout", "conflict"):
        L += [f"### {m}", "", "| arm | mean diff | sd paired [95%] | sd independent | seed corr | psi | n | k | MDD paired (point) | MDD paired (upper sd) | MDD independent |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for a, b in o["paired_mdd"][m].items():
            for nl, rows in b["mdd_points"].items():
                for k, v in rows.items():
                    L.append(f"| {a} | {b['mean_difference']} | {b['sd_paired_difference']} {b['sd_paired_ci95']} | {b['sd_independent_pooled']} | "
                             f"{b['seed_correlation_arm_vs_baseline']} | {b['psi_item_discordance']} | {nl} | {k[2:]} | {v['paired_sd_point']} | "
                             f"{v['paired_sd_upper95']} | {v['independent_sd_point']} |")
        L.append("")
    L += ["### Test size for the 3-point margin (items and scenes; 80% power; point sd / upper 95% sd; None = not reachable)", "",
          "| metric | arm | k | paired sd: items (scenes) | paired sd upper95: items (scenes) | independent sd: items (scenes) |", "|---|---|---|---|---|---|"]
    fmt = lambda x: "not reachable" if x["items"] is None else f"{x['items']} ({x['scenes']})"
    for m in ("joint_heldout", "conflict"):
        for a, b in o["paired_mdd"][m].items():
            for k, v in b["items_for_3_point_margin"].items():
                L.append(f"| {m} | {a} | {k[2:]} | {fmt(v['paired_sd_point'])} | {fmt(v['paired_sd_upper95'])} | {fmt(v['independent_sd_point'])} |")
    L += ["", "## 2. Per-seed differences against matched random, with sign counts", "",
          "| metric | arm | seed 0 | 1 | 2 | 3 | 4 | mean | + / 0 / - | sign-test p |", "|---|---|---|---|---|---|---|---|---|---|"]
    for m, per in o["per_seed_differences"].items():
        for a, v in per.items():
            sg = v["signs"]
            L.append(f"| {m} | {a} | " + " | ".join(str(x) for x in v["per_seed"]) + f" | {v['mean']} | {sg['positive']}/{sg['zero']}/{sg['negative']} | {sg['sign_test_p']} |")
    ap = o["applicability"]
    L += ["", "## 3. Which count shortcuts touch the held-out templates", "",
          "Frozen shortcuts (`configs/shortcuts.yaml`): count_ignore_color and count_ignore_shape (count_cs), exists_ignore_color (exists_cs). "
          "They are attached by template name; a shortcut removes a filter from a colour+shape program.", "",
          "| template | signature | count terms | terms with colour and shape | contains the count_cs program |", "|---|---|---|---|---|"]
    for t, s in ap["structure"].items():
        L.append(f"| {t} | `{s['signature']}` | {s['n_count_terms']} | {s['n_terms_with_colour_and_shape']} | {s['contains_count_cs_program']} |")
    L += ["", "Dev eval questions (500 scenes, one per template) and dev pool (0.95), by template:", "",
          "| template | eval n | eval with a frozen shortcut | eval d=1 | pool n | pool with a frozen shortcut | pool d=1 |", "|---|---|---|---|---|---|---|"]
    pool = ap["dev_pool_r95_questions"]
    for t, v in ap["dev_eval_questions"].items():
        p = pool.get(t, {"n": 0, "with_a_frozen_shortcut": 0, "d1": 0})
        L.append(f"| {t} | {v['n']} | {v['with_a_frozen_shortcut']} | {v['d1']} | {p['n']} | {p['with_a_frozen_shortcut']} | {p['d1']} |")
    w = ap["compare_cs_what_if"]
    L += ["", "What-if for the test held-out template compare_cs (generated on dev scenes, not the test file): apply a count shortcut to its "
          f"left term (the count_cs program only). n = {w['n']}; intended answers {w['answer_counts']}.", "",
          f"- ignore colour changes the answer on {w['drop_color_differs_pct']}% of questions, ignore shape on {w['drop_shape_differs_pct']}%, "
          f"either on {w['either_differs_pct']}%, both on {w['both_differ_pct']}%.",
          f"- either changes the answer on {w['either_differs_when_intended_yes_pct']}% of intended-yes and {w['either_differs_when_intended_no_pct']}% of intended-no questions.",
          f"- Expected in the 500 test questions: about {ap['test_held_out_compare_cs']['what_if_expected_items_of_500_test_questions']} (what-if; no frozen shortcut is defined for compare_cs).",
          "", "## GPU estimates for the PROTOCOL v4 options (extrapolated)", "", "```", json.dumps(o["option_costs"], indent=1), "```",
          "", "## Caveats"] + [f"- {c}" for c in o["caveats"]]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
