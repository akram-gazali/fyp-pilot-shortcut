"""Stage 8a diagnosis (DEV / PILOT ONLY, descriptive): why is the frozen model worse on compare_cx than on compare_cc, compare_cs and
compare_cr? Uses only the committed 8a frozen predictions on the dev eval scenes (rebuilt from seeds) and the candidate items. No model is
run and no test file is read. Per template: accuracy by the two term counts L (left) and R (right), by their gap, by tie versus L<R,
by object count, and the share of conflict items. Writes reports/stage8/diagnosis.{json,md}.

  python scripts/diagnose_stage8a.py --preds reports/stage8/frozen_candidate_preds.json
"""
import argparse
import json
from collections import defaultdict

from siftvqa import dsl
from siftvqa.config import ROOT, load_config
from siftvqa.devdata import dev_scenes, main_scene_hashes
from siftvqa.executor import execute
from siftvqa.formats import write_json_atomic

BANNER = "DEV / PILOT ONLY - NOT RESULTS (Stage 8a diagnosis, descriptive; frozen model, dev eval scenes)"
TEMPLATES = ["compare_cx", "compare_cc", "compare_cs", "compare_cr"]


def pct(xs):
    return None if not xs else round(100 * sum(xs) / len(xs), 1)


def bucket_gap(g):
    return "tie (L=R)" if g == 0 else f"|gap|={g}" if g <= 2 else "|gap|>=3"


def analyse(rows, preds, scenes):
    out = {}
    for t in TEMPLATES:
        recs = []
        for r in (x for x in rows if x["template"] == t):
            p = dsl.from_dict(r["program"])
            sc = scenes[r["scene_id"]]
            L, R = execute(p.left, sc), execute(p.right, sc)
            ok = preds[r["qid"]] == r["answer"]
            part = partial_match(r["program"], sc["objects"])
            recs.append({"partial": part, "L": L, "R": R, "gap": abs(L - R), "tie": L == R, "ans": r["answer"], "ok": ok, "pred": preds[r["qid"]],
                         "conflict": bool(r["what_if_d"]), "n": r["n_objects"], "lt": L < R})
        by = lambda f: {k: {"n": len(v), "acc": pct([x["ok"] for x in v])} for k, v in sorted(_group(recs, f).items())}
        wrong = [x for x in recs if not x["ok"]]
        out[t] = {"n": len(recs), "acc": pct([x["ok"] for x in recs]), "intended_yes_pct": pct([x["ans"] == "yes" for x in recs]),
                  "pred_yes_pct": pct([x["pred"] == "yes" for x in recs]),
                  "conflict_pct_of_questions": pct([x["conflict"] for x in recs]),
                  "acc_conflict": pct([x["ok"] for x in recs if x["conflict"]]), "acc_non_conflict": pct([x["ok"] for x in recs if not x["conflict"]]),
                  "by_gap": by(lambda x: bucket_gap(x["gap"])),
                  "intended_no_by_cause": {"tie": sum(x["ans"] == "no" and x["tie"] for x in recs), "left_smaller": sum(x["ans"] == "no" and x["lt"] for x in recs)},
                  "acc_intended_no_tie": pct([x["ok"] for x in recs if x["ans"] == "no" and x["tie"]]),
                  "acc_intended_no_left_smaller": pct([x["ok"] for x in recs if x["ans"] == "no" and x["lt"]]),
                  "acc_intended_yes": pct([x["ok"] for x in recs if x["ans"] == "yes"]),
                  "acc_intended_no": pct([x["ok"] for x in recs if x["ans"] == "no"]),
                  "acc_intended_no_by_partial_match": {k: v for k, v in by_partial(recs).items()},
                  "acc_ties_by_count": {k: v for k, v in by_tie(recs).items()},
                  "mean_L": round(sum(x["L"] for x in recs) / len(recs), 2), "mean_R": round(sum(x["R"] for x in recs) / len(recs), 2),
                  "acc_by_max_term": by(lambda x: "max<=2" if max(x["L"], x["R"]) <= 2 else "max=3" if max(x["L"], x["R"]) == 3 else "max>=4"),
                  "errors": {"n": len(wrong), "pred_yes_share_pct": pct([x["pred"] == "yes" for x in wrong]),
                             "tie_share_pct": pct([x["tie"] for x in wrong]), "conflict_share_pct": pct([x["conflict"] for x in wrong])}}
    return out


def filters(node, acc=None):
    """Colour and shape filter values inside one term of the program."""
    acc = {"color": None, "shape": None} if acc is None else acc
    if node["op"] == "FilterColor":
        acc["color"] = node["color"]
    elif node["op"] == "FilterShape":
        acc["shape"] = node["shape"]
    if "child" in node:
        filters(node["child"], acc)
    return acc


def partial_match(program, objs):
    """Which single attributes of each term are present in the scene. Terms: 'compound' (colour+shape), 'colour term' (colour only),
    'shape term' (shape only). A flag is set when some object has that attribute (the term itself is empty when L = R = 0)."""
    flags = []
    for side in ("left", "right"):
        f = filters(program[side])
        if f["color"] and f["shape"]:
            flags += [("compound colour", any(o["color"] == f["color"] for o in objs)), ("compound shape", any(o["shape"] == f["shape"] for o in objs))]
        elif f["color"]:
            flags.append(("colour term colour", any(o["color"] == f["color"] for o in objs)))
        elif f["shape"]:
            flags.append(("shape term shape", any(o["shape"] == f["shape"] for o in objs)))
    return " + ".join(n for n, on in flags if on) or "no partial match"


def by_partial(recs):
    """Intended-no items with L = R = 0 (neither compound set exists): which single attributes of the question are still present in the scene."""
    g = _group([x for x in recs if x["ans"] == "no" and x["tie"]], lambda x: x["partial"])
    return {k: {"n": len(v), "acc": pct([x["ok"] for x in v])} for k, v in sorted(g.items())}


def by_tie(recs):
    g = _group([x for x in recs if x["tie"]], lambda x: f"L=R={min(x['L'], 3)}" if x["L"] < 3 else "L=R>=3")
    return {k: {"n": len(v), "acc": pct([x["ok"] for x in v]), "pred_yes_pct": pct([x["pred"] == "yes" for x in v])} for k, v in sorted(g.items())}


def _group(recs, f):
    g = defaultdict(list)
    for x in recs:
        g[f(x)].append(x)
    return g


def md(an):
    L = ["# Stage 8a diagnosis: why compare_cx is harder for the frozen model", "", f"**{BANNER}**", "",
         "L = count of the left term, R = count of the right term of `greater_than(L, R)` (executed on the dev eval scenes). Descriptive only; "
         "no test file and no new model run. Conflict items are those where a what-if shortcut answer differs from the intended one.", "",
         "| template | n | acc % | intended yes % | pred yes % | acc intended-yes | acc intended-no | no by tie, n (acc) | no by L<R, n (acc) | acc conflict | acc non-conflict | errors that are 'yes' % | errors on ties % |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for t, a in an.items():
        L.append(f"| {t} | {a['n']} | {a['acc']} | {a['intended_yes_pct']} | {a['pred_yes_pct']} | {a['acc_intended_yes']} | "
                 f"{a['acc_intended_no']} | {a['intended_no_by_cause']['tie']} ({a['acc_intended_no_tie']}) | {a['intended_no_by_cause']['left_smaller']} ({a['acc_intended_no_left_smaller']}) | "
                 f"{a['acc_conflict']} | {a['acc_non_conflict']} | {a['errors']['pred_yes_share_pct']} | {a['errors']['tie_share_pct']} |")
    L += ["", "## Accuracy by the gap between the two term counts", "", "| template | " + " | ".join(["tie (L=R)", "|gap|=1", "|gap|=2", "|gap|>=3"]) + " |", "|---|---|---|---|---|"]
    for t, a in an.items():
        L.append(f"| {t} | " + " | ".join(f"{a['by_gap'].get(k, {}).get('acc')} (n={a['by_gap'].get(k, {}).get('n', 0)})" for k in ["tie (L=R)", "|gap|=1", "|gap|=2", "|gap|>=3"]) + " |")
    L += ["", "## Accuracy by the larger term count", "", "| template | max<=2 | max=3 | max>=4 |", "|---|---|---|---|"]
    for t, a in an.items():
        L.append(f"| {t} | " + " | ".join(f"{a['acc_by_max_term'].get(k, {}).get('acc')} (n={a['acc_by_max_term'].get(k, {}).get('n', 0)})" for k in ["max<=2", "max=3", "max>=4"]) + " |")
    L += ["", "## Ties (L = R, intended no) by the common count", "", "| template | L=R=0 | L=R=1 | L=R=2 | L=R>=3 |", "|---|---|---|---|---|"]
    for t, a in an.items():
        tb = a["acc_ties_by_count"]
        L.append(f"| {t} | " + " | ".join(f"{tb[k]['acc']} (n={tb[k]['n']}, says yes {tb[k]['pred_yes_pct']}%)" if k in tb else "-" for k in ["L=R=0", "L=R=1", "L=R=2", "L=R>=3"]) + " |")
    L += ["", "## Intended-no ties (L = R = 0) by which single attributes of the question appear in the scene", "",
          "Accuracy (n). 'compound colour' = some object has the colour of the colour+shape term (but, since L = R = 0, no object has both); 'compound shape' likewise; "
          "'colour term colour' = some object has the colour of the colour-only term; 'shape term shape' likewise for compare_cs's shape-only term.", ""]
    for t, a in an.items():
        L.append(f"**{t}**: " + "; ".join(f"{k}: {v['acc']} (n={v['n']})" for k, v in a["acc_intended_no_by_partial_match"].items()))
        L.append("")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preds", default=str(ROOT / "reports" / "stage8" / "frozen_candidate_preds.json"))
    args = ap.parse_args()
    dcfg, gcfg = load_config(ROOT / "configs" / "dev.yaml"), load_config(ROOT / "configs" / "generator.yaml")
    rows = [json.loads(line) for line in open(ROOT / "data" / "dev" / "stage8" / "eval_candidates.jsonl")]
    preds = json.loads(open(args.preds).read())["predictions"]
    forbidden = main_scene_hashes(gcfg)
    dev_scenes(gcfg, dcfg["seed_namespace"], "pool", dcfg["n_pool_scenes"], forbidden)
    scenes, _ = dev_scenes(gcfg, dcfg["seed_namespace"], "eval", dcfg["n_eval_scenes"], forbidden)
    an = analyse(rows, preds, {s["scene_id"]: s for s in scenes})
    rep = {"BANNER": BANNER, "per_template": an}
    write_json_atomic(ROOT / "reports" / "stage8" / "diagnosis.json", rep)
    (ROOT / "reports" / "stage8" / "diagnosis.md").write_text(md(an))
    print(md(an))


if __name__ == "__main__":
    main()
