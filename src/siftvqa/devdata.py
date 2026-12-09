"""DEV split: its own scenes (separate seed namespace and id prefix), a biased candidate pool, and a dev
evaluation set with paired edits. Nothing here reads any test file; the main scenes are regenerated from their
seeds only to rule out duplicate scenes.

  d#####  dev pool scenes      e#####  dev eval scenes
"""
from collections import Counter

from . import dsl
from .edits import make_paired_edits
from .executor import answer_to_str, execute
from .leakage import scene_hash
from .scene import sample_scene
from .seeding import make_rng
from .eval_shortcuts import score_what_if
from .shortcuts import score_question
from .splits import signature, template_signature
from .templates import build_program, question_text, sample_params

SHORTCUT_TEMPLATES = ("count_cs", "exists_cs")
EVAL_SEEN = ("count_cs", "exists_cs", "compare_shape")


def main_scene_hashes(gcfg):
    """Content hashes of every scene of the main generator (train, selection pool AND test), rebuilt from seeds."""
    return {scene_hash(sample_scene(gcfg, make_rng(gcfg["seed"], "scene", i), f"s{i:05d}")) for i in range(gcfg["n_scenes"])}


def dev_scenes(gcfg, namespace, kind, n, forbidden):
    """n scenes whose content differs from every hash in `forbidden` (which is updated in place).
    Returns (scenes, number of duplicates skipped)."""
    prefix = {"pool": "d", "eval": "e"}[kind]
    out, skipped, i = [], 0, 0
    while len(out) < n:
        sc = sample_scene(gcfg, make_rng(namespace, gcfg["seed"], kind, i), f"{prefix}{len(out):05d}")
        i += 1
        h = scene_hash(sc)
        if h in forbidden:
            skipped += 1
            continue
        forbidden.add(h)
        out.append(sc)
    return out, skipped


def make_question(scene, template, gcfg, rng, qid, shortcuts):
    params = sample_params(template, scene, gcfg, rng)
    prog = build_program(template, params)
    q = {"qid": qid, "scene_id": scene["scene_id"], "template": template, "params": params,
         "program": dsl.to_dict(prog), "program_str": dsl.to_str(prog), "program_length": dsl.length(prog),
         "question": question_text(prog), "answer": answer_to_str(execute(prog, scene))}
    objs = scene["objects"]
    return {**q, **score_question(q, scene, shortcuts), "signature": signature(prog), "n_objects": len(objs),
            "n_distinct_colors": len({o["color"] for o in objs}), "n_distinct_shapes": len({o["shape"] for o in objs})}


def pool_candidates(scenes, dcfg, gcfg, shortcuts):
    """Several questions per scene; a repeated question on the same scene is dropped."""
    rows = []
    for sc in scenes:
        for t, k in dcfg["questions_per_pool_scene"].items():
            seen = set()
            for j in range(k):
                q = make_question(sc, t, gcfg, make_rng(dcfg["seed_namespace"], "poolq", sc["scene_id"], t, j),
                                  f"{sc['scene_id']}_{t}_{j}", shortcuts)
                if q["question"] not in seen:
                    seen.add(q["question"])
                    rows.append(q)
    held = template_signature(dcfg["held_out_template"])
    assert not any(r["signature"] == held for r in rows), "dev held-out combination leaked into the dev pool"
    return rows


def _sample(rng, rows, k, what):
    if len(rows) < k:
        raise ValueError(f"not enough candidates for {what}: need {k}, have {len(rows)} (raise n_pool_scenes)")
    return rng.sample(rows, k)


def biased_pool(candidates, rate, dcfg):
    """Down-sample candidates so that, within count_cs and within exists_cs, a share `rate` has d=0.
    exists_cs also keeps the configured "yes" share; its d=1 questions are all "no"."""
    rng = make_rng(dcfg["seed_namespace"], "bias", f"{rate:.4f}")
    by_t = {t: [r for r in candidates if r["template"] == t] for t in dcfg["pool_size"]}
    out = []
    for t, n in dcfg["pool_size"].items():
        rows = by_t[t]
        if t not in SHORTCUT_TEMPLATES:
            out += _sample(rng, rows, n, t)
            continue
        n1 = round(n * (1 - rate))
        out += _sample(rng, [r for r in rows if r["d"]], n1, f"{t} d=1")
        if t == "exists_cs":
            n_yes = round(n * dcfg["exists_yes_share"])
            out += _sample(rng, [r for r in rows if r["answer"] == "yes"], n_yes, "exists yes")
            out += _sample(rng, [r for r in rows if r["answer"] == "no" and not r["d"]], n - n_yes - n1, "exists no d=0")
        else:
            out += _sample(rng, [r for r in rows if not r["d"]], n - n1, f"{t} d=0")
    return sorted(out, key=lambda r: r["qid"])


def d1_report(rows):
    """Actual d=1 rate of a set of questions: overall, over shortcut-applicable ones, by template and answer."""
    def one(rs):
        return {"n": len(rs), "d1": sum(r["d"] for r in rs), "d1_pct": round(100 * sum(r["d"] for r in rs) / len(rs), 2) if rs else None}
    out = {"all": one(rows), "shortcut_applicable": one([r for r in rows if r["template"] in SHORTCUT_TEMPLATES]), "by_template": {}}
    for t in sorted({r["template"] for r in rows}):
        rs = [r for r in rows if r["template"] == t]
        out["by_template"][t] = {**one(rs), "by_answer": {a: one([r for r in rs if r["answer"] == a])
                                                        for a in sorted({r["answer"] for r in rs})},
                                 "answer_counts": dict(sorted(Counter(r["answer"] for r in rs).items()))}
    return out


def eval_set(scenes, dcfg, gcfg, shortcuts):
    """-> (questions, edit records, edited scenes). One question per template per scene; paired edits where valid."""
    rows, edits, edited = [], [], []
    for sc in scenes:
        for t in (*EVAL_SEEN, dcfg["held_out_template"]):
            q = make_question(sc, t, gcfg, make_rng(dcfg["seed_namespace"], "evalq", sc["scene_id"], t),
                              f"{sc['scene_id']}_{t}", shortcuts)
            rows.append(q)
            base = {**sc, "scene_id": q["qid"]}
            pair = make_paired_edits(base, dsl.from_dict(q["program"]), gcfg, make_rng(dcfg["seed_namespace"], "edit", q["qid"]))
            if pair is None:
                continue
            edited += [pair["relevant"], pair["irrelevant"]]
            edits.append({"qid": q["qid"], "scene_id": sc["scene_id"], "template": t, "question": q["question"],
                          "params": q["params"], "answers": pair["answers"],
                          "relevant_scene": pair["relevant"]["scene_id"], "irrelevant_scene": pair["irrelevant"]["scene_id"]})
    return rows, edits, edited


def held_out_eval(scenes, template, per_scene, dcfg, gcfg, eval_shortcuts, with_edits=True):
    """Stage 6c: `per_scene` held-out questions on each dev eval scene, each with its what-if shortcut score and paired edits.
    Identical repeated questions on one scene are dropped. -> (questions, edit records, edited scenes). Dev scenes only."""
    rows, edits, edited = [], [], []
    for sc in scenes:
        seen = set()
        for j in range(per_scene):
            q = make_question(sc, template, gcfg, make_rng(dcfg["seed_namespace"], "evalq", sc["scene_id"], template, j),
                              f"{sc['scene_id']}_{template}_{j}", [])
            if q["question"] in seen:
                continue
            seen.add(q["question"])
            q.update(score_what_if(q, sc, eval_shortcuts))
            rows.append(q)
            if not with_edits:                      # Stage 8a: originals only, no edit search
                continue
            base = {**sc, "scene_id": q["qid"]}
            pair = make_paired_edits(base, dsl.from_dict(q["program"]), gcfg, make_rng(dcfg["seed_namespace"], "edit", q["qid"]))
            if pair is None:
                continue
            edited += [pair["relevant"], pair["irrelevant"]]
            edits.append({"qid": q["qid"], "scene_id": sc["scene_id"], "template": template, "question": q["question"],
                          "params": q["params"], "answers": pair["answers"],
                          "relevant_scene": pair["relevant"]["scene_id"], "irrelevant_scene": pair["irrelevant"]["scene_id"]})
    return rows, edits, edited
