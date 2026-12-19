"""Stage 11a (DEV / PILOT ONLY, PROTOCOL.md "Stage 11a (dev): headroom pilot"): compositional splits C, R and Q. Pure Python, CPU.

C  count_cs with some colour+shape pairs never asked in training.   R  "Is there a A object to the left of a B object?" with some ordered colour
pairs never asked.   Q  count with a colour filter + exists with a shape filter in training; count with a shape filter + exists with a colour filter held out.
Only the QUESTIONS are held out. Every group below is one question per scene.
"""
from statistics import median

from . import dsl
from .executor import answer_to_str, execute
from .leakage import scene_hash
from .scene import sample_scene
from .seeding import make_rng
from .templates import build_program, question_text, sample_params

BANNER = "DEV / PILOT ONLY - NOT RESULTS (Stage 11a: headroom pilot, compositional splits)"
COUNT_CLASSES = [str(i) for i in range(6)]
YESNO = ["yes", "no"]


def held_cs_pairs(cfg):
    return {tuple(p) for p in cfg["held_cs"]}


def r_pair_is_held(cfg, a, b):
    colors = cfg["colors"]
    return (colors.index(b) - colors.index(a)) % len(colors) in cfg["r_held_offsets"]


def _cs_all(cfg):
    return {(c, s) for c in cfg["colors"] for s in cfg["shapes"]}


def _r_all(cfg):
    return {(a, b) for a in cfg["colors"] for b in cfg["colors"] if a != b}


def groups(cfg):
    """group name -> (template, allowed parameter tuples or None). Pool scenes use the *_seen and *_all groups, eval scenes the *_seen and *_held ones."""
    cs, held_cs = _cs_all(cfg), held_cs_pairs(cfg)
    r, held_r = _r_all(cfg), {(a, b) for a, b in _r_all(cfg) if r_pair_is_held(cfg, a, b)}
    return {"C_seen": ("count_cs", cs - held_cs), "C_held": ("count_cs", held_cs), "C_all": ("count_cs", None),
            "R_seen": ("left_cc", r - held_r), "R_held": ("left_cc", held_r), "R_all": ("left_cc", None),
            "count_c": ("count_c", None), "count_s": ("count_s", None), "exists_c": ("exists_c", None), "exists_s": ("exists_s", None)}


POOL_GROUPS = ("C_seen", "C_all", "R_seen", "R_all", "count_c", "count_s", "exists_c", "exists_s")
EVAL_GROUPS = ("C_seen", "C_held", "R_seen", "R_held", "count_c", "count_s", "exists_c", "exists_s")


def cov_scenes(gcfg, namespace, kind, n, forbidden):
    """n scenes unlike every hash in `forbidden` (updated in place). Ids: c##### (training pool), v##### (evaluation)."""
    prefix = {"pool": "c", "eval": "v"}[kind]
    out, i = [], 0
    while len(out) < n:
        sc = sample_scene(gcfg, make_rng(namespace, gcfg["seed"], kind, i), f"{prefix}{len(out):05d}")
        i += 1
        h = scene_hash(sc)
        if h in forbidden:
            continue
        forbidden.add(h)
        out.append(sc)
    return out


def question_rows(scenes, kind, cfg, gcfg):
    """One question per scene and group. -> rows with qid '<scene>_<group>', group, template, params, question, answer, n_objects."""
    gs, names, rows = groups(cfg), (POOL_GROUPS if kind == "pool" else EVAL_GROUPS), []
    for sc in scenes:
        for g in names:
            template, allowed = gs[g]
            params = sample_params(template, sc, {**gcfg}, make_rng(cfg["seed_namespace"], "q", kind, sc["scene_id"], g), allowed)
            prog = build_program(template, params)
            rows.append({"qid": f"{sc['scene_id']}_{g}", "scene_id": sc["scene_id"], "group": g, "template": template, "params": params,
                         "program": dsl.to_dict(prog), "question": question_text(prog), "answer": answer_to_str(execute(prog, sc)),
                         "n_objects": len(sc["objects"])})
    return rows


def even_quotas(n, classes):
    """n spread as evenly as possible over classes; the remainder goes to the first classes."""
    base, extra = divmod(n, len(classes))
    return {c: base + (1 if i < extra else 0) for i, c in enumerate(classes)}


def class_list(group_template):
    return COUNT_CLASSES if group_template.startswith("count") else YESNO


def supply(rows, n):
    """Available / needed per answer class for a draw of n rows from `rows` (one answer kind)."""
    classes = class_list(rows[0]["template"])
    q = even_quotas(n, classes)
    have = {c: sum(r["answer"] == c for r in rows) for c in classes}
    return {c: (round(have[c] / q[c], 2) if q[c] else None) for c in classes}, have, q


def draw(rows, n, rng, what, min_multiple=1.0):
    """Exactly even_quotas(n, classes) rows by answer class, random within each class. Raises when a class is too thin."""
    classes = class_list(rows[0]["template"])
    quotas = even_quotas(n, classes)
    out = []
    for c in classes:
        pool = sorted((r for r in rows if r["answer"] == c), key=lambda r: r["qid"])
        if len(pool) < quotas[c] * min_multiple:
            raise ValueError(f"{what}: answer {c!r} has {len(pool)} candidates, needs {quotas[c]} x {min_multiple} (raise the scene count)")
        out += rng.sample(pool, quotas[c])
    return sorted(out, key=lambda r: r["qid"])


def train_spec(split, arm, cfg):
    """[(group, n)] for one split and arm. Random: the training part only; oracle: a pool that includes the held-out combinations."""
    n = cfg["n_train"]
    if split == "C":
        return [("C_seen" if arm == "random" else "C_all", n)]
    if split == "R":
        return [("R_seen" if arm == "random" else "R_all", n)]
    if arm == "random":
        return [("count_c", n // 2), ("exists_s", n // 2)]
    return [(g, n // 4) for g in ("count_c", "count_s", "exists_c", "exists_s")]


def select_training(pool_rows, split, arm, seed, cfg):
    by_group = {}
    for r in pool_rows:
        by_group.setdefault(r["group"], []).append(r)
    out = []
    for g, n in train_spec(split, arm, cfg):
        rng = make_rng(cfg["seed_namespace"], "select", split, arm, seed, g)
        out += draw(by_group[g], n, rng, f"{split} {arm} {g}", cfg["min_supply_multiple"])
    return [r["qid"] for r in sorted(out, key=lambda r: r["qid"])]


def eval_spec(split, side):
    """[(group, share of n_eval_per_side)]: ID items use combinations seen in training, held-out items the unseen ones."""
    if split in ("C", "R"):
        return [(f"{split}_{'seen' if side == 'id' else 'held'}", 1.0)]
    return [("count_c" if side == "id" else "count_s", 0.5), ("exists_s" if side == "id" else "exists_c", 0.5)]


def _scene_no(qid):
    return int(qid[1:6])


def select_eval(eval_rows, split, cfg):
    """-> {'id': [rows], 'held': [rows]}. ID items come from even-numbered scenes and held-out items from odd-numbered ones, so no scene is used on both sides."""
    out = {}
    for side, parity in (("id", 0), ("held", 1)):
        rows = []
        for g, share in eval_spec(split, side):
            cand = [r for r in eval_rows if r["group"] == g and _scene_no(r["qid"]) % 2 == parity]
            rows += draw(cand, int(round(cfg["n_eval_per_side"] * share)), make_rng(cfg["seed_namespace"], "eval", split, side, g), f"eval {split} {side} {g}")
        out[side] = rows
    return out


def coverage(rows, split, cfg):
    """How evenly the training examples cover the seen combinations (non-gating): combinations covered, examples per combination (min, median, max, zeros)."""
    if split == "C":
        seen = sorted(_cs_all(cfg) - held_cs_pairs(cfg))
        key = lambda r: (r["params"]["color"], r["params"]["shape"])
    elif split == "R":
        seen = sorted((a, b) for a, b in _r_all(cfg) if not r_pair_is_held(cfg, a, b))
        key = lambda r: (r["params"]["color_a"], r["params"]["color_b"])
    else:
        seen = sorted([("count_c", c) for c in cfg["colors"]] + [("exists_s", s) for s in cfg["shapes"]])
        key = lambda r: (r["template"], r["params"].get("color") or r["params"].get("shape"))
    n = {c: 0 for c in seen}
    for r in rows:
        if key(r) in n:
            n[key(r)] += 1
    v = sorted(n.values())
    return {"seen_combinations": len(seen), "covered": sum(x > 0 for x in v), "none": sum(x == 0 for x in v),
            "min": v[0], "median": median(v), "max": v[-1]}


# ---------------------------------------------------------------- scoring
def _bal_acc(pairs):
    """Balanced accuracy of yes/no (truth, answer) pairs: mean of the per-answer accuracies, in points."""
    accs = []
    for t in YESNO:
        sub = [a == t for tr, a in pairs if tr == t]
        if sub:
            accs.append(100 * sum(sub) / len(sub))
    return sum(accs) / len(accs) if accs else None


def _score(pairs, template):
    if not pairs:
        return None
    if template.startswith("count"):
        return 100 * sum(tr == a for tr, a in pairs) / len(pairs)
    return _bal_acc(pairs)


def _chance(truths, template):
    if template.startswith("count"):
        return 100 * max(truths.count(c) for c in set(truths)) / len(truths)
    return 50.0


def score_split(items, answers):
    """items: dicts with key, side ('id' | 'held' | 'blind'), template, truth. Split score of a side = the mean of its question types' scores
    (yes/no: balanced accuracy, counts: plain accuracy). chance = the held-out side's types' chances (best constant answer for counts, 50 for yes/no)."""
    per_type, chance = {}, {}
    for side in ("id", "held", "blind"):
        rows = [i for i in items if i["side"] == side]
        for t in sorted({i["template"] for i in rows}):
            sub = [i for i in rows if i["template"] == t]
            per_type.setdefault(side, {})[t] = round(_score([(i["truth"], answers[i["key"]]) for i in sub], t), 2)
            if side == "held":
                chance[t] = round(_chance([i["truth"] for i in sub], t), 2)
    side_score = lambda s: round(sum(per_type[s].values()) / len(per_type[s]), 2) if s in per_type else None
    out = {"id": side_score("id"), "held": side_score("held"), "blind": side_score("blind"), "per_type": per_type,
           "chance_per_type": chance, "chance": round(sum(chance.values()) / len(chance), 2)}
    out["gap"] = None if out["id"] is None or out["held"] is None else round(out["id"] - out["held"], 2)
    return out
