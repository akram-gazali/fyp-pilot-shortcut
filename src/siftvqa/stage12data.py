"""Stage 12A data (PROTOCOL.md "Stage 12" and its clarifications): case-targeted compare_cs scenes, their questions and paired edits.
Pure Python, no model.

Every scene is BUILT for its case. For a target colour C, target shape S1, comparison shape S2 and third shape S3:
  target          (C, S1)            c1 objects
  shape2          (any colour, S2)   c2 objects
  shape-only      (not C, S1)        "same-shape-only" distractor; when present, at least max(1, c2 - c1 + 1) of them
  colour-only     (C, not S1)        "same-colour-only" distractor (C shape2 objects and/or (C, S3)); at least max(1, c2 - c1 + 1)
  filler          (not C, S3)
so in B2-B5 "present" is exactly "the drop-colour (or drop-shape) what-if flips the answer"."""
import random
from collections import Counter

from . import dsl
from .edits import make_paired_edits
from .eval_shortcuts import score_what_if
from .executor import answer_to_str, execute
from .leakage import scene_hash
from .scene import BOUND
from .seeding import make_rng
from .templates import WORDINGS, build_program, question_text, wording_answer, wording_text

BANNER = "TEST STUDY (Stage 12A)"
CASES = ("B1_gt", "B2_eq", "B3_lt", "B4_lt0", "B5_zero")
SPLIT_LETTER = {"dev": "d", "test": "t"}
FLAG_RULES = {"drop_color": "cmp_left_ignore_color", "drop_shape": "cmp_left_ignore_shape"}


def case_of(c1, c2):
    if c1 > c2:
        return "B1_gt"
    if c1 == c2:
        return "B2_eq" if c1 else "B5_zero"
    return "B3_lt" if c1 else "B4_lt0"


def sub_of(c1, c2):
    """near / far for B1, k for B2, None otherwise."""
    case = case_of(c1, c2)
    if case == "B1_gt":
        return "near" if c1 - c2 == 1 else "far"
    return f"k{c1}" if case == "B2_eq" else None


def _split_evenly(n, values):
    """n items over `values` as evenly as possible (the first values take the remainder)."""
    q, r = divmod(n, len(values))
    return {v: q + (i < r) for i, v in enumerate(values)}


def total_multiset(b2_k):
    """The one multiset of total object counts used by every case, set by B2: k=1 over 3..8, k=2 over 4..8, k=3 over 6..8."""
    by_k = {1: _split_evenly(b2_k[0], range(3, 9)), 2: _split_evenly(b2_k[1], range(4, 9)), 3: _split_evenly(b2_k[2], range(6, 9))}
    return by_k, sum((Counter(v) for v in by_k.values()), Counter())


def need_objects(c1, c2, shape_only, colour_only):
    """Smallest total that can hold these counts with these distractors."""
    n = c1 + c2
    want = max(1, c2 - c1 + 1)
    if shape_only:
        n += want
    if colour_only:
        n += max(0, want - c2)          # C-coloured shape2 objects count as colour-only; the rest are extra (C, S3) objects
    return n


def _pairs(case):
    return {"B3_lt": [(1, 2), (1, 3), (2, 3)], "B4_lt0": [(0, 1), (0, 2), (0, 3)], "B5_zero": [(0, 0)]}[case]


def _pick_pair(pairs, n, rng):
    """From the pairs that can hold both distractors at total n; if none can, from those that fit at all."""
    full = [p for p in pairs if need_objects(*p, True, True) <= n]
    return rng.choice(full or [p for p in pairs if sum(p) <= n])


def count_slots(case, b2_k, rng):
    """-> list of (total, c1, c2), one per scene of the case."""
    by_k, totals = total_multiset(b2_k)
    per_case = sum(b2_k)
    if case == "B2_eq":
        return [(n, k, k) for k, ns in by_k.items() for n, m in ns.items() for _ in range(m)]
    pool = list(totals.elements())
    rng.shuffle(pool)
    if case != "B1_gt":
        return [(n, *_pick_pair(_pairs(case), n, rng)) for n in pool]
    # B1: half near (c2 = 1, 2, 3 split like B2's k), half far; the largest requirements take totals first
    near = _split_evenly(per_case // 2, (1, 2, 3))
    out = []
    for c2 in (3, 2, 1):
        fit = [i for i, n in enumerate(pool) if n >= 2 * c2 + 1]
        take = set(rng.sample(fit, near[c2]))
        out += [(pool[i], c2 + 1, c2) for i in sorted(take)]
        pool = [n for i, n in enumerate(pool) if i not in take]
    for n in pool:
        far = [(c1, c2) for c1 in range(2, 6) for c2 in range(0, 4) if c1 - c2 >= 2 and c1 + c2 <= n]
        c2 = rng.choice(sorted({p[1] for p in far}))
        out.append((n, rng.choice([p for p in far if p[1] == c2])[0], c2))
    return out


def assign_distractors(slots, rng, tries=200):
    """(shape_only, colour_only) per slot: each of the four combinations in exactly a quarter of the case (so each kind in half),
    as close to half as possible inside every total, never where it cannot fit."""
    combos = [(False, False), (False, True), (True, False), (True, True)]
    quota0 = _split_evenly(len(slots), combos)
    feasible = [[c for c in combos if need_objects(s[1], s[2], *c) <= s[0]] for s in slots]
    for _ in range(tries):
        quota, used, out = dict(quota0), Counter(), [None] * len(slots)
        order = sorted(range(len(slots)), key=lambda i: (len(feasible[i]), rng.random()))
        for i in order:
            open_ = [c for c in feasible[i] if quota[c]]
            if not open_:
                break
            n = slots[i][0]
            out[i] = min(open_, key=lambda c: (used[n, "s", c[0]] + used[n, "c", c[1]], -quota[c], rng.random()))
            quota[out[i]] -= 1
            used[n, "s", out[i][0]] += 1
            used[n, "c", out[i][1]] += 1
        if all(o is not None for o in out):
            return out
    raise RuntimeError("could not place the distractor quotas")


def plan(split, cfg, rng):
    """-> list of scene specs (case, total, c1, c2, shape_only, colour_only) of one split, shuffled."""
    specs = []
    for case in CASES:
        slots = count_slots(case, cfg["b2_k"][split], rng)
        assert len(slots) == cfg["per_case"][split]
        for (n, c1, c2), (so, co) in zip(slots, assign_distractors(slots, rng)):
            specs.append({"case": case, "total": n, "c1": c1, "c2": c2, "shape_only": so, "colour_only": co})
    rng.shuffle(specs)
    return specs


def attributes(spec, gcfg, rng):
    """(params, [(colour, shape), ...]) of one scene: the target and a list of exactly spec['total'] objects."""
    c = rng.choice(gcfg["colors"])
    s1, s2, s3 = rng.sample(gcfg["shapes"], 3)
    weights = gcfg["palette"]["n_colors"]
    n_other = rng.choices([1, 2], [weights[2], weights[3]])[0]          # 2 or 3 colours in the scene, as the generator weights them
    others = rng.sample([x for x in gcfg["colors"] if x != c], n_other)
    n, c1, c2, so, co = (spec[k] for k in ("total", "c1", "c2", "shape_only", "colour_only"))
    want = max(1, c2 - c1 + 1)
    room = n - need_objects(c1, c2, so, co)
    n_shape2_c = 0
    if co:          # how many of the c2 shape2 objects are coloured C; the rest of the requirement is met by (C, S3)
        n_shape2_c = rng.randint(max(0, min(c2, want) - room), c2)
    extra_min = [(c, s3)] * max(0, want - n_shape2_c) if co else []
    shape_min = [(rng.choice(others), s1) for _ in range(want)] if so else []
    objs = [(c, s1)] * c1 + [(c, s2)] * n_shape2_c + [(rng.choice(others), s2) for _ in range(c2 - n_shape2_c)] + shape_min + extra_min
    kinds = ["filler"] + (["shape"] if so else []) + (["colour"] if co else [])
    while len(objs) < n:
        kind = rng.choice(kinds)
        objs.append((c, s3) if kind == "colour" else (rng.choice(others), s1 if kind == "shape" else s3))
    assert len(objs) == n
    return {"color": c, "shape_a": s1, "shape_b": s2}, objs


def place_objects(attrs, gcfg, rng, scene_id):
    """Sizes and positions by the generator's placement rule (scene.sample_scene), in a random object order."""
    W, (lo, hi) = gcfg["image_size"], gcfg["size_range"]
    attrs = list(attrs)
    rng.shuffle(attrs)
    for _scene_try in range(100):
        objs = []
        for color, shape in attrs:
            for _attempt in range(1000):
                size = rng.randint(lo, hi)
                x = rng.randint(int(BOUND * size) + 1, W - int(BOUND * size) - 2)
                y = rng.randint(int(BOUND * size) + 1, W - int(BOUND * size) - 2)
                if all((x - o["x"]) ** 2 + (y - o["y"]) ** 2 >= (BOUND * (size + o["size"]) + gcfg["placement_margin"]) ** 2 for o in objs):
                    break
            else:
                break
            objs.append({"id": len(objs), "shape": shape, "color": color, "x": x, "y": y, "size": size})
        if len(objs) == len(attrs):
            return {"scene_id": scene_id, "image_size": W, "objects": objs}
    raise RuntimeError(f"could not place {len(attrs)} objects")


def programs(params):
    """The compare_cs program and the two count programs (existing templates and question text)."""
    return (build_program("compare_cs", params),
            build_program("count_cs", {"color": params["color"], "shape": params["shape_a"]}),
            build_program("count_s", {"shape": params["shape_b"]}))


def question_rows(scene, params, spec, split, what_if):
    """Seven rows per scene: the five wordings and the two count questions."""
    cmp_prog, c1_prog, c2_prog = programs(params)
    c1, c2 = execute(c1_prog, scene), execute(c2_prog, scene)
    assert (c1, c2) == (spec["c1"], spec["c2"]) and case_of(c1, c2) == spec["case"], (scene["scene_id"], c1, c2, spec)
    probe = {"template": "compare_cs", "program": dsl.to_dict(cmp_prog), "answer": answer_to_str(execute(cmp_prog, scene))}
    flags = score_what_if(probe, scene, what_if)["what_if_d_per_shortcut"]
    meta = {"scene_id": scene["scene_id"], "split": split, "case": spec["case"], "sub": sub_of(c1, c2), "c1": c1, "c2": c2,
            "n_objects": len(scene["objects"]), "shape_only": spec["shape_only"], "colour_only": spec["colour_only"],
            "flag_drop_color": flags[FLAG_RULES["drop_color"]], "flag_drop_shape": flags[FLAG_RULES["drop_shape"]]}
    rows = []
    for w in WORDINGS:
        rows.append({**meta, "qid": f"{scene['scene_id']}_{w}", "kind": w, "template": "compare_cs", "params": params,
                     "question": wording_text(w, cmp_prog), "answer": wording_answer(w, c1, c2)})
    for kind, template, prog, ans in (("count_c1", "count_cs", c1_prog, c1), ("count_c2", "count_s", c2_prog, c2)):
        p = {"color": params["color"], "shape": params["shape_a"]} if template == "count_cs" else {"shape": params["shape_b"]}
        rows.append({**meta, "qid": f"{scene['scene_id']}_{kind}", "kind": kind, "template": template, "params": p,
                     "question": question_text(prog), "answer": str(ans)})
    assert rows[0]["answer"] == probe["answer"]
    return rows


def edit_record(scene, params, pair):
    """One record per test scene: the two edits, the w_more answers, and the case each edit lands in."""
    _cmp, c1_prog, c2_prog = programs(params)
    out = {"scene_id": scene["scene_id"], "qid": f"{scene['scene_id']}_w_more"}
    for name in ("relevant", "irrelevant"):
        sc = pair[name]
        c1, c2 = execute(c1_prog, sc), execute(c2_prog, sc)
        out[name] = {"scene_id": sc["scene_id"], "kind": sc["edit"]["kind"], "edit": sc["edit"], "c1": c1, "c2": c2,
                     "case": case_of(c1, c2), "sub": sub_of(c1, c2), "answer": pair["answers"][name]}
    return out


def build_split(split, cfg, gcfg, what_if, forbidden, redrawn=None):
    """-> (scenes, question rows, edit records, edited scenes). `forbidden` holds every hash used before and is updated in place with
    every original and edited scene made here; `redrawn` collects the hashes that forced a new draw. Scenes get their case in shuffled order,
    so an id says nothing about its case."""
    ns = cfg["seed_namespace"]
    specs = plan(split, cfg, make_rng(ns, gcfg["seed"], split, "plan"))
    scenes, rows, edits, edited = [], [], [], []
    for i, spec in enumerate(specs):
        sid = f"s12{SPLIT_LETTER[split]}{i:05d}"
        for attempt in range(200):
            rng = make_rng(ns, gcfg["seed"], split, "scene", i, attempt)
            params, attrs = attributes(spec, gcfg, rng)
            scene = place_objects(attrs, gcfg, rng, sid)
            h = scene_hash(scene)
            if h in forbidden:
                if redrawn is not None:
                    redrawn.add(h)
                continue
            pair = None
            if split == "test":
                base = {**scene, "scene_id": f"{sid}_w_more"}
                pair = make_paired_edits(base, programs(params)[0], gcfg, make_rng(ns, gcfg["seed"], split, "edit", i, attempt))
                if pair is None:
                    continue
                hs = [scene_hash(pair[k]) for k in ("relevant", "irrelevant")]
                if len({h, *hs}) != 3 or forbidden.intersection(hs):
                    if redrawn is not None:
                        redrawn.update(forbidden.intersection(hs))
                    continue
                forbidden.update(hs)
                edits.append(edit_record(scene, params, pair))
                edited += [pair["relevant"], pair["irrelevant"]]
            forbidden.add(h)
            scenes.append(scene)
            rows += question_rows(scene, params, spec, split, what_if)
            break
        else:
            raise RuntimeError(f"no valid scene for {sid}: {spec}")
    return scenes, rows, edits, edited


def cta_subset(rows, cfg):
    """count_then_answer scenes: `per_case` per case, stratified by B1 near/far and B2 k. -> sorted scene ids."""
    per = cfg["count_then_answer"]["per_case"]
    base = [r for r in rows if r["kind"] == "w_more"]
    out = []
    for case in CASES:
        mine = sorted((r for r in base if r["case"] == case), key=lambda r: r["scene_id"])
        rng = random.Random(f"{cfg['seed_namespace']}-cta-{case}")
        subs = sorted({r["sub"] for r in mine}, key=str)
        for sub, m in _split_evenly(per, subs).items():
            out += [r["scene_id"] for r in rng.sample([r for r in mine if r["sub"] == sub], m)]
    return sorted(out)


def cta_prompt(row):
    """The count_then_answer prompt for a w_more row: the question, then the instruction."""
    cmp_prog = programs(row["params"])[0]
    a, b = (question_text(dsl.Count(p.child))[len("How many "):-len(" are there?")] for p in (cmp_prog.left, cmp_prog.right))
    return f"{row['question']} Count the {a}, count the {b}, then answer yes or no.", a, b
