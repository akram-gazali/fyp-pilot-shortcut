"""Stage 12B data (PROTOCOL.md "Stage 12", amendment 2 and the 12B clarifications): the evaluation scenes and, per seed, the training
examples of the four arms. Pure Python, no model. Stage 12A's builder (stage12data) is reused and unchanged.

A compare_cs scene is described by its ROLE COUNTS relative to the question (target colour C, target shape S1, comparison shape S2):
  T (C,S1)   C2 (C,S2)   O2 (other,S2)   SH (other,S1)   C3 (C,S3)   F (other,S3)
so c1 = T, c2 = C2 + O2, the same-shape-only distractors are SH and the same-colour-only ones C2 + C3."""
from collections import Counter

from . import dsl
from . import stage12data as s12
from .devdata import make_question
from .edits import IRR_KINDS, REL_KINDS, candidate_edits, make_paired_edits
from .executor import answer_to_str, execute
from .leakage import scene_hash
from .scene import sample_scene
from .seeding import make_rng
from .templates import build_program, question_text, wording_answer, wording_text

BANNER = "DEV / PILOT ONLY - NOT RESULTS (Stage 12B: pair-training pilot)"
ARMS = ("matched_random", "group_balanced", "matched_unpaired", "sift_pairs")
ROLES = ("T", "C2", "O2", "SH", "C3", "F")
COMBOS = [(False, False), (False, True), (True, False), (True, True)]          # (flag_drop_color, flag_drop_shape) = 12A order
ATTEMPTS = 2000


class Unfillable(RuntimeError):
    """A slot the rules cannot fill. The build stops; no rule is loosened."""


class Hashes:
    """Every scene content used so far. `redrawn` records the earlier hashes that forced a new draw."""

    def __init__(self, forbidden, earlier=()):
        self.used, self.earlier, self.redrawn = set(forbidden), set(earlier), set()

    def take(self, *scenes):
        hs = [scene_hash(s) for s in scenes]
        if len(set(hs)) != len(hs) or self.used.intersection(hs):
            self.redrawn.update(self.earlier.intersection(hs))
            return False
        self.used.update(hs)
        return True


def _cs(params):
    return s12.programs(params)[0]


def role_of(obj, params):
    c = obj["color"] == params["color"]
    if obj["shape"] == params["shape_a"]:
        return "T" if c else "SH"
    if obj["shape"] == params["shape_b"]:
        return "C2" if c else "O2"
    return "C3" if c else "F"


def roles(scene, params):
    got = Counter(role_of(o, params) for o in scene["objects"])
    return {r: got[r] for r in ROLES}


def counts(r):
    return r["T"], r["C2"] + r["O2"]


def flags_of(r):
    """(flag_drop_color, flag_drop_shape) from the counts; question_rows computes the same with the what-if rules and they are asserted equal."""
    c1, c2 = counts(r)
    return (c1 <= c2 and c1 + r["SH"] > c2, c1 <= c2 and c1 + r["C2"] + r["C3"] > c2)


def presence(r):
    return (r["SH"] > 0, r["C2"] + r["C3"] > 0)


def keeps_rule(r, combo):
    """12A: in B2-B5 a distractor kind is either flagged or absent, and must match the assigned combination. B1 (never flagged) matches the
    assigned presence."""
    c1, c2 = counts(r)
    if c1 > c2:
        return presence(r) == combo
    return flags_of(r) == combo and presence(r) == combo


def is_near(r):
    c1, c2 = counts(r)
    return c1 - c2 == 1 and c2 in (1, 2, 3) and c1 <= 5


def case_sub(r):
    c1, c2 = counts(r)
    return s12.case_of(c1, c2), s12.sub_of(c1, c2)


def build_roles(r, gcfg, rng, scene_id):
    """A new scene with exactly these role counts: new colour, shapes, other colours and positions."""
    c = rng.choice(gcfg["colors"])
    s1, s2, s3 = rng.sample(gcfg["shapes"], 3)
    weights = gcfg["palette"]["n_colors"]
    others = rng.sample([x for x in gcfg["colors"] if x != c], rng.choices([1, 2], [weights[2], weights[3]])[0])
    shape = {"T": s1, "C2": s2, "O2": s2, "SH": s1, "C3": s3, "F": s3}
    objs = [(c if role in ("T", "C2", "C3") else rng.choice(others), shape[role]) for role in ROLES for _ in range(r[role])]
    return {"color": c, "shape_a": s1, "shape_b": s2}, s12.place_objects(objs, gcfg, rng, scene_id)


def anchor(spec, gcfg, rng, scene_id, exception=False):
    """A scene built as in 12A for spec = (total, c1, c2, shape_only, colour_only). exception (amendment 2 addition): an unflagged-for-drop_shape
    B3 image of a relevant pair holds exactly one C-coloured S2 object and no (C, S3)."""
    params, objs = s12.attributes(spec, gcfg, rng)
    if exception:
        assert not spec["colour_only"] and spec["c2"] >= 2
        i = next(i for i, (colour, shape) in enumerate(objs) if shape == params["shape_b"] and colour != params["color"])
        objs[i] = (params["color"], params["shape_b"])
    return params, s12.place_objects(objs, gcfg, rng, scene_id)


# ------------------------------------------------------------------ slots
def totals_for(n_slots, rng):
    """Total object counts: the multiset 12A uses, for a case of n_slots scenes."""
    by_k = s12._split_evenly(n_slots, (0, 1, 2))
    _by, totals = s12.total_multiset([by_k[0], by_k[1], by_k[2]])
    out = list(totals.elements())
    rng.shuffle(out)
    return out


def b1_slots(n_near, n_far, rng):
    """-> (near, far) lists of (total, c1, c2); near c2 = 1, 2, 3 evenly (as 12A)."""
    pool = totals_for(n_near + n_far, rng)
    near = []
    for c2, m in reversed(list(s12._split_evenly(n_near, (1, 2, 3)).items())):
        take = set(rng.sample([i for i, n in enumerate(pool) if n >= 2 * c2 + 1], m))
        near += [(pool[i], c2 + 1, c2) for i in sorted(take)]
        pool = [n for i, n in enumerate(pool) if i not in take]
    far = []
    for n in pool[:n_far]:
        options = [(c1, c2) for c1 in range(2, 6) for c2 in range(0, 4) if c1 - c2 >= 2 and c1 + c2 <= n]
        c2 = rng.choice(sorted({p[1] for p in options}))
        far.append((n, rng.choice([p for p in options if p[1] == c2])[0], c2))
    return near, far


def diff_one_b3(n_slots, rng):
    """B3 slots of relevant pairs: c2 = c1 + 1, the only B3 images one edit away from B1_near."""
    return [(n, *s12._pick_pair([(1, 2), (2, 3)], n, rng)) for n in totals_for(n_slots, rng)]


def with_distractors(slots, rng):
    try:
        combos = s12.assign_distractors(slots, rng)
    except RuntimeError as e:
        raise Unfillable(f"distractor flags cannot be balanced over {Counter(slots)}") from e
    return [{"total": n, "c1": c1, "c2": c2, "shape_only": so, "colour_only": co} for (n, c1, c2), (so, co) in zip(slots, combos)]


def group_specs(comp, rng):
    """Specs of an evaluation or group_balanced composition {near, far, b2_k, B3_lt, B4_lt0, B5_zero}, flags balanced per case."""
    near, far = b1_slots(comp["near"], comp["far"], rng)
    specs = []
    for case in s12.CASES:
        if case == "B1_gt":
            slots = near + far
        elif case == "B2_eq":
            slots = s12.count_slots(case, comp["b2_k"], rng)
        else:
            slots = s12.count_slots(case, list(s12._split_evenly(comp[case], (0, 1, 2)).values()), rng)
        specs += [{**s, "case": case} for s in with_distractors(slots, rng)]
    rng.shuffle(specs)
    return specs


# ------------------------------------------------------------------ examples
def example(scene, template, params):
    prog = build_program(template, params)
    return {"qid": f"{scene['scene_id']}_{template}", "scene_id": scene["scene_id"], "template": template, "params": params,
            "question": question_text(prog), "answer": answer_to_str(execute(prog, scene))}


def compare_example(scene, params, **extra):
    r = roles(scene, params)
    c1, c2 = counts(r)
    case, sub = case_sub(r)
    color, shape = flags_of(r)
    return {**example(scene, "compare_cs", params), "case": case, "sub": sub, "c1": c1, "c2": c2, "n_objects": len(scene["objects"]),
            "flag_drop_color": color, "flag_drop_shape": shape, "roles": r, **extra}


def assert_flags(ex, scene, what_if):
    """The stored flags are the drop_color / drop_shape what-if rules themselves."""
    from .eval_shortcuts import score_what_if
    probe = {"template": "compare_cs", "program": dsl.to_dict(_cs(ex["params"])), "answer": ex["answer"]}
    got = score_what_if(probe, scene, what_if)["what_if_d_per_shortcut"]
    want = (got[s12.FLAG_RULES["drop_color"]], got[s12.FLAG_RULES["drop_shape"]])
    assert (ex["flag_drop_color"], ex["flag_drop_shape"]) == tuple(map(bool, want)), (ex["scene_id"], ex["roles"], got)


# ------------------------------------------------------------------ pairs
def sides(slot):
    """The sides a relevant pair of this "no" slot can be built from (values of from_near). Two slot shapes have only one: a k = 1 tie of 8
    objects with no distractor has no edit TO B1_near (nothing can be added), and a k = 1 tie of 3 objects with no distractor has no edit FROM
    B1_near (nothing can be removed)."""
    bare_k1 = slot["c1"] == slot["c2"] == 1 and not slot["shape_only"] and not slot["colour_only"]
    if bare_k1 and slot["total"] == 8:
        return (True,)
    if bare_k1 and slot["total"] == 3:
        return (False,)
    return (False, True)


def assign_sides(slots, rng):
    """from_near per slot: exactly half each way (amendment: half the pairs start from the B1_near image), one-sided slots first."""
    n_near = len(slots) // 2
    out = [sides(s)[0] if len(sides(s)) == 1 else None for s in slots]
    free = [i for i, x in enumerate(out) if x is None]
    need = n_near - out.count(True)
    if not 0 <= need <= len(free):
        raise Unfillable(f"cannot start exactly half of the relevant pairs from B1_near: {Counter(out)}")
    near = set(rng.sample(free, need))
    return [x if x is not None else i in near for i, x in enumerate(out)]


def _choose_edit(scene, rng, gcfg, kinds, keep):
    """One single-object edit that satisfies keep(new scene): kind uniform among the feasible kinds, then an edit of that kind."""
    by_kind = {}
    for kind, new in candidate_edits(scene, gcfg, rng):
        if kind in kinds and keep(new):
            by_kind.setdefault(kind, []).append(new)
    return rng.choice(by_kind[rng.choice(sorted(by_kind))]) if by_kind else None


def relevant_pair(slot, from_near, gcfg, hashes, key, sid):
    """slot: the "no" image (B2 or B3) with its flags. from_near: the B1_near image is built first and edited into the "no" image, otherwise the
    reverse. -> (params, near scene, no scene)."""
    case, combo = s12.case_of(slot["c1"], slot["c2"]), (slot["shape_only"], slot["colour_only"])
    exception = case == "B3_lt" and not combo[1]

    def is_no(new, params):
        r = roles(new, params)
        c1, c2 = counts(r)
        if (s12.case_of(c1, c2) != case) or c2 > 5 or (case == "B2_eq" and c1 != slot["c1"]) or (case == "B3_lt" and c2 - c1 != 1):
            return False
        if exception:          # flags from the rules, plus the exact composition the exception allows
            return flags_of(r) == combo and r["C2"] == 1 and r["C3"] == 0 and presence(r)[0] == combo[0]
        return keeps_rule(r, combo)

    for attempt in range(ATTEMPTS):
        rng = make_rng(*key, attempt)
        if from_near:
            c2 = slot["c1"] if case == "B3_lt" else rng.choice([k for k in (slot["c1"], slot["c1"] - 1) if 1 <= k <= 3])
            spec = {"c1": c2 + 1, "c2": c2, "shape_only": combo[0], "colour_only": combo[1]}
            spec["total"] = max(slot["total"], s12.need_objects(c2 + 1, c2, *combo))
            if spec["total"] > 8:
                continue
            params, first = anchor(spec, gcfg, rng, sid + "a")
            second = _choose_edit(first, rng, gcfg, REL_KINDS, lambda new: is_no(new, params))
            near, no = first, second
        else:
            params, first = anchor(slot, gcfg, rng, sid + "a", exception)
            second = _choose_edit(first, rng, gcfg, REL_KINDS, lambda new: is_near(roles(new, params)))
            near, no = second, first
        if second is None:
            continue
        second["scene_id"] = sid + "b"
        if not (is_near(roles(near, params)) and is_no(no, params)) or not hashes.take(near, no):
            continue
        return params, near, no
    raise Unfillable(f"relevant pair: no single-object edit for {slot}, from_near={from_near}")


def irrelevant_pair(slot, combo_b, gcfg, hashes, key, sid):
    """Two images of the same case, near/far and k (so the same answer), one single-object edit apart."""
    combo = (slot["shape_only"], slot["colour_only"])
    want = None
    for attempt in range(ATTEMPTS):
        rng = make_rng(*key, attempt)
        params, first = anchor(slot, gcfg, rng, sid + "a")
        ra = roles(first, params)
        if not keeps_rule(ra, combo):
            continue
        want = case_sub(ra)

        def same(new):
            r = roles(new, params)
            return case_sub(r) == want and max(counts(r)) <= 5 and (want[1] != "near" or is_near(r)) and keeps_rule(r, combo_b)

        second = _choose_edit(first, rng, gcfg, IRR_KINDS, same)
        if second is None:
            continue
        second["scene_id"] = sid + "b"
        if not hashes.take(first, second):
            continue
        return params, first, second
    raise Unfillable(f"irrelevant pair: no single-object edit for {slot} -> {combo_b}")


def irrelevant_slots(cfg, rng):
    """[(case, spec, partner combination)]. Pairs share their combination; in B5 one pair is mixed so its 14 examples split 4/4/3/3."""
    comp = cfg["sift_pairs"]["irrelevant"]
    near, far = b1_slots(cfg["sift_pairs"]["irrelevant"]["near"], comp["far"], rng)
    out = []
    for case, slots in (("B1_gt", near + far), ("B2_eq", s12.count_slots("B2_eq", comp["b2_k"], rng)),
                        ("B3_lt", [(n, *s12._pick_pair(s12._pairs("B3_lt"), n, rng)) for n in totals_for(comp["B3_lt"], rng)]),
                        ("B4_lt0", [(n, *s12._pick_pair(s12._pairs("B4_lt0"), n, rng)) for n in totals_for(comp["B4_lt0"], rng)])):
        out += [(case, s, (s["shape_only"], s["colour_only"])) for s in with_distractors(slots, rng)]
    b5 = [n for n in totals_for(comp["B5_zero"], rng)]
    combos = [(c, c) for c in (COMBOS[0], COMBOS[0], COMBOS[1], COMBOS[1], COMBOS[2], COMBOS[3])] + [(COMBOS[2], COMBOS[3])]
    assert len(b5) == len(combos)
    out += [("B5_zero", {"total": n, "c1": 0, "c2": 0, "shape_only": a[0], "colour_only": a[1]}, b) for n, (a, b) in zip(b5, combos)]
    return out


def build_sift(seed, cfg, gcfg, what_if, hashes, log):
    """100 pairs -> (examples in pair order, scenes by id). Examples 2i and 2i+1 are pair i."""
    ns, rel = cfg["pool_namespace"], cfg["sift_pairs"]["relevant"]
    rng = make_rng(ns, gcfg["seed"], seed, "sift")
    b2 = with_distractors(s12.count_slots("B2_eq", rel["b2_k"], rng), rng)
    b3 = with_distractors(diff_one_b3(rel["B3_lt"], rng), rng)
    jobs = []
    for case, slots in (("B2_eq", b2), ("B3_lt", b3)):
        rng.shuffle(slots)
        jobs += [("relevant", case, s, near) for s, near in zip(slots, assign_sides(slots, rng))]
    jobs += [("irrelevant", case, s, b) for case, s, b in irrelevant_slots(cfg, rng)]
    examples, scenes, done, total = [], {}, Counter(), Counter((j[0], j[1]) for j in jobs)
    for i, (kind, case, slot, extra) in enumerate(jobs):
        sid = f"p{seed}s{i:03d}"
        key = (ns, gcfg["seed"], seed, "sift", i)
        if kind == "relevant":
            params, a, b = relevant_pair(slot, extra, gcfg, hashes, key, sid)
        else:
            params, a, b = irrelevant_pair(slot, extra, gcfg, hashes, key, sid)
        for sc in (a, b):
            ex = compare_example(sc, params, pair=i, pair_kind=kind)
            assert_flags(ex, sc, what_if)
            examples.append(ex)
            scenes[sc["scene_id"]] = sc
        done[kind, case] += 1
        if done[kind, case] == total[kind, case]:
            log(f"  seed {seed} sift_pairs {kind} {case}: {done[kind, case]} pairs")
    return examples, scenes


def build_unpaired(seed, sift, cfg, gcfg, what_if, hashes, log):
    """One unrelated scene per sift_pairs example with the identical role counts (so case, near/far, k, c1, c2, total, answer, flags and the
    numbers of C-coloured S2 and (C, S3) objects all match), in the same position."""
    ns = cfg["pool_namespace"]
    examples, scenes = [], {}
    for i, src in enumerate(sift):
        sid = f"p{seed}u{i:03d}"
        for attempt in range(ATTEMPTS):
            rng = make_rng(ns, gcfg["seed"], seed, "unpaired", i, attempt)
            params, sc = build_roles(src["roles"], gcfg, rng, sid)
            if hashes.take(sc):
                break
        else:
            raise Unfillable(f"matched_unpaired slot {i}: {src['roles']}")
        ex = compare_example(sc, params, slot=i)
        assert_flags(ex, sc, what_if)
        examples.append(ex)
        scenes[sid] = sc
    log(f"  seed {seed} matched_unpaired: {len(examples)} scenes")
    return examples, scenes


def build_group(seed, cfg, gcfg, what_if, hashes, log):
    ns = cfg["pool_namespace"]
    examples, scenes = [], {}
    specs = group_specs(cfg["group_balanced"], make_rng(ns, gcfg["seed"], seed, "group"))
    for i, spec in enumerate(specs):
        sid = f"p{seed}g{i:03d}"
        for attempt in range(ATTEMPTS):
            rng = make_rng(ns, gcfg["seed"], seed, "group", i, attempt)
            params, sc = anchor(spec, gcfg, rng, sid)
            if keeps_rule(roles(sc, params), (spec["shape_only"], spec["colour_only"])) and hashes.take(sc):
                break
        else:
            raise Unfillable(f"group_balanced slot {i}: {spec}")
        ex = compare_example(sc, params)
        assert_flags(ex, sc, what_if)
        examples.append(ex)
        scenes[sid] = sc
    for case in s12.CASES:
        log(f"  seed {seed} group_balanced {case}: {sum(e['case'] == case for e in examples)} scenes")
    return examples, scenes


def _natural(seed, block, gcfg, ns, hashes):
    """Endless natural-distribution scenes of one seed and block, each new content."""
    i = 0
    while True:
        sc = sample_scene(gcfg, make_rng(ns, gcfg["seed"], seed, block, i), f"p{seed}{block[0]}{i:05d}")
        i += 1
        if hashes.take(sc):
            yield sc


def build_natural(seed, cfg, gcfg, shortcuts, hashes, log):
    """matched_random's 200 compare_cs examples (80 yes, 120 no) and the 200 shared-base examples, one question per scene."""
    ns = cfg["pool_namespace"]
    ask = lambda sc, t: make_question(sc, t, gcfg, make_rng(ns, gcfg["seed"], seed, "q", sc["scene_id"], t), f"{sc['scene_id']}_{t}", shortcuts)
    examples, scenes, need = [], {}, dict(cfg["compare_quota"])
    for sc in _natural(seed, "random", gcfg, ns, hashes):
        q = ask(sc, "compare_cs")
        if need[q["answer"]]:
            need[q["answer"]] -= 1
            examples.append(compare_example(sc, q["params"]))
            scenes[sc["scene_id"]] = sc
        if not any(need.values()):
            break
    log(f"  seed {seed} matched_random: {len(examples)} scenes")
    base, want = [], dict(cfg["shared_base"])
    stream = _natural(seed, "shared", gcfg, ns, hashes)
    for key, template in (("count_cs", "count_cs"), ("exists_cs_yes", "exists_cs"), ("exists_cs_no", "exists_cs"), ("compare_shape", "compare_shape")):
        answer = {"exists_cs_yes": "yes", "exists_cs_no": "no"}.get(key)
        got = 0
        while got < want[key]:
            sc = next(stream)
            q = ask(sc, template)
            if answer and q["answer"] != answer:
                continue
            base.append(example(sc, template, q["params"]))
            scenes[sc["scene_id"]] = sc
            got += 1
    log(f"  seed {seed} shared base: {len(base)} scenes")
    return examples, base, scenes


def batch_order(seed, cfg, arms, base, ns, gcfg_seed):
    """-> {arm: 400 rows in training order, batches of 4}. One comparison/shared marker sequence and one shared-base order per seed; pair arms
    keep 2 pairs per batch, matched_unpaired slot-aligned with sift_pairs."""
    rng = make_rng(ns, gcfg_seed, seed, "order")
    shared = base[:]
    rng.shuffle(shared)
    marks = ["compare"] * 50 + ["shared"] * 50
    rng.shuffle(marks)
    pair_order = list(range(100))
    rng.shuffle(pair_order)
    out = {}
    for arm, rows in arms.items():
        if arm in ("sift_pairs", "matched_unpaired"):
            cmp_rows = [rows[2 * p + j] for p in pair_order for j in (0, 1)]
        else:
            cmp_rows = rows[:]
            make_rng(ns, gcfg_seed, seed, "order", arm).shuffle(cmp_rows)
        streams = {"compare": iter(cmp_rows), "shared": iter(shared)}
        out[arm] = [next(streams[m]) for m in marks for _ in range(4)]
    return out


def build_seed(seed, cfg, gcfg, what_if, shortcuts, hashes, log):
    """-> ({arm: training rows in order}, scenes by id)."""
    sift, s1 = build_sift(seed, cfg, gcfg, what_if, hashes, log)
    unpaired, s2 = build_unpaired(seed, sift, cfg, gcfg, what_if, hashes, log)
    group, s3 = build_group(seed, cfg, gcfg, what_if, hashes, log)
    random_, base, s4 = build_natural(seed, cfg, gcfg, shortcuts, hashes, log)
    arms = {"matched_random": random_, "group_balanced": group, "matched_unpaired": unpaired, "sift_pairs": sift}
    return batch_order(seed, cfg, arms, base, cfg["pool_namespace"], gcfg["seed"]), {**s1, **s2, **s3, **s4}


# ------------------------------------------------------------------ evaluation
def cc_scene(spec, gcfg, rng, scene_id):
    """compare_cc: c1 objects of colour A, c2 of colour B, the rest other colours; shapes free."""
    a, b = rng.sample(gcfg["colors"], 2)
    others = rng.sample([x for x in gcfg["colors"] if x not in (a, b)], 2)
    colours = [a] * spec["c1"] + [b] * spec["c2"] + [rng.choice(others) for _ in range(spec["total"] - spec["c1"] - spec["c2"])]
    return {"color_a": a, "color_b": b}, s12.place_objects([(c, rng.choice(gcfg["shapes"])) for c in colours], gcfg, rng, scene_id)


def cc_specs(comp, rng):
    near, far = b1_slots(comp["near"], comp["far"], rng)
    specs = []
    for case in s12.CASES:
        slots = near + far if case == "B1_gt" else s12.count_slots(
            case, comp["b2_k"] if case == "B2_eq" else list(s12._split_evenly(comp[case], (0, 1, 2)).values()), rng)
        specs += [{"case": case, "total": n, "c1": c1, "c2": c2} for n, c1, c2 in slots]
    rng.shuffle(specs)
    return specs


def eval_rows(template, scene, params, what_if):
    """w_more, w_fewer and the two count questions of one evaluation scene, with the case metadata."""
    prog = build_program(template, params)
    if template == "compare_cs":
        counts_q = [("count_c1", "count_cs", {"color": params["color"], "shape": params["shape_a"]}),
                    ("count_c2", "count_s", {"shape": params["shape_b"]})]
    else:
        counts_q = [("count_c1", "count_c", {"color": params["color_a"]}), ("count_c2", "count_c", {"color": params["color_b"]})]
    c1, c2 = (execute(build_program(t, p), scene) for _k, t, p in counts_q)
    flags = (False, False)
    if template == "compare_cs":
        flags = flags_of(roles(scene, params))
    meta = {"scene_id": scene["scene_id"], "set": template, "case": s12.case_of(c1, c2), "sub": s12.sub_of(c1, c2), "c1": c1, "c2": c2,
            "n_objects": len(scene["objects"]), "flag_drop_color": flags[0], "flag_drop_shape": flags[1]}
    rows = [{**meta, "qid": f"{scene['scene_id']}_{w}", "kind": w, "template": template, "params": params,
             "question": wording_text(w, prog), "answer": wording_answer(w, c1, c2)} for w in ("w_more", "w_fewer")]
    rows += [{**meta, "qid": f"{scene['scene_id']}_{k}", "kind": k, "template": t, "params": p, "question": question_text(build_program(t, p)),
              "answer": str(execute(build_program(t, p), scene))} for k, t, p in counts_q]
    if template == "compare_cs":
        ex = compare_example(scene, params)
        assert_flags(ex, scene, what_if)
    return rows


def build_eval(cfg, gcfg, what_if, hashes, log):
    """-> (scenes and edited scenes by id, question rows, edit records) of stage12b_eval."""
    ns = cfg["eval_namespace"]
    scenes, rows, edits = {}, [], []
    for template, letter in (("compare_cs", "s"), ("compare_cc", "c")):
        comp = cfg["eval"][template]
        rng = make_rng(ns, gcfg["seed"], template, "plan")
        specs = group_specs(comp, rng) if template == "compare_cs" else cc_specs(comp, rng)
        for i, spec in enumerate(specs):
            sid = f"b{letter}{i:05d}"
            for attempt in range(ATTEMPTS):
                rng = make_rng(ns, gcfg["seed"], template, i, attempt)
                if template == "compare_cs":
                    params, sc = anchor(spec, gcfg, rng, sid)
                    if not keeps_rule(roles(sc, params), (spec["shape_only"], spec["colour_only"])):
                        continue
                else:
                    params, sc = cc_scene(spec, gcfg, rng, sid)
                prog = build_program(template, params)
                pair = make_paired_edits({**sc, "scene_id": f"{sid}_w_more"}, prog, gcfg, make_rng(ns, gcfg["seed"], template, "edit", i, attempt))
                if pair is not None and hashes.take(sc, pair["relevant"], pair["irrelevant"]):
                    break
            else:
                raise Unfillable(f"evaluation {template} slot {i}: {spec}")
            mine = eval_rows(template, sc, params, what_if)
            assert mine[0]["case"] == spec["case"]
            rows += mine
            record = {"scene_id": sid, "qid": f"{sid}_w_more", "set": template}
            for name in ("relevant", "irrelevant"):
                new = pair[name]
                counted = eval_rows(template, new, params, what_if)
                record[name] = {"scene_id": new["scene_id"], "kind": new["edit"]["kind"], "edit": new["edit"], "c1": counted[0]["c1"],
                                "c2": counted[0]["c2"], "case": counted[0]["case"], "sub": counted[0]["sub"], "answer": pair["answers"][name]}
                scenes[new["scene_id"]] = new
            edits.append(record)
            scenes[sid] = sc
            if (i + 1) % 25 == 0 or i + 1 == len(specs):
                log(f"  eval {template}: {i + 1}/{len(specs)} scenes; last {spec['case']}, {attempt + 1} draw(s)")
        for case in s12.CASES:
            log(f"  eval {template} {case}: {sum(r['set'] == template and r['case'] == case and r['kind'] == 'w_more' for r in rows)} scenes")
    return scenes, rows, edits
