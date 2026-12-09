"""Selector registry (DEV / PILOT ONLY, Stage 8; PROTOCOL.md version 5 draft).

Plug-ins are functions `fn(ctx) -> (qids, info)` registered by name. `selectors.py` is NOT changed, so every earlier selection
(Stage 1-7) is bit-identical; the registry wraps those functions and adds the new ones. Rules every plug-in obeys:
  * same pool, same budget (exactly `cfg["budget"]`, no duplicates), same shared base for a given seed;
  * the label quota is SIFT's: per (template, answer) the same counts as the shortcut-aware selection of that seed;
  * deterministic: the same (pool, config, seed, scores) always gives the same list.
No selector reads evaluator-only what-if fields or anything from a test split. Model-based selectors (needs_model) read frozen-model
scores from `ctx.scores`: {"loss": {qid: float}, "emb": {qid: vector}} produced by the Stage 8a job and stored with `save_scores`.
"""
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from .seeding import make_rng
from .selectors import (_label_quota, _rows, _selectable_templates, _take, make_plan, quota_of, select_dose,
                        select_matched_random, select_shortcut_aware, shared_base)

REGISTRY = {}
NEEDS_MODEL = set()


def register(name, needs_model=False):
    def deco(fn):
        if name in REGISTRY:
            raise ValueError(f"selector {name!r} registered twice")
        REGISTRY[name] = fn
        if needs_model:
            NEEDS_MODEL.add(name)
        return fn
    return deco


@dataclass
class SelectionContext:
    pool: list
    cfg: dict                                   # configs/selection.yaml (budget, template_shares, exists_mode, buckets, ...)
    seed: int
    scores: dict = None                         # frozen-model scores, only for needs_model selectors
    plan: dict = field(init=False)
    by_id: dict = field(init=False)
    sift_ids: list = field(init=False)
    sift_info: dict = field(init=False)
    quota: Counter = field(init=False)          # (template, answer, bucket) counts of the shortcut-aware selection

    def __post_init__(self):
        c = self.cfg
        self.plan = make_plan(c["budget"], c["template_shares"], c["exists_yes_share"])
        self.by_id = {r["qid"]: r for r in self.pool}
        self.sift_ids, self.sift_info = select_shortcut_aware(self.pool, self.plan, self.seed, c["exists_mode"])
        if self.sift_info["shortfalls"]:
            raise ValueError(f"shortcut-aware shortfall at seed {self.seed}: {self.sift_info}")
        self.quota = quota_of(self.by_id, self.sift_ids, _selectable_templates(c["exists_mode"]), c["n_objects_buckets"])


def select(name, ctx):
    if name not in REGISTRY:
        raise KeyError(f"unknown selector {name!r}; registered: {sorted(REGISTRY)}")
    if name in NEEDS_MODEL and not ctx.scores:
        raise ValueError(f"selector {name!r} needs frozen-model scores (run the Stage 8a job)")
    ids, info = REGISTRY[name](ctx)
    if len(ids) != ctx.cfg["budget"] or len(set(ids)) != len(ids):
        raise AssertionError(f"{name}: {len(ids)} ids, {len(set(ids))} distinct, budget {ctx.cfg['budget']}")
    return ids, info


def select_many(names, ctx):
    return {n: select(n, ctx) for n in names}


# ---- plug-ins -------------------------------------------------------------------------------------------------------------

@register("plain_random")
def plain_random(ctx):
    """Random examples at the template shares only: no answer, bucket or d matching (the naive baseline)."""
    rng = make_rng(ctx.seed, "plain")
    chosen = shared_base(ctx.pool, ctx.plan, ctx.seed, ctx.cfg["exists_mode"])
    used = set(chosen)
    for t in _selectable_templates(ctx.cfg["exists_mode"]):
        got = _take(rng, _rows(ctx.pool, t), ctx.plan[t], used)
        if len(got) < ctx.plan[t]:
            raise ValueError(f"plain_random: not enough {t} examples")
        used |= {r["qid"] for r in got}
        chosen += [r["qid"] for r in got]
    return chosen, {}


@register("matched_random")
def matched_random(ctx):
    c = ctx.cfg
    return select_matched_random(ctx.pool, ctx.quota, ctx.plan, ctx.seed, c["exists_mode"], c["match_n_objects"], c["n_objects_buckets"])


def _sift(fraction):
    def fn(ctx):
        if fraction == 1.0:
            return list(ctx.sift_ids), dict(ctx.sift_info, fraction=1.0)
        return select_dose(ctx.pool, ctx.sift_ids, fraction, ctx.seed, ctx.cfg["n_objects_buckets"])
    return fn


register("sift_d030")(_sift(0.3))
register("sift_d100")(_sift(1.0))
register("d0_only")(_sift(0.0))                 # negative control: SIFT's labels and buckets, every eligible slot d=0


def _cell_picker(ctx, name, choose):
    """Shared base, then per (template, answer) cell `choose(cell_rows, k, rng) -> rows`, exactly the label counts of SIFT."""
    rng = make_rng(ctx.seed, name)
    chosen = shared_base(ctx.pool, ctx.plan, ctx.seed, ctx.cfg["exists_mode"])
    used = set(chosen)
    for (t, a), k in sorted(_label_quota(ctx.quota).items()):
        cell = [r for r in _rows(ctx.pool, t, answer=a) if r["qid"] not in used]
        if len(cell) < k:
            raise ValueError(f"{name}: cell ({t}, {a}) has {len(cell)} candidates for {k} slots")
        got = choose(cell, k, rng)
        used |= {r["qid"] for r in got}
        chosen += [r["qid"] for r in got]
    return chosen


def _need(ctx, key, rows):
    missing = [r["qid"] for r in rows if r["qid"] not in ctx.scores[key]]
    if missing:
        raise ValueError(f"no frozen-model {key} for {len(missing)} pool examples, e.g. {missing[:3]}")


@register("loss_hard_mining", needs_model=True)
def loss_hard_mining(ctx):
    """Per cell the k examples with the highest frozen-model loss (ties broken by the seeded rng)."""
    def choose(cell, k, rng):
        _need(ctx, "loss", cell)
        cell = list(cell)
        rng.shuffle(cell)
        cell.sort(key=lambda r: -ctx.scores["loss"][r["qid"]])
        return cell[:k]
    return _cell_picker(ctx, "loss_hard_mining", choose), {}


def k_center(X, k, first):
    """Greedy farthest-first (k-center) indices over rows of X, starting from row `first`; ties go to the lowest index."""
    picked = [first]
    dist = np.linalg.norm(X - X[first], axis=1)
    while len(picked) < k:
        nxt = int(np.argmax(dist))
        picked.append(nxt)
        dist = np.minimum(dist, np.linalg.norm(X - X[nxt], axis=1))
    return picked


@register("diversity", needs_model=True)
def diversity(ctx):
    """Per cell, k-center on L2-normalised frozen image+question embeddings, from a seeded first point."""
    def choose(cell, k, rng):
        _need(ctx, "emb", cell)
        if k == len(cell):
            return list(cell)
        X = np.array([ctx.scores["emb"][r["qid"]] for r in cell], dtype=np.float64)
        X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
        return [cell[i] for i in k_center(X, k, rng.randrange(len(cell)))]
    return _cell_picker(ctx, "diversity", choose), {}


# ---- frozen-model score files ---------------------------------------------------------------------------------------------

def save_scores(path, qids, loss, emb):
    np.savez(path, qids=np.array(qids), loss=np.asarray(loss, dtype=np.float32), emb=np.asarray(emb, dtype=np.float16))


def load_scores(path):
    z = np.load(path, allow_pickle=False)
    qids = [str(q) for q in z["qids"]]
    return {"loss": dict(zip(qids, map(float, z["loss"]))), "emb": dict(zip(qids, z["emb"].astype(np.float64)))}
