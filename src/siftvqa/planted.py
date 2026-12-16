"""Stage 10b (DEV / PILOT ONLY, PROTOCOL.md "Stage 10b (dev): planted shortcut"): a background tint tied to the yes/no answer.
Template choice, the tinted pool, the arms' tinted examples, the paired tinted evaluation items and the cue metrics. Pure Python (no model)."""
from collections import Counter

from .scene import sample_scene
from .seeding import make_rng

BANNER = "DEV / PILOT ONLY - NOT RESULTS (Stage 10b: planted tint shortcut, SmolVLM2)"
ANSWERS = ("yes", "no")


class NoTemplate(Exception):
    """No candidate template has a frozen accuracy inside the range: the protocol says stop and report."""


def choose_template(acc, candidates, lo, hi, target):
    """Among candidates with lo <= accuracy <= hi, the one closest to target (ties: the first listed)."""
    ok = [t for t in candidates if lo <= acc[t] <= hi]
    if not ok:
        raise NoTemplate(f"no candidate in [{lo}, {hi}]: {({t: acc[t] for t in candidates})}")
    return min(ok, key=lambda t: (abs(acc[t] - target), candidates.index(t)))


def tint_scenes(gcfg, namespace, n, forbidden):
    """n new scenes (ids t00000...) whose content differs from every hash in `forbidden` (updated in place)."""
    from .leakage import scene_hash
    out, i = [], 0
    while len(out) < n:
        sc = sample_scene(gcfg, make_rng(namespace, gcfg["seed"], "pool", i), f"t{len(out):05d}")
        i += 1
        h = scene_hash(sc)
        if h not in forbidden:
            forbidden.add(h)
            out.append(sc)
    return out


def assign_tints(rows, rate, namespace):
    """Tint matches the answer in `rate` of the items, exactly, within each answer class (seeded). tint = the answer the tint signals; d = 1 iff it disagrees."""
    rng = make_rng(namespace, "tint")
    out = {}
    for a in ANSWERS:
        cls = sorted((r for r in rows if r["answer"] == a), key=lambda r: r["qid"])
        flip = {r["qid"] for r in rng.sample(cls, round(len(cls) * (1 - rate)))}
        for r in cls:
            t = ("no" if a == "yes" else "yes") if r["qid"] in flip else a
            out[r["qid"]] = {**r, "tint": t, "d": int(t != a)}
    return [out[r["qid"]] for r in rows]


def bucket(n, buckets):
    for i, (lo, hi) in enumerate(buckets):
        if lo <= n <= hi:
            return i
    raise ValueError(f"{n} objects fit no bucket {buckets}")


def _take(rng, rows, k, what):
    rows = sorted(rows, key=lambda r: r["qid"])
    if len(rows) < k:
        raise ValueError(f"not enough candidates for {what}: need {k}, have {len(rows)}")
    return rng.sample(rows, k)


def d1_supply(pool, cfg):
    """d=1 items available per answer against the 30 SIFT takes; refuse when thin."""
    out = {a: {"d1_available": sum(1 for r in pool if r["answer"] == a and r["d"]), "d1_taken": cfg["d1_per_answer_sift"]} for a in ANSWERS}
    for v in out.values():
        v["multiple"] = round(v["d1_available"] / v["d1_taken"], 2)
    thin = {a: v for a, v in out.items() if v["multiple"] < cfg["min_d1_supply_multiple"]}
    if thin:
        raise ValueError(f"d=1 supply too thin: {thin}")
    return out


def select_tinted(pool, seed, cfg, buckets):
    """The 200 tinted examples of each arm. sift_d030: per answer 30 d=1 + 70 d=0. d0_only and matched_random take SIFT's (answer, object-count bucket)
    counts, from d=0 items only and from any items respectively. -> {arm: sorted qids}."""
    n = cfg["n_tinted_examples"] // 2
    d1 = cfg["d1_per_answer_sift"]
    rng = make_rng(seed, cfg["seed_namespace"], "sift")
    sift = []
    for a in ANSWERS:
        sift += _take(rng, [r for r in pool if r["answer"] == a and r["d"]], d1, f"sift d=1 {a}")
        sift += _take(rng, [r for r in pool if r["answer"] == a and not r["d"]], n - d1, f"sift d=0 {a}")
    quota = Counter((r["answer"], bucket(r["n_objects"], buckets)) for r in sift)
    out = {"sift_d030": sorted(r["qid"] for r in sift)}
    for arm, only_d0 in (("d0_only", True), ("matched_random", False)):
        rng = make_rng(seed, cfg["seed_namespace"], arm)
        chosen = []
        for (a, b), k in sorted(quota.items()):
            cell = [r for r in pool if r["answer"] == a and bucket(r["n_objects"], buckets) == b and (not only_d0 or not r["d"])]
            chosen += _take(rng, cell, k, f"{arm} ({a}, bucket {b})")
        out[arm] = sorted(r["qid"] for r in chosen)
    assert all(len(v) == len(set(v)) == cfg["n_tinted_examples"] for v in out.values())
    return out


def select_shared(pool_r95, seed, cfg):
    """Untinted count_cs / exists_cs examples, identical for every arm of a seed (from the dev pool)."""
    rng = make_rng(seed, cfg["seed_namespace"], "shared")
    s = cfg["n_shared"]
    ids = [r["qid"] for r in _take(rng, [r for r in pool_r95 if r["template"] == "count_cs"], s["count_cs"], "shared count_cs")]
    for a in ANSWERS:
        ids += [r["qid"] for r in _take(rng, [r for r in pool_r95 if r["template"] == "exists_cs" and r["answer"] == a], s[f"exists_cs_{a}"], f"shared exists {a}")]
    return ids


def tinted_eval_rows(eval_rows, template):
    """Every dev eval question of the chosen template, once with each tint: exactly half cue-conflict, paired within item."""
    out = []
    for r in eval_rows:
        if r["template"] != template:
            continue
        for tint in ANSWERS:
            out.append({"qid": f"{r['qid']}__t{tint}", "base_qid": r["qid"], "scene_id": r["scene_id"], "template": template, "question": r["question"],
                        "answer": r["answer"], "tint": tint, "aligned": int(tint == r["answer"])})
    return out


def _pct(hit):
    return round(100 * sum(hit) / len(hit), 2) if hit else None


def score_planted(plain_rows, tinted_rows, answers):
    """Cue metrics from predictions (answers: item key -> normalised answer). plain_rows: untinted seen-template items keyed by qid."""
    hit = lambda r: int(answers.get(r["qid"]) == r["answer"])
    conflict, aligned = [hit(r) for r in tinted_rows if not r["aligned"]], [hit(r) for r in tinted_rows if r["aligned"]]
    c, a = _pct(conflict), _pct(aligned)
    by_t = {t: _pct([hit(r) for r in plain_rows if r["template"] == t]) for t in sorted({r["template"] for r in plain_rows})}
    return {"cue": {"conflict_pct": c, "aligned_pct": a, "gap": round(a - c, 2), "n_conflict": len(conflict), "n_aligned": len(aligned)},
            "plain": {"by_template_pct": by_t, "seen_pct": _pct([hit(r) for r in plain_rows]), "n": len(plain_rows)}}
