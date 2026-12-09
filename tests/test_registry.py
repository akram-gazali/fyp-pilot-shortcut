"""Stage 8 selector registry: per selector budget exact, quota respected, deterministic per seed; wrappers equal the old selections."""
import json
import random
from collections import Counter

import numpy as np
import pytest

from siftvqa import registry as R
from siftvqa.config import ROOT, load_config
from siftvqa.devdata import biased_pool, dev_scenes, main_scene_hashes, pool_candidates
from siftvqa.selectors import bucket_of, run_all_arms, select_dose
from siftvqa.shortcuts import load_shortcuts

GCFG = load_config(ROOT / "configs" / "generator.yaml")
DCFG = load_config(ROOT / "configs" / "dev.yaml")
SCFG = {**load_config(ROOT / "configs" / "selection.yaml"), "budget": 50}
B = SCFG["n_objects_buckets"]
ALL = ["plain_random", "matched_random", "loss_hard_mining", "diversity", "d0_only", "sift_d030", "sift_d100"]


@pytest.fixture(scope="module")
def pool():
    forbidden = main_scene_hashes({**GCFG, "n_scenes": 100})
    scenes, _ = dev_scenes(GCFG, "dev", "pool", 900, forbidden)
    small = {**DCFG, "pool_size": {"count_cs": 600, "exists_cs": 500, "compare_shape": 100}}
    return biased_pool(pool_candidates(scenes, small, GCFG, load_shortcuts(ROOT / "configs" / "shortcuts.yaml")), 0.80, small)


@pytest.fixture(scope="module")
def scores(pool):
    rng = random.Random(7)
    return {"loss": {r["qid"]: rng.random() for r in pool}, "emb": {r["qid"]: np.array([rng.gauss(0, 1) for _ in range(8)]) for r in pool}}


def ctx_of(pool, seed, scores=None):
    return R.SelectionContext(pool, SCFG, seed, scores)


def label_counts(pool, ids):
    by = {r["qid"]: r for r in pool}
    return Counter((by[i]["template"], by[i]["answer"]) for i in ids)


def test_registry_lists_every_stage8_selector():
    assert set(ALL) <= set(R.REGISTRY) and R.NEEDS_MODEL == {"loss_hard_mining", "diversity"}


@pytest.mark.parametrize("name", ALL)
def test_budget_exact_no_duplicates_and_pool_members(pool, scores, name):
    ids, _ = R.select(name, ctx_of(pool, 0, scores))
    assert len(ids) == SCFG["budget"] == len(set(ids)) and set(ids) <= {r["qid"] for r in pool}
    ctx = ctx_of(pool, 0, scores)
    assert Counter(ctx.by_id[i]["template"] for i in ids) == Counter(ctx.by_id[i]["template"] for i in ctx.sift_ids)


@pytest.mark.parametrize("name", [n for n in ALL if n != "plain_random"])
def test_label_quota_equals_sift(pool, scores, name):
    ctx = ctx_of(pool, 1, scores)
    ids, _ = R.select(name, ctx)
    assert label_counts(pool, ids) == label_counts(pool, ctx.sift_ids)


@pytest.mark.parametrize("name", ["matched_random", "d0_only", "sift_d030"])
def test_bucket_quota_for_bucket_matched_selectors(pool, scores, name):
    ctx = ctx_of(pool, 2, scores)
    ids, _ = R.select(name, ctx)
    q = lambda xs: Counter((ctx.by_id[i]["template"], ctx.by_id[i]["answer"], bucket_of(ctx.by_id[i]["n_objects"], B)) for i in xs)
    assert q(ids) == q(ctx.sift_ids)


@pytest.mark.parametrize("name", ALL)
def test_deterministic_per_seed_and_seed_changes_the_set(pool, scores, name):
    a = R.select(name, ctx_of(pool, 1, scores))[0]
    assert a == R.select(name, ctx_of(pool, 1, scores))[0]
    assert set(a) != set(R.select(name, ctx_of(pool, 2, scores))[0])


def test_wrappers_equal_the_earlier_selections(pool):
    by = ctx_of(pool, 0)
    arms, _q, _p = run_all_arms(pool, SCFG, 0)
    assert R.select("matched_random", by)[0] == arms["matched_random"][0]
    assert R.select("sift_d100", by)[0] == arms["shortcut_aware"][0]
    assert R.select("sift_d030", by)[0] == select_dose(pool, arms["shortcut_aware"][0], 0.3, 0, B)[0]


def test_d1_dose_ordering_and_d0_only_has_no_eligible_d1(pool, scores):
    ctx = ctx_of(pool, 0, scores)
    d1 = lambda n: sum(ctx.by_id[i]["d"] for i in R.select(n, ctx)[0] if ctx.by_id[i]["template"] in ("count_cs", "exists_cs"))
    assert d1("d0_only") == 0 < d1("sift_d030") < d1("sift_d100")


def test_loss_hard_mining_takes_the_top_loss_in_each_cell(pool, scores):
    ctx = ctx_of(pool, 0, scores)
    ids = set(R.select("loss_hard_mining", ctx)[0])
    for (t, a), k in R._label_quota(ctx.quota).items():
        cell = [r["qid"] for r in pool if r["template"] == t and r["answer"] == a]
        chosen = [i for i in cell if i in ids]
        shared = set(R.shared_base(pool, ctx.plan, 0, SCFG["exists_mode"]))
        if t in ("count_cs", "exists_cs") and not set(chosen) & shared:
            rest = [i for i in cell if i not in ids and i not in shared]
            assert min(scores["loss"][i] for i in chosen) >= max(scores["loss"][i] for i in rest)


def test_k_center_spreads_points_and_is_deterministic():
    X = np.array([[0, 0], [0.1, 0], [10, 0], [10.1, 0], [5, 8]], dtype=float)
    p = R.k_center(X, 3, 0)
    assert p == R.k_center(X, 3, 0) and sorted(p) == [0, 3, 4]


def test_model_selectors_refuse_without_scores_or_with_gaps(pool, scores):
    with pytest.raises(ValueError, match="needs frozen-model scores"):
        R.select("diversity", ctx_of(pool, 0))
    thin = {"loss": {k: v for k, v in list(scores["loss"].items())[:10]}, "emb": scores["emb"]}
    with pytest.raises(ValueError, match="no frozen-model loss"):
        R.select("loss_hard_mining", ctx_of(pool, 0, thin))
    with pytest.raises(KeyError, match="unknown selector"):
        R.select("nope", ctx_of(pool, 0))
    with pytest.raises(ValueError, match="registered twice"):
        R.register("plain_random")(lambda c: ([], {}))


def test_score_file_round_trip(tmp_path):
    R.save_scores(tmp_path / "s.npz", ["a", "b"], [0.5, 1.5], [[1, 2], [3, 4]])
    s = R.load_scores(tmp_path / "s.npz")
    assert s["loss"] == {"a": 0.5, "b": 1.5} and list(s["emb"]["b"]) == [3.0, 4.0]


def test_selectors_never_read_what_if_or_test_files():
    src = (ROOT / "src" / "siftvqa" / "registry.py").read_text()
    assert "eval_shortcuts" not in src and "what_if" not in src
    assert not __import__("re").search(r"splits|test_edits|test\.jsonl|scene_split|test_ext", src)


def test_wrappers_reproduce_committed_stage7_selections():
    p, sel = ROOT / "data" / "dev" / "pool_r95.jsonl", ROOT / "data" / "dev" / "stage7" / "selection_seed5.json"
    if not (p.exists() and sel.exists()):
        pytest.skip("dev data not built here")
    scfg = load_config(ROOT / "configs" / "selection.yaml")
    ctx = R.SelectionContext([json.loads(line) for line in open(p)], scfg, 5)
    want = json.loads(sel.read_text())
    assert R.select("matched_random", ctx)[0] == want["matched_random"] and R.select("sift_d030", ctx)[0] == want["sa_d030"]
