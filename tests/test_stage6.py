"""Stage 6: dev split, biased pool, conflict evaluator, variance analysis and the job's dry-run helpers."""
import importlib.util
import json
from math import sqrt
from pathlib import Path

import pytest

from siftvqa import dsl, templates
from siftvqa.audit import answer_from_params
from siftvqa.config import ROOT, load_config, sha256_file
from siftvqa.devdata import biased_pool, d1_report, dev_scenes, eval_set, main_scene_hashes, pool_candidates
from siftvqa.executor import answer_to_str, execute
from siftvqa.leakage import scene_hash
from siftvqa.seeding import make_rng
from siftvqa.shortcuts import load_shortcuts
from siftvqa.splits import template_signature
from siftvqa.variance import analyse, compare, recommend, size_table, summary_md
from siftvqa.vlm_eval import conflict_report

GCFG = load_config(ROOT / "configs" / "generator.yaml")
DCFG = load_config(ROOT / "configs" / "dev.yaml")
SHORTCUTS = load_shortcuts(ROOT / "configs" / "shortcuts.yaml")
SMALL = {**DCFG, "pool_size": {"count_cs": 100, "exists_cs": 100, "compare_shape": 40}}


@pytest.fixture(scope="module")
def small():
    forbidden = main_scene_hashes({**GCFG, "n_scenes": 200})
    pool, _ = dev_scenes(GCFG, "dev", "pool", 300, forbidden)
    ev, _ = dev_scenes(GCFG, "dev", "eval", 30, forbidden)
    return pool, ev, pool_candidates(pool, SMALL, GCFG, SHORTCUTS), eval_set(ev, SMALL, GCFG, SHORTCUTS)


def test_dev_template_is_new_and_leaves_main_generation_alone():
    assert templates.TEMPLATES == ["count_cs", "exists_cs", "compare_shape", "compare_cs"]
    held = template_signature(DCFG["held_out_template"])
    assert held == "gt(count(fc(S)),count(fc(S)))"
    assert held not in {template_signature(t) for t in templates.TEMPLATES}
    prog = templates.build_program("compare_cc", {"color_a": "red", "color_b": "blue"})
    assert templates.question_text(prog) == "Are there more red objects than blue objects?"
    scene = {"objects": [{"color": "red", "shape": "square"}, {"color": "red", "shape": "circle"}, {"color": "blue", "shape": "square"}]}
    assert answer_to_str(execute(prog, scene)) == answer_from_params("compare_cc", {"color_a": "red", "color_b": "blue"}, scene["objects"]) == "yes"
    cfg_hash = json.loads((ROOT / "data" / "manifests" / "stage3_splits_manifest.json").read_text())
    for n in ("splits", "generator"):
        assert sha256_file(ROOT / "configs" / f"{n}.yaml") == cfg_hash[f"{n}_config_sha256"]


@pytest.mark.skipif(not (ROOT / "data" / "splits" / "test.jsonl").exists(), reason="main data not generated")
def test_existing_test_split_is_byte_identical():
    man = json.loads((ROOT / "data" / "manifests" / "stage3_splits_manifest.json").read_text())
    assert sha256_file(ROOT / "data" / "splits" / "test.jsonl") == man["test_sha256"]


def test_dev_code_never_reads_a_test_file():
    for f in ("src/siftvqa/devdata.py", "scripts/build_dev.py", "colab/stage6_variance.py", "src/siftvqa/variance.py", "scripts/analyse_stage6.py"):
        text = (ROOT / f).read_text()
        assert "test.jsonl" not in text and "test_edits" not in text and '"splits" /' not in text and "SPL" not in text, f


def test_dev_scenes_are_new_and_reproducible(small):
    pool, ev, cands, _ = small
    main = main_scene_hashes({**GCFG, "n_scenes": 200})
    hashes = [scene_hash(s) for s in pool + ev]
    assert len(set(hashes)) == len(hashes) and not set(hashes) & main
    again, _ = dev_scenes(GCFG, "dev", "pool", 300, main_scene_hashes({**GCFG, "n_scenes": 200}))
    assert again == pool
    assert pool_candidates(pool, SMALL, GCFG, SHORTCUTS) == cands
    assert not any(r["signature"] == template_signature("compare_cc") for r in cands)
    assert all(s["scene_id"].startswith("d") for s in pool) and all(s["scene_id"].startswith("e") for s in ev)


@pytest.mark.parametrize("rate", [0.90, 0.95])
def test_biased_pool_hits_the_consistency_rate(small, rate):
    pool = biased_pool(small[2], rate, SMALL)
    rep = d1_report(pool)
    for t in ("count_cs", "exists_cs"):
        assert rep["by_template"][t]["n"] == 100 and rep["by_template"][t]["d1"] == round(100 * (1 - rate))
    ex = [r for r in pool if r["template"] == "exists_cs"]
    assert sum(r["answer"] == "yes" for r in ex) == 50 and all(r["answer"] == "no" for r in ex if r["d"])
    assert len({r["qid"] for r in pool}) == len(pool)


def test_biased_pool_fails_loudly_when_candidates_run_out(small):
    with pytest.raises(ValueError, match="not enough candidates"):
        biased_pool(small[2], 0.95, {**SMALL, "pool_size": {"count_cs": 100000, "exists_cs": 100, "compare_shape": 40}})


def test_dev_eval_set_has_the_four_templates_and_valid_pairs(small):
    rows, edits, edited = small[3]
    assert sorted({r["template"] for r in rows}) == ["compare_cc", "compare_shape", "count_cs", "exists_cs"]
    assert len(rows) == 4 * 30 and len(edited) == 2 * len(edits) > 0
    scenes = {s["scene_id"]: s for s in edited}
    by_q = {r["qid"]: r for r in rows}
    for e in edits:
        prog = dsl.from_dict(by_q[e["qid"]]["program"])
        assert answer_to_str(execute(prog, scenes[e["relevant_scene"]])) == e["answers"]["relevant"] != e["answers"]["original"]
        assert answer_to_str(execute(prog, scenes[e["irrelevant_scene"]])) == e["answers"]["irrelevant"] == e["answers"]["original"]


def test_conflict_report():
    rows = [{"qid": "a", "template": "count_cs", "answer": "1", "d": 1, "shortcuts": {"x": {}}},
            {"qid": "b", "template": "count_cs", "answer": "2", "d": 0, "shortcuts": {"x": {}}},
            {"qid": "c", "template": "compare_cc", "answer": "yes", "d": 0, "shortcuts": {}}]
    r = conflict_report(rows, {"a": "0", "b": "2", "c": "yes"})
    assert r["all_with_a_shortcut"] == {"n_conflict": 1, "conflict_pct": 0.0, "n_consistent": 1, "consistent_pct": 100.0}
    assert r["by_template"]["compare_cc"] is None and r["by_template"]["count_cs"]["conflict_pct"] == 0.0


def test_compare_paired_interval_by_hand():
    c = compare([82.0, 84.0, 86.0], [80.0, 81.0, 82.0])
    d = c["difference_a_minus_b"]
    assert d["per_seed"] == [2.0, 3.0, 4.0] and d["mean"] == 3.0 and d["sd"] == 1.0
    assert d["ci95"] == [pytest.approx(3 - 4.303 / sqrt(3), abs=1e-3), pytest.approx(3 + 4.303 / sqrt(3), abs=1e-3)]
    s = c["sigma_seed_pooled"]
    assert s["points"] == pytest.approx(sqrt((4 + 1) / 2), abs=1e-3) and s["df"] == 4
    assert s["ci95"][0] == pytest.approx(0.599 * s["points"], abs=0.01) and s["ci95"][1] == pytest.approx(2.874 * s["points"], abs=0.01)


def test_size_table_marks_unreachable_and_recommends_smallest_k():
    t = size_table(psi=0.2, sigma_point=1.5, sigma_upper=4.3, coverage=0.71)
    by = {(r["k_seeds"], r["sigma"]): r for r in t["rows"]}
    assert by[3, "point"]["paired_items"] is None                      # 1.5 points is above the k=3 ceiling (about 1.31)
    rec = recommend(t)
    assert rec["reachable"] and rec["k_seeds"] == 5 and rec["test_scenes"] > rec["paired_items"]
    assert rec["at_sigma_upper95"]["paired_items"] is None
    assert not recommend(size_table(0.2, 5.0, 14.0, 0.71))["reachable"]
    assert size_table(0.001, 0.5, 1.0, 0.71)["psi_floor_applied"]


def _run(arm, seed, joint, items):
    return {"arm": arm, "seed": seed, "dry_run": False, "joint_items": items,
            "joint": {"held_out": {"joint_pct": joint}, "seen": {"joint_pct": 90.0}},
            "plain": {"held_out_pct": 95.0, "seen_pct": 94.0}, "conflict": {"all_with_a_shortcut": {"conflict_pct": 70.0, "consistent_pct": 98.0}}}


def test_analyse_needs_every_run_and_renders():
    q = {f"q{i}": 1 for i in range(100)}
    other = {**q, **{f"q{i}": 0 for i in range(20)}}
    runs = [_run("shortcut_aware", s, j, q) for s, j in zip((0, 1, 2), (82.0, 83.0, 82.5))]
    runs += [_run("matched_random", s, j, other) for s, j in zip((0, 1, 2), (80.0, 80.5, 80.2))]
    an = analyse(runs, runs[0], ["matched_random", "shortcut_aware"], [0, 1, 2], 355, 0.71)
    assert an["test_size"]["psi_measured"] == 0.2 and an["metrics"]["joint_heldout"]["difference_a_minus_b"]["mean"] > 2
    assert "DEV / PILOT ONLY" in summary_md(an)
    assert "UNRELIABLE" not in an["test_size"]["recommendation"]
    flat = [_run(a, s, 100.0, q) for a in ("shortcut_aware", "matched_random") for s in (0, 1, 2)]
    assert "UNRELIABLE" in analyse(flat, None, ["matched_random", "shortcut_aware"], [0, 1, 2], 355, 0.71)["test_size"]["recommendation"]
    with pytest.raises(ValueError, match="missing"):
        analyse(runs[:-1], None, ["matched_random", "shortcut_aware"], [0, 1, 2], 355, 0.71)


def _job():
    spec = importlib.util.spec_from_file_location("s6job", ROOT / "colab" / "stage6_variance.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_job_scores_a_run_and_never_overwrites_a_different_one(tmp_path, small):
    m = _job()
    rows, edits, _ = small[3]
    perfect = {r["qid"]: r["answer"] for r in rows}
    for e in edits:
        perfect[e["relevant_scene"]], perfect[e["irrelevant_scene"]] = e["answers"]["relevant"], e["answers"]["irrelevant"]
    s = m.score(rows, edits, perfect, "compare_cc")
    assert s["joint"]["held_out"]["joint_pct"] == 100.0 and set(s["joint_items"].values()) == {1}
    p = tmp_path / "run.json"
    assert not m.done(p, "abc")
    p.write_text(json.dumps({"fingerprint": "abc", "complete": True}))
    assert m.done(p, "abc")
    with pytest.raises(SystemExit):
        m.done(p, "other")
