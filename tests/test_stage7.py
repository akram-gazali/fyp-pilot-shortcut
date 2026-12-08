"""Test study (PROTOCOL v4.1): config, supply check, analysis and success rule, seed sessions. No GPU, no test file."""
import importlib.util
import random
import re

import pytest

from siftvqa.config import ROOT, load_config
from siftvqa.teststudy import analyse_test, success_rule, summary_md

CFG = load_config(ROOT / "configs" / "stage7.yaml")


def _mod(path, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_config_matches_protocol_v4_1():
    assert CFG["arms"] == ["matched_random", "sa_d030"] and CFG["doses"] == {"sa_d030": 0.3} and CFG["baseline"] == "matched_random"
    assert CFG["seeds"] == list(range(5, 21)) and not set(CFG["seeds"]) & {0, 1, 2, 3, 4} and CFG["n_test_scenes"] == 2000 and CFG["held_out_template"] == "compare_cs"
    assert (CFG["epochs"], CFG["lr"], CFG["batch_size"]) == (1, 0.00005, 4)
    assert (CFG["margin_points"], CFG["seen_guard_points"], CFG["yes_guard_points"]) == (3.0, 2.0, 1.0)
    text = (ROOT / "PROTOCOL.md").read_text()
    assert "Version 4.1" in text and "Version 4.2" in text and "matched_random` and `sa_d030` only" in text
    assert load_config(ROOT / "configs" / "test_ext.yaml")["n_scenes"] == 1500


def test_supply_check_stops_loudly_on_a_thin_pool():
    b = _mod("scripts/build_stage7.py", "bs7")
    scfg, dcfg = load_config(ROOT / "configs" / "selection.yaml"), load_config(ROOT / "configs" / "dev.yaml")
    ok = [{"template": "count_cs", "d": 1}] * 400 + [{"template": "exists_cs", "d": 1}] * 200
    assert b.supply_report(ok, scfg, dcfg, 0.95)["count_cs"]["multiple"] >= 2.0
    thin = [{"template": "count_cs", "d": 1}] * 200 + [{"template": "exists_cs", "d": 1}] * 200
    with pytest.raises(SystemExit, match="d=1 supply too thin"):
        b.supply_report(thin, scfg, dcfg, 0.95)


def _fake_run(arm, seed, gain, rng):
    prim = 80 + rng.gauss(0, 1) + (gain if arm == "sa_d030" else 0)
    return {"arm": arm, "seed": seed, "dry_run": False, "loss_last10": 0.01, "diagnostics": {"relevant_edit": {"auc": 0.97}, "original_auc": 0.99},
            "held_out_conflict": {"n_conflict": 400, "conflict_pct": prim, "non_conflict_yes": {"pct": 99.0}, "non_conflict_no": {"pct": 100.0}},
            "held_out_conflict_items": {f"q{i}": int(rng.random() < prim / 100) for i in range(400)},
            "joint": {"held_out": {"joint_pct": 70 + rng.gauss(0, 3)}}, "conflict": {"all_with_a_shortcut": {"conflict_pct": 92.0}},
            "plain": {"held_out_pct": 95.0, "seen_pct": 97.0},
            "selected_d1": {"shortcut_applicable": {"d1_pct": 20.0 if arm == "sa_d030" else 7.0}}}


def _runs(gain):
    rng = random.Random(1)
    return [_fake_run(a, s, gain, rng) for s in CFG["seeds"] for a in CFG["arms"]]


def test_analysis_needs_every_run_and_applies_the_success_rule():
    runs = _runs(8.0)
    with pytest.raises(ValueError, match="missing"):
        analyse_test(runs[:-1], None, CFG)
    an = analyse_test(runs, None, CFG)
    assert an["success_rule"]["sa_d030"]["success"] and an["primary_arm"] == "sa_d030" and len(an["seeds"]) == 16
    no = analyse_test(_runs(0.0), None, CFG)
    assert not no["success_rule"]["sa_d030"]["success"]
    md = summary_md(an)
    assert "TEST STUDY" in md and "SUCCESS" in md and "DEV / PILOT" not in md


def test_success_rule_needs_margin_interval_and_guards():
    d = lambda mean, lo, seen=0.0, yes=0.0: {"primary_heldout_conflict": {"mean": mean, "ci95": [lo, mean + 1]},
                                              "plain_seen": {"mean": seen}, "non_conflict_yes": {"mean": yes}}
    assert success_rule(d(5, 1), CFG)["success"]
    assert not success_rule(d(2.9, 1), CFG)["success"]          # below the margin
    assert not success_rule(d(5, -0.1), CFG)["success"]         # interval includes 0
    assert not success_rule(d(5, 1, seen=-2.1), CFG)["success"]
    assert not success_rule(d(5, 1, yes=-1.1), CFG)["success"]  # the 1-point yes guard
    assert success_rule(d(5, 1, yes=-1.0), CFG)["success"]


def test_sessions_and_seed_ranges():
    j = _mod("colab/stage7_test.py", "s7job")
    assert j.parse_seeds("5-12", CFG) == list(range(5, 13)) and j.parse_seeds("13-20", CFG) == list(range(13, 21)) and j.parse_seeds(None, CFG) == CFG["seeds"]
    for bad in ("0-4", "0-7", "18-25"):
        with pytest.raises(SystemExit):
            j.parse_seeds(bad, CFG)
    assert CFG["sessions"] == [[5, 12], [13, 20]]


def test_dry_run_never_reads_the_existing_test_files_and_builder_reads_no_test_file():
    job = (ROOT / "colab" / "stage7_test.py").read_text()
    assert "[] if dry_run else [read_existing(what_if)]" in job
    build = (ROOT / "scripts" / "build_stage7.py").read_text()
    assert not re.search(r"splits|test_edits|test\.jsonl|scene_split", build)
    assert "s4.require_gpu(args)" in job


def test_kaggle_cell_has_gpu_check_and_both_sessions():
    cell = (ROOT / "kaggle" / "STAGE7_CELL.md").read_text()
    assert "nvidia-smi -L" in cell and "--seeds 5-12" in cell and "--seeds 13-20" in cell and "--seeds 0-" not in cell and "colab/stage7_test.py" in cell


def test_overlap_report_counts_shared_d1_examples():
    b = _mod("scripts/build_stage7.py", "bs7b")
    by_id = {f"q{i}": {"d": int(i < 6)} for i in range(10)}
    sel = {1: {"a": ["q0", "q1", "q2", "q6"]}, 2: {"a": ["q1", "q2", "q3", "q7"]}, 3: {"a": ["q4", "q5", "q0", "q8"]}}
    r = b.overlap_report(sel, by_id)["a"]
    assert r["n_distinct_d1_examples_used"] == 6 and r["d1_per_set"] == [3]
    assert r["mean_pairwise_share_of_d1_examples"] == round((2 / 3 + 1 / 3 + 0) / 3, 3)
