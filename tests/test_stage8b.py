"""Stage 8b (dev): config and protocol record, analysis (paired differences, no pass/fail), job dry run, no test-file reads, diagnosis helpers."""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

from siftvqa.config import ROOT, load_config
from siftvqa.selectorstudy import analyse_selectors, summary_md

CFG = load_config(ROOT / "configs" / "stage8.yaml")
T = "compare_cx"


def _mod(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def fake_run(arm, seed, gain, d1=10.0):
    return {"arm": arm, "seed": seed, "dry_run": True, "loss_last10": 0.1, "selected_d1": {"all": {"d1_pct": d1}},
            "plain": {"seen_pct": 97.0, "by_template_pct": {T: 95.0}},
            "conflict": {"by_template": {"count_cs": {"conflict_pct": 90.0 + gain}}, "all_with_a_shortcut": {"conflict_pct": 91.0}},
            "held_out": {T: {"conflict_pct": 70.0 + gain + (seed or 0) * 0.1, "non_conflict_yes": {"pct": 98.0}, "non_conflict_no": {"pct": 97.0}}}}


def fake_runs(gains):
    return [fake_run(a, s, gains.get(a, 0.0)) for a in CFG["arms"] for s in CFG["seeds"]]


def test_config_and_protocol_record():
    assert CFG["held_out_templates"] == [T] and len(CFG["arms"]) == 7 and CFG["seeds"] == [0, 1, 2, 3, 4] and CFG["baseline"] == "matched_random"
    text = (ROOT / "PROTOCOL.md").read_text()
    assert "Stage 8b record (2026-12-09" in text and "`held_out_templates: [compare_cx]`" in text and "Repeatability check" in text


def test_analysis_paired_against_baseline_and_no_pass_fail():
    an = analyse_selectors(fake_runs({"sift_d030": 5.0, "loss_hard_mining": -2.0}), fake_run("frozen", None, 0.0), CFG)
    d = an["minus_baseline"]["sift_d030"][f"heldout_conflict[{T}]"]
    assert d["mean"] == pytest.approx(5.0, abs=1e-6) and d["signs"]["positive"] == 5
    assert an["minus_baseline"]["loss_hard_mining"][f"heldout_conflict[{T}]"]["mean"] == pytest.approx(-2.0, abs=1e-6)
    assert "matched_random" not in an["minus_baseline"] and len(an["minus_baseline"]) == 6
    md = summary_md(an)
    assert "supported" not in md.lower() and "no pass/fail rule" in md.lower() and "criteri" not in md.lower().replace("not criteria", "")
    assert all("seen_plain_within_guard" in f for f in an["guard_flags"].values())


def test_analysis_refuses_missing_or_extra_runs():
    runs = fake_runs({})
    with pytest.raises(ValueError):
        analyse_selectors(runs[:-1], None, CFG)
    with pytest.raises(ValueError):
        analyse_selectors(runs + [runs[0]], None, CFG)


def test_job_dry_run_and_analysis(tmp_path):
    if not (ROOT / "data" / "dev" / "stage8" / "selection_seed0.json").exists():
        pytest.skip("Stage 8b data not built (scripts/build_stage8.py)")
    sys.argv = ["stage8_selectors.py"]
    m = _mod("stage8_selectors_t", "colab/stage8_selectors.py")
    args = type("A", (), {"dry_run": True, "seeds": "0-1", "out": str(tmp_path), "lora_r": 16, "batch_size": 16, "dtype": "auto",
                          "load_4bit": False, "skip_version_check": True})()
    m.cmd_run(args)
    runs = sorted(tmp_path.glob("run_*_seed*.json"))
    assert len(runs) == 14 and (tmp_path / "frozen.json").exists()
    r = json.loads(runs[0].read_text())
    assert r["n_eval_items"] == 2486 and r["n_train"] == 400 and r["held_out"][T]["n_conflict"] == 226
    again = json.loads((tmp_path / "frozen.json").read_text())["fingerprint"]
    m.cmd_run(args)                                                      # rerun skips completed runs, same fingerprint
    assert json.loads((tmp_path / "frozen.json").read_text())["fingerprint"] == again


def test_no_test_split_or_what_if_in_selection_or_build():
    for rel in ("scripts/build_stage8.py", "colab/stage8_selectors.py", "src/siftvqa/selectorstudy.py", "src/siftvqa/registry.py"):
        text = (ROOT / rel).read_text()
        assert "test.jsonl" not in text and "data/splits" not in text and "test_ext" not in text and "test_edits" not in text, rel
    for rel in ("scripts/build_stage8.py", "src/siftvqa/registry.py"):
        assert "eval_shortcuts" not in (ROOT / rel).read_text() and "what_if" not in (ROOT / rel).read_text(), rel


def test_diagnosis_partial_match_and_filters():
    d = _mod("diag", "scripts/diagnose_stage8a.py")
    prog = {"op": "GreaterThan",
            "left": {"op": "Count", "child": {"op": "FilterColor", "color": "orange", "child": {"op": "FilterShape", "shape": "circle", "child": {"op": "Scene"}}}},
            "right": {"op": "Count", "child": {"op": "FilterColor", "color": "red", "child": {"op": "Scene"}}}}
    assert d.filters(prog["left"]["child"]) == {"color": "orange", "shape": "circle"}
    objs = [{"color": "orange", "shape": "square"}]
    assert d.partial_match(prog, objs) == "compound colour"
    assert d.partial_match(prog, [{"color": "blue", "shape": "circle"}]) == "compound shape"
    assert d.partial_match(prog, [{"color": "blue", "shape": "square"}]) == "no partial match"
    assert d.pct([True, False]) == 50.0
