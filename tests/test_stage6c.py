"""Stage 6c: the dev held-out template compare_cx, evaluator-only what-if shortcuts, held-out conflict report and analysis."""
import json

import pytest

from siftvqa import dsl, templates
from siftvqa.audit import answer_from_params
from siftvqa.config import ROOT, load_config, sha256_file
from siftvqa.devdata import dev_scenes, held_out_eval, main_scene_hashes
from siftvqa.eval_shortcuts import load_eval_shortcuts, score_what_if
from siftvqa.executor import answer_to_str, execute
from siftvqa.heldout import analyse_heldout, reading_rule, repeatability, summary_md
from siftvqa.splits import template_signature
from siftvqa.vlm_eval import held_out_conflict_report

GCFG = load_config(ROOT / "configs" / "generator.yaml")
DCFG = load_config(ROOT / "configs" / "dev.yaml")
CFG = load_config(ROOT / "configs" / "stage6c.yaml")
ES = load_eval_shortcuts(ROOT / "configs" / "eval_shortcuts.yaml")


@pytest.fixture(scope="module")
def small():
    forbidden = main_scene_hashes({**GCFG, "n_scenes": 100})
    scenes, _ = dev_scenes(GCFG, "dev", "eval", 40, forbidden)
    return scenes, held_out_eval(scenes, "compare_cx", 2, DCFG, GCFG, ES)


def test_template_has_the_structure_of_compare_cs_with_its_own_signature():
    assert templates.TEMPLATES == ["count_cs", "exists_cs", "compare_shape", "compare_cs"]          # generation untouched
    assert template_signature("compare_cx") == "gt(count(fc(fs(S))),count(fc(S)))" != template_signature("compare_cs")
    assert template_signature("compare_cs") == "gt(count(fc(fs(S))),count(fs(S)))"
    assert template_signature("count_cs") in template_signature("compare_cx")                       # left term is the count_cs program
    prog = templates.build_program("compare_cx", {"color": "red", "shape": "square", "color_b": "blue"})
    assert templates.question_text(prog) == "Are there more red squares than blue objects?"
    objs = [{"color": "red", "shape": "square"}, {"color": "red", "shape": "square"}, {"color": "blue", "shape": "circle"}]
    assert answer_to_str(execute(prog, {"objects": objs})) == answer_from_params("compare_cx", {"color": "red", "shape": "square", "color_b": "blue"}, objs) == "yes"
    assert CFG["held_out_template"] == "compare_cx" and CFG["held_out_template"] not in templates.TEMPLATES


def test_what_if_shortcuts_are_computed_and_only_change_intended_no(small):
    scenes, (rows, edits, edited) = small
    assert rows and edits and len(edited) == 2 * len(edits)
    by = {s["scene_id"]: s for s in scenes}
    n_conflict = 0
    for r in rows:
        assert r["template"] == "compare_cx" and r["shortcuts"] == {} and r["d"] == 0            # frozen machinery does not apply
        again = score_what_if(r, by[r["scene_id"]], ES)
        assert again["what_if_d"] == r["what_if_d"] and set(again["what_if"]) == {"cmp_left_ignore_color", "cmp_left_ignore_shape"}
        if r["answer"] == "yes":
            assert r["what_if_d"] == 0                    # dropping a filter can only raise the left count
        n_conflict += r["what_if_d"]
    assert 0 < n_conflict < len(rows)
    assert len({r["qid"] for r in rows}) == len(rows)


def test_eval_shortcuts_file_and_frozen_file_untouched():
    assert all(s["term"] == "left" and s["rule"] in ("drop_color", "drop_shape") for s in ES)
    frozen = json.loads((ROOT / "data" / "manifests" / "stage3_splits_manifest.json").read_text())["shortcuts_sha256"]
    assert sha256_file(ROOT / "configs" / "shortcuts.yaml") == frozen


def test_dev_pool_never_contains_the_new_held_out():
    pool = [json.loads(line) for line in open(ROOT / "data" / "dev" / "pool_r95.jsonl")] if (ROOT / "data" / "dev" / "pool_r95.jsonl").exists() else []
    sig = template_signature("compare_cx")
    assert not any(r["signature"] == sig or r["template"] == "compare_cx" for r in pool)


def test_stage6c_code_never_reads_a_test_file():
    for f in ("scripts/build_stage6c.py", "colab/stage6c_heldout.py", "scripts/analyse_stage6c.py", "src/siftvqa/heldout.py", "src/siftvqa/eval_shortcuts.py"):
        text = (ROOT / f).read_text()
        assert "test.jsonl" not in text and "test_edits" not in text and '"splits" /' not in text and "SPL" not in text, f


def test_held_out_conflict_report():
    rows = [{"qid": f"q{i}", "answer": a, "what_if_d": d, "what_if_d_per_shortcut": {"x": d}}
            for i, (a, d) in enumerate([("no", 1), ("no", 1), ("no", 0), ("yes", 0), ("yes", 0)])]
    preds = {"q0": "no", "q1": "yes", "q2": "no", "q3": "yes", "q4": "no"}
    r = held_out_conflict_report(rows, preds)
    assert (r["n_conflict"], r["conflict_pct"]) == (2, 50.0) and r["conflict_intended_answers"] == {"yes": 0, "no": 2}
    assert r["non_conflict_yes"] == {"n": 2, "pct": 50.0} and r["non_conflict_no"] == {"n": 1, "pct": 100.0} and r["by_rule"] == {"x": 2}


def make_runs(primary, seen=96.0, yes=97.0):
    runs = []
    for arm in CFG["arms"]:
        for s in CFG["seeds"]:
            items = {f"q{i}": int(i < primary[arm][s]) for i in range(100)}
            runs.append({"arm": arm, "seed": s, "held_out_conflict_items": items, "loss_last10": 0.1,
                         "selected_d1": {"shortcut_applicable": {"d1_pct": 5.0}},
                         "held_out_conflict": {"conflict_pct": float(primary[arm][s]), "n_conflict": 100,
                                               "non_conflict_yes": {"pct": yes if arm != "shortcut_aware" else yes}, "non_conflict_no": {"pct": 90.0}},
                         "joint": {"held_out": {"joint_pct": 80.0}}, "conflict": {"all_with_a_shortcut": {"conflict_pct": 92.0}},
                         "plain": {"held_out_pct": 95.0, "seen_pct": seen},
                         "diagnostics": {"relevant_edit": {"auc": 0.9}, "original_auc": 0.95}})
    return runs


def test_analysis_and_reading_rule():
    primary = {"matched_random": [80, 82, 84, 81, 83], "sa_d030": [84, 86, 88, 85, 87], "shortcut_aware": [88, 91, 92, 88, 92]}
    an = analyse_heldout(make_runs(primary), None, CFG, 0.2387)
    assert an["minus_baseline"]["shortcut_aware"]["primary_heldout_conflict"]["mean"] == 8.2
    assert an["minus_baseline"]["shortcut_aware"]["primary_heldout_conflict"]["signs"]["positive"] == 5
    assert an["reading_rule"]["shortcut_aware"]["supported_on_dev"] and an["reading_rule"]["sa_d030"]["supported_on_dev"]
    assert "UNRELIABLE" not in an["primary_paired"]["shortcut_aware"]
    assert set(an["primary_paired"]["sa_d030"]["items_for_3_point_margin"]) == {"k=5", "k=8"}
    assert an["BANNER"] in summary_md(an)
    with pytest.raises(ValueError):
        analyse_heldout(make_runs(primary)[:-1], None, CFG, 0.2387)                         # nothing may be dropped
    flat = {a: [80] * 5 for a in primary}
    assert "UNRELIABLE" in analyse_heldout(make_runs(flat), None, CFG, 0.2387)["primary_paired"]["sa_d030"]


def test_reading_rule_boundaries():
    d = lambda mean, lo, seen, yes: {"primary_heldout_conflict": {"mean": mean, "ci95": [lo, mean + 1]},
                                    "plain_seen": {"mean": seen}, "non_conflict_yes": {"mean": yes}}
    ok = reading_rule(d(3.0, 0.1, -2.0, -2.0), CFG)
    assert ok["supported_on_dev"]
    assert not reading_rule(d(2.99, 0.1, 0, 0), CFG)["supported_on_dev"]
    assert not reading_rule(d(5, 0.0, 0, 0), CFG)["supported_on_dev"]                       # interval must exclude 0
    assert not reading_rule(d(5, 1, -2.01, 0), CFG)["supported_on_dev"]
    assert not reading_rule(d(5, 1, 0, -2.01), CFG)["supported_on_dev"]


def test_repeatability():
    run = lambda seen, conf: {"plain": {"seen_pct": seen}, "conflict": {"all_with_a_shortcut": {"conflict_pct": conf}}}
    r = repeatability({("a", 0): run(97.0, 93.0)}, {("a", 0): run(96.5, 93.0), ("b", 0): run(1, 1)})
    assert r["n_values"] == 2 and r["n_identical"] == 1 and r["mean_abs_difference"] == 0.25


def test_jobs_stop_at_once_without_a_gpu():
    import importlib.util
    from types import SimpleNamespace
    pytest.importorskip("torch")
    import torch
    if torch.cuda.is_available():
        pytest.skip("a GPU is present")
    spec = importlib.util.spec_from_file_location("s4gpu", ROOT / "colab" / "stage4_feasibility.py")
    s4 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s4)
    s4.require_gpu(SimpleNamespace(dry_run=True))                      # dry runs are allowed on the CPU
    with pytest.raises(SystemExit, match="no GPU"):
        s4.require_gpu(SimpleNamespace(dry_run=False))
    for f in ("stage6_variance", "stage6b_dose", "stage6c_heldout"):
        assert "s4.require_gpu(args)" in (ROOT / "colab" / f"{f}.py").read_text(), f
    for cell in ("STAGE6_CELL", "STAGE6B_CELL", "STAGE6C_CELL"):
        assert "nvidia-smi -L" in (ROOT / "kaggle" / f"{cell}.md").read_text(), cell
