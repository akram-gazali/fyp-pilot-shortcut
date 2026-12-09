"""Stage 8a: fixed candidates and qualification rule, compare_cr (right-term what-if, evaluator-only), headroom report, job, no test file."""
import importlib.util
import json
import re
import subprocess
import sys

import pytest

from siftvqa import dsl
from siftvqa.config import ROOT, load_config
from siftvqa.eval_shortcuts import load_eval_shortcuts, score_what_if
from siftvqa.executor import answer_to_str, execute
from siftvqa.headroom import headroom_md, headroom_report
from siftvqa.scene import sample_scene
from siftvqa.seeding import make_rng
from siftvqa.splits import template_signature
from siftvqa.templates import TEMPLATES, build_program, question_text
from siftvqa.audit import answer_from_params

CFG = load_config(ROOT / "configs" / "stage8.yaml")
GCFG = load_config(ROOT / "configs" / "generator.yaml")
ES = load_eval_shortcuts(ROOT / "configs" / "eval_shortcuts_s8.yaml")


def test_candidates_and_rule_are_fixed():
    assert CFG["candidates"] == ["compare_cx", "compare_cc", "compare_cs", "compare_cr"]
    assert CFG["qualify_max_conflict_pct"] == 85.0 and CFG["qualify_min_conflict_items"] == 100
    assert CFG["arms"] == ["plain_random", "matched_random", "loss_hard_mining", "diversity", "d0_only", "sift_d030", "sift_d100"]
    assert CFG["seeds"] == [0, 1, 2, 3, 4] and CFG["baseline"] == "matched_random" and CFG["held_out_templates"] == ["compare_cx"]
    text = (ROOT / "PROTOCOL.md").read_text()
    assert "Version 5" in text and "compare_cr" in text and "evaluator-only" in text and "85%" in text


def test_compare_cr_program_text_signature_and_audit_agree():
    assert "compare_cr" not in TEMPLATES
    prog = build_program("compare_cr", {"color": "red", "shape": "square", "color_b": "blue"})
    assert question_text(prog) == "Are there more blue objects than red squares?"
    assert template_signature("compare_cr") == "gt(count(fc(S)),count(fc(fs(S))))"
    for i in range(30):
        sc = sample_scene(GCFG, make_rng("t8", i), f"t{i}")
        p = {"color": "red", "shape": "circle", "color_b": "green"}
        assert answer_to_str(execute(build_program("compare_cr", p), sc)) == answer_from_params("compare_cr", p, sc["objects"])


def test_right_term_what_if_changes_only_the_right_term():
    sc = sample_scene(GCFG, make_rng("t8", 1), "t1")
    p = {"color": "red", "shape": "square", "color_b": "blue"}
    q = {"template": "compare_cr", "program": dsl.to_dict(build_program("compare_cr", p)),
         "answer": answer_to_str(execute(build_program("compare_cr", p), sc))}
    got = score_what_if(q, sc, ES)["what_if"]
    assert set(got) == {"cmp_right_ignore_color", "cmp_right_ignore_shape"}
    assert got["cmp_right_ignore_color"]["program_str"] == "greater_than(count(filter_color[blue](scene)), count(filter_shape[square](scene)))"
    assert got["cmp_right_ignore_shape"]["program_str"] == "greater_than(count(filter_color[blue](scene)), count(filter_color[red](scene)))"
    left_only = {"template": "compare_cc", "program": dsl.to_dict(build_program("compare_cc", {"color_a": "red", "color_b": "blue"})), "answer": "yes"}
    assert set(score_what_if(left_only, sc, ES)["what_if"]) == {"cmp_left_ignore_color"}


def test_the_stage8_what_if_rules_are_evaluator_only():
    """No selector, registry, pool builder, training job or training config reads the what-if rules or fields."""
    for f in ("src/siftvqa/registry.py", "src/siftvqa/selectors.py", "scripts/run_selectors.py"):
        src = (ROOT / f).read_text()
        assert "eval_shortcuts" not in src and "what_if" not in src, f
    assert "eval_shortcuts" not in (ROOT / "configs" / "selection.yaml").read_text()
    pool = [json.loads(line) for line in open(ROOT / "data" / "dev" / "pool_r95.jsonl")] if (ROOT / "data" / "dev" / "pool_r95.jsonl").exists() else []
    assert not any("what_if" in r or "what_if_d" in r for r in pool)
    shortcuts = (ROOT / "configs" / "shortcuts.yaml").read_text()
    assert "compare_cr" not in shortcuts and "right" not in shortcuts


def _rows(template, n, n_conflict):
    return [{"qid": f"{template}{i}", "template": template, "answer": "no", "what_if_d": int(i < n_conflict),
             "what_if_d_per_shortcut": {"r": int(i < n_conflict)}} for i in range(n)]


def test_headroom_report_lists_all_four_and_applies_the_rule():
    rows = _rows("compare_cx", 200, 120) + _rows("compare_cc", 200, 150) + _rows("compare_cs", 200, 100) + _rows("compare_cr", 200, 60)
    preds = {}
    for r in rows:                                                    # conflict items: cx 70% right, cc 90% right, cs 85% right, cr 50% right
        k = {"compare_cx": 0.70, "compare_cc": 0.90, "compare_cs": 0.85, "compare_cr": 0.50}[r["template"]]
        idx = int(r["qid"][len(r["template"]):])
        preds[r["qid"]] = r["answer"] if (not r["what_if_d"] or idx < k * sum(x["template"] == r["template"] and x["what_if_d"] for x in rows)) else "yes"
    rep = headroom_report(rows, preds, CFG)
    by = {c["template"]: c for c in rep["candidates"]}
    assert [c["template"] for c in rep["candidates"]] == CFG["candidates"]
    assert by["compare_cx"]["qualifies"] and not by["compare_cc"]["qualifies"]          # 90% > 85
    assert by["compare_cs"]["qualifies"]                                                # exactly 85.0 is allowed
    assert by["compare_cr"]["accuracy_ok"] and not by["compare_cr"]["enough_conflict_items"] and not by["compare_cr"]["qualifies"]   # 60 < 100
    assert rep["qualifying"] == ["compare_cx", "compare_cs"] and "DEV / PILOT ONLY" in rep["BANNER"]
    md = headroom_md(rep)
    assert all(t in md for t in CFG["candidates"]) and "DEV / PILOT ONLY" in md
    with pytest.raises(ValueError, match="every candidate"):
        headroom_report(rows[:600], preds, CFG)                                          # compare_cr missing


def _mod(path, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_scripts_and_job_read_no_test_file_and_job_is_wired():
    for f in ("scripts/build_stage8a.py", "colab/stage8a_headroom.py", "src/siftvqa/headroom.py", "src/siftvqa/scoring.py", "src/siftvqa/registry.py"):
        src = (ROOT / f).read_text()
        assert not re.search(r"data/splits|test_edits|test\.jsonl|scene_split|test_ext|\"splits\"|assign_scenes", src), f
    job = (ROOT / "colab" / "stage8a_headroom.py").read_text()
    assert "require_gpu" in job and "headroom_report" in job and "merge_scores" in job and "nvidia-smi" not in job


def test_dry_run_job_writes_report_and_scores(tmp_path):
    if not (ROOT / "data" / "manifests" / "stage8a_manifest.json").exists() or not (ROOT / "data" / "dev" / "stage8" / "eval_candidates.jsonl").exists():
        pytest.skip("Stage 8a data not built here")
    r = subprocess.run([sys.executable, str(ROOT / "colab" / "stage8a_headroom.py"), "run", "--dry-run", "--out", str(tmp_path)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-800:]
    rep = json.loads((tmp_path / "headroom.json").read_text())
    assert rep["dry_run"] and len(rep["candidates"]) == 4
    from siftvqa.registry import load_scores
    s = load_scores(tmp_path / "pool_scores.npz")
    assert len(s["loss"]) == len(s["emb"]) == 14400


def test_answer_token_check_stops_on_a_bad_layout():
    job = _mod("colab/stage8a_headroom.py", "s8a")

    class Tok:
        def encode(self, text, add_special_tokens=False):
            return list(range(3 if text.startswith("no") else 2))

    class Proc:
        tokenizer = Tok()

    with pytest.raises(SystemExit, match="STOP"):
        job.check_answer_tokens(Proc(), [{"answer": "yes"}, {"answer": "no"}])
    job.check_answer_tokens(Proc(), [{"answer": "yes"}])
