"""CLEVR adapter (Stage 8c, dev): executor, families, what-if, sampling, report; no network, no data."""
import importlib.util

from siftvqa import clevr
from siftvqa.config import ROOT

# scene: 0 large red cube, 1 small red sphere, 2 small blue cube, 3 small blue sphere, 4 large green cube
OBJ = [("large", "red", "rubber", "cube"), ("small", "red", "rubber", "sphere"), ("small", "blue", "metal", "cube"),
       ("small", "blue", "metal", "sphere"), ("large", "green", "rubber", "cube")]
SCENE = {"objects": [dict(zip(("size", "color", "material", "shape"), o)) for o in OBJ], "relationships": {"left": [[] for _ in OBJ]}}


def chain(*filters, count=True):
    prog, prev = [{"function": "scene", "inputs": []}], 0
    for f, v in filters:
        prog.append({"function": f, "inputs": [prev], "value_inputs": [v]})
        prev = len(prog) - 1
    return prog


def branch(prog, *filters):
    start = len(prog)
    prog.append({"function": "scene", "inputs": []})
    prev = start
    for f, v in filters:
        prog.append({"function": f, "inputs": [prev], "value_inputs": [v]})
        prev = len(prog) - 1
    prog.append({"function": "count", "inputs": [prev]})
    return len(prog) - 1


def cmp_program(fn, left, right):
    prog = []
    a, b = branch(prog, *left), branch(prog, *right)
    prog.append({"function": fn, "inputs": [a, b]})
    return prog


def test_executor_counts_exist_compare():
    ex = chain(("filter_color", "red"), ("filter_shape", "cube")) + [{"function": "exist", "inputs": [2]}]
    assert clevr.execute(ex, SCENE) == "yes"
    ex2 = chain(("filter_color", "green"), ("filter_shape", "sphere")) + [{"function": "exist", "inputs": [2]}]
    assert clevr.execute(ex2, SCENE) == "no"
    assert clevr.execute(cmp_program("greater_than", [("filter_color", "red")], [("filter_color", "green")]), SCENE) == "yes"
    assert clevr.execute(cmp_program("equal_integer", [("filter_color", "red")], [("filter_color", "blue")]), SCENE) == "yes"
    assert clevr.execute(cmp_program("less_than", [("filter_color", "red")], [("filter_color", "blue")]), SCENE) == "no"


def test_structure_families():
    assert clevr.structure(cmp_program("greater_than", [("filter_color", "red"), ("filter_shape", "cube")], [("filter_color", "blue")]))[0] == "cmp_L2_R1"
    assert clevr.structure(cmp_program("less_than", [("filter_color", "red")], [("filter_color", "blue"), ("filter_size", "small")]))[0] == "cmp_L1_R2"
    assert clevr.structure(cmp_program("equal_integer", [("filter_color", "red")], [("filter_color", "blue")]))[0] is None     # no compound branch
    assert clevr.structure(cmp_program("equal_integer", [("filter_color", "red"), ("filter_shape", "cube")], [("filter_color", "blue")]))[0] == "eq_compound"
    ex = chain(("filter_color", "red"), ("filter_shape", "cube")) + [{"function": "exist", "inputs": [2]}]
    assert clevr.structure(ex)[0] == "exist_f2"
    rel = [{"function": "scene", "inputs": []}, {"function": "relate", "inputs": [0], "value_inputs": ["left"]}, {"function": "exist", "inputs": [1]}]
    assert clevr.structure(rel)[0] is None                                   # relate programs are outside the candidate families


def test_what_if_marks_conflict():
    # "Is there a green sphere?" is false; dropping the shape (green things exist) makes the what-if answer yes -> conflict, intended no
    prog = chain(("filter_color", "green"), ("filter_shape", "sphere")) + [{"function": "exist", "inputs": [2]}]
    rules = clevr.what_if(prog, SCENE, "no")
    assert {r["attribute"] for r in rules} == {"color", "shape"} and any(r["differs"] for r in rules)
    # "Is there a red cube?" is true; dropping filters keeps it true -> no conflict
    ok = chain(("filter_color", "red"), ("filter_shape", "cube")) + [{"function": "exist", "inputs": [2]}]
    assert not any(r["differs"] for r in clevr.what_if(ok, SCENE, "yes"))


def test_all_items_sample_and_report():
    qs = [{"question_index": 1, "image_index": 0, "image_filename": "a.png", "question": "q1", "answer": "no",
           "program": chain(("filter_color", "green"), ("filter_shape", "sphere")) + [{"function": "exist", "inputs": [2]}]},
          {"question_index": 2, "image_index": 0, "image_filename": "a.png", "question": "q2", "answer": "yes",
           "program": chain(("filter_color", "red"), ("filter_shape", "cube")) + [{"function": "exist", "inputs": [2]}]},
          {"question_index": 3, "image_index": 0, "image_filename": "a.png", "question": "wrong", "answer": "no",          # dataset disagrees with the executor
           "program": chain(("filter_color", "red"), ("filter_shape", "cube")) + [{"function": "exist", "inputs": [2]}]}]
    items, rep = clevr.all_items(qs, {0: SCENE}, "valB")
    assert rep["executor_mismatch"] == 1 and len(items) == 2 and sum(i["conflict"] for i in items) == 1
    s = clevr.sample_items(items, {"conflict": 5, "non_conflict": 5}, 0)
    assert len(s) == 2 and s == clevr.sample_items(items, {"conflict": 5, "non_conflict": 5}, 0)
    rows = clevr.family_report(items, {i["key"]: i["truth"] for i in items}, {"max_conflict_pct": 85.0, "min_conflict_items": 100}, qualify_split="valB")
    assert len(rows) == len(clevr.FAMILIES) and rows[0]["conflict_pct"] == 100.0 and rows[0]["qualifies"] is False      # floor of 100 items not met


def test_job_never_reads_a_test_split_and_commits_no_data():
    src = (ROOT / "colab" / "stage8c_checks.py").read_text() + (ROOT / "src" / "siftvqa" / "clevr.py").read_text()
    assert "test.jsonl" not in src and "splits/test" not in src
    assert "images/trainA" not in src and "trainA_scenes" not in src and "trainA_questions" not in src       # trainA is not fetched
    assert '"data" / "clevr"' in (ROOT / "colab" / "stage8c_checks.py").read_text()
    gi = (ROOT / ".gitignore").read_text()
    assert "data/*" in gi


def test_protocol_has_stage8c_rules_before_the_run():
    t = (ROOT / "PROTOCOL.md").read_text()
    s = t[t.index("# Stage 8c: feasibility checks"):]
    for needle in ("**resolution 224**", "<= 85%", "trainA is not downloaded", "be92141c8d0ceb98596a923c308ac2bbb4a7c466", "384 px", "--no-save-logprobs"):
        assert needle in s, needle
