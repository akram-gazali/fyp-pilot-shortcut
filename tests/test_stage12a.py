"""Stage 12A: case-targeted scenes, wordings, statistics, calibration, outcome table, attribution, job gates (no model, no GPU)."""
import copy
import hashlib
import importlib.util
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from siftvqa import stage12a as an
from siftvqa import stage12data as s12
from siftvqa.config import ROOT, load_config, sha256_file
from siftvqa.eval_shortcuts import load_eval_shortcuts
from siftvqa.executor import execute
from siftvqa.leakage import scene_hash
from siftvqa.models.base import answer_table
from siftvqa.scene import BOUND, render, sample_scene
from siftvqa.seeding import make_rng
from siftvqa.templates import TEMPLATES, WORDINGS, build_program, question_text, sample_params, wording_answer, wording_text


def _module(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


CFG = load_config(ROOT / "configs" / "stage12a.yaml")
GCFG = load_config(ROOT / "configs" / "generator.yaml")
WHAT_IF = load_eval_shortcuts(ROOT / "configs" / "eval_shortcuts.yaml")
JOB = _module("stage12a_frozen", "colab/stage12a_frozen.py")
BUILD = _module("build_stage12a", "scripts/build_stage12a.py")
MANIFEST = json.loads((ROOT / "data" / "manifests" / "stage12a_manifest.json").read_text())


@pytest.fixture(scope="module")
def built():
    """Both splits built in memory, with an empty set of earlier scenes (distinctness from earlier stages has its own test)."""
    forbidden, out = set(), {}
    for split in ("dev", "test"):
        out[split] = s12.build_split(split, CFG, GCFG, WHAT_IF, forbidden)
    return out


def base_rows(rows):
    return [r for r in rows if r["kind"] == "w_more"]


# ------------------------------------------------------------------ cases, counts, labels
def test_config_is_active_and_counts_are_scored_after_the_space():
    assert CFG["active"] is True and CFG["count_scoring_decision"] == "after_space" and JOB.COUNT_PREFIX == " "


@pytest.mark.parametrize("split,per_case", [("dev", 60), ("test", 100)])
def test_case_counts_and_splits(built, split, per_case):
    rows = base_rows(built[split][1])
    assert Counter(r["case"] for r in rows) == {c: per_case for c in s12.CASES}
    sub = Counter((r["case"], r["sub"]) for r in rows)
    assert sub["B1_gt", "near"] == sub["B1_gt", "far"] == per_case // 2
    assert [sub["B2_eq", f"k{k}"] for k in (1, 2, 3)] == CFG["b2_k"][split]
    assert [sum(r["sub"] == "near" and r["c2"] == k for r in rows) for k in (1, 2, 3)] == list(s12._split_evenly(per_case // 2, (1, 2, 3)).values())


def test_labels_counts_and_limits(built):
    for split in ("dev", "test"):
        scenes, rows, _e, _ed = built[split]
        by_id = {s["scene_id"]: s for s in scenes}
        for r in base_rows(rows):
            objs = by_id[r["scene_id"]]["objects"]
            p = r["params"]
            c1 = sum(o["color"] == p["color"] and o["shape"] == p["shape_a"] for o in objs)
            c2 = sum(o["shape"] == p["shape_b"] for o in objs)
            assert (c1, c2) == (r["c1"], r["c2"]) and s12.case_of(c1, c2) == r["case"]
            assert max(c1, c2) <= 5 and 3 <= len(objs) <= 8 and len({o["color"] for o in objs}) <= 3 and p["shape_a"] != p["shape_b"]
            if r["sub"] == "near":
                assert c1 - c2 == 1 and c2 in (1, 2, 3) and r["answer"] == "yes"
            if r["sub"] == "far":
                assert c1 - c2 >= 2
            if r["case"] == "B3_lt":
                assert c2 in (2, 3)
            if r["case"] == "B4_lt0":
                assert c2 in (1, 2, 3)
        for r in rows:
            if r["kind"] == "count_c1":
                assert r["answer"] == str(r["c1"]) and r["question"] == question_text(build_program("count_cs", r["params"]))
            if r["kind"] == "count_c2":
                assert r["answer"] == str(r["c2"]) and r["question"] == question_text(build_program("count_s", r["params"]))


def test_objects_obey_the_placement_rule(built):
    for sc in built["test"][0] + built["test"][3]:
        o = sc["objects"]
        for i, a in enumerate(o):
            assert GCFG["size_range"][0] <= a["size"] <= GCFG["size_range"][1]
            for b in o[i + 1:]:
                assert (a["x"] - b["x"]) ** 2 + (a["y"] - b["y"]) ** 2 >= (BOUND * (a["size"] + b["size"]) + GCFG["placement_margin"]) ** 2


def test_every_case_draws_totals_from_the_same_multiset(built):
    for split in ("dev", "test"):
        rows = base_rows(built[split][1])
        want = s12.total_multiset(CFG["b2_k"][split])[1]
        for case in s12.CASES:
            assert Counter(r["n_objects"] for r in rows if r["case"] == case) == want


def test_distractors_are_crossed_and_present_means_flagged(built):
    for split in ("dev", "test"):
        rows = base_rows(built[split][1])
        for case in s12.CASES:
            mine = [r for r in rows if r["case"] == case]
            assert Counter((r["shape_only"], r["colour_only"]) for r in mine) == {
                (a, b): len(mine) // 4 for a in (False, True) for b in (False, True)}
        scenes = {s["scene_id"]: s for s in built[split][0]}
        for r in rows:
            objs, p = scenes[r["scene_id"]]["objects"], r["params"]
            assert r["shape_only"] == any(o["shape"] == p["shape_a"] and o["color"] != p["color"] for o in objs)
            assert r["colour_only"] == any(o["color"] == p["color"] and o["shape"] != p["shape_a"] for o in objs)
            if r["case"] == "B1_gt":
                assert r["flag_drop_color"] == 0 and r["flag_drop_shape"] == 0
            else:
                assert r["flag_drop_color"] == int(r["shape_only"]) and r["flag_drop_shape"] == int(r["colour_only"])


def test_wording_answers_match_the_protocol_table():
    want = {"w_more": "yes no no no no", "w_fewer": "no no yes yes no", "w_scope": "yes no no no no", "w_same": "no yes no no yes",
            "w_order": "yes no no no no"}
    counts = [(3, 1), (2, 2), (1, 2), (0, 2), (0, 0)]                 # B1 to B5
    for w, answers in want.items():
        assert [wording_answer(w, *c) for c in counts] == answers.split()


def test_w_order_always_equals_w_more_and_texts(built):
    for split in ("dev", "test"):
        by = {(r["scene_id"], r["kind"]): r for r in built[split][1]}
        for sid, kind in list(by):
            if kind == "w_more":
                assert by[sid, "w_order"]["answer"] == by[sid, "w_more"]["answer"]
    prog = build_program("compare_cs", {"color": "red", "shape_a": "square", "shape_b": "circle"})
    assert [wording_text(w, prog) for w in WORDINGS] == [
        "Are there more red squares than circles?", "Are there fewer red squares than circles?",
        "Are there more red squares than circles of any colour?", "Are there the same number of red squares as circles?",
        "Are there fewer circles than red squares?"]


def test_edits_flip_or_keep_w_more_and_record_their_landing_case(built):
    scenes, rows, edits, edited = built["test"]
    by_id = {s["scene_id"]: s for s in scenes + edited}
    base = {r["scene_id"]: r for r in base_rows(rows)}
    assert len(edits) == len(base) == 500
    for e in edits:
        r = base[e["scene_id"]]
        _cmp, c1p, c2p = s12.programs(r["params"])
        for name, same in (("relevant", False), ("irrelevant", True)):
            x = e[name]
            c1, c2 = execute(c1p, by_id[x["scene_id"]]), execute(c2p, by_id[x["scene_id"]])
            assert (c1, c2, s12.case_of(c1, c2)) == (x["c1"], x["c2"], x["case"])
            assert x["answer"] == ("yes" if c1 > c2 else "no") and (x["answer"] == r["answer"]) == same
            assert x["kind"] != "multi" or name == "relevant"


def test_dev_and_test_share_no_original_or_edited_scene(built):
    dev = [scene_hash(s) for s in built["dev"][0]]
    test = [scene_hash(s) for s in built["test"][0] + built["test"][3]]
    assert len(set(dev)) == len(dev) and len(set(test)) == len(test) and not set(dev) & set(test)


def test_cta_subset_is_stratified(built):
    rows = built["test"][1]
    ids = s12.cta_subset(rows, CFG)
    base = {r["scene_id"]: r for r in base_rows(rows)}
    assert len(ids) == 200 and Counter(base[i]["case"] for i in ids) == {c: 40 for c in s12.CASES}
    assert Counter(base[i]["sub"] for i in ids if base[i]["case"] == "B1_gt") == {"near": 20, "far": 20}
    assert Counter(base[i]["sub"] for i in ids if base[i]["case"] == "B2_eq") == {"k1": 14, "k2": 13, "k3": 13}


# ------------------------------------------------------------------ distinct from every earlier scene
def test_every_script_that_makes_scenes_is_covered_by_the_forbidden_set():
    """A new builder that samples or edits scenes must be added to build_stage12a.earlier_scenes and to this list."""
    pat = re.compile(r"\b(sample_scene|make_paired_edits|cov_scenes|tint_scenes|dev_scenes|held_out_eval|eval_set|new_scenes)\(")
    users = {p.relative_to(ROOT).as_posix() for d in ("scripts", "src", "colab") for p in (ROOT / d).rglob("*.py") if pat.search(p.read_text())}
    covered = {"scripts/" + n for n in (
        "gen_pool.py", "tune_generator.py", "build_edits.py", "build_dev.py", "build_test_ext.py", "build_test_ext2.py", "build_stage6b.py",
        "build_stage6c.py", "build_stage7.py", "build_stage8.py", "build_stage8a.py", "build_stage9.py", "build_stage10b.py",
        "build_stage11a.py", "build_stage12a.py", "diagnose_stage8a.py", "analyse_stage6b_followup.py", "analyse_stage12_0.py")}
    covered |= {"src/siftvqa/" + n for n in ("scene.py", "devdata.py", "edits.py", "compsplit.py", "planted.py", "stage12data.py")}
    # Stage 12B comes after 12A: build_stage12b forbids every 12A scene itself, so 12A's set does not change. A later builder must forbid 12B's.
    covered |= {"src/siftvqa/stage12bdata.py"}
    assert users - covered == set()


def test_manifest_records_every_earlier_source_and_no_mismatch():
    assert set(MANIFEST["earlier_scene_hashes_by_source"]) == {
        "main", "tuning", "dev_pool", "dev_eval", "dev_eval_edits", "dev_cx_edits", "test_ext", "test_ext_edits", "test_ext2", "stage11a",
        "stage10b", "test_edits"}
    assert all(v > 0 for v in MANIFEST["earlier_scene_hashes_by_source"].values()) and MANIFEST["label_audit_mismatches"] == 0


@pytest.mark.slow
def test_built_files_share_no_scene_with_any_earlier_stage():
    if not (ROOT / "data" / "stage12a" / "scenes_test.jsonl").exists():
        pytest.skip("run scripts/build_stage12a.py first")
    if not (ROOT / "data" / "test_edits").exists():
        pytest.skip("run scripts/build_edits.py first")
    earlier = set().union(*BUILD.earlier_scenes(GCFG).values())
    split = {s: [scene_hash(json.loads(x)) for x in open(ROOT / "data" / "stage12a" / f"scenes_{s}.jsonl")] for s in ("dev", "test")}
    assert len(earlier) == MANIFEST["n_earlier_scene_hashes"]
    assert not earlier & set(split["dev"] + split["test"]) and not set(split["dev"]) & set(split["test"])


# ------------------------------------------------------------------ earlier generator output is byte-identical
def test_every_earlier_template_renders_and_reads_byte_identically():
    """Digest of scenes, images and question text of every earlier template; taken from the Stage 11a commit (8ad35fc)."""
    templates = [*TEMPLATES, "compare_cc", "compare_cx", "compare_cr", "count_c", "count_s", "exists_c", "exists_s", "left_cc"]
    h = hashlib.sha256()
    for i in range(60):
        sc = sample_scene(GCFG, make_rng("digest12", i), f"x{i}")
        h.update(json.dumps(sc, sort_keys=True).encode())
        h.update(render(sc).tobytes())
        for t in templates:
            params = sample_params(t, sc, GCFG, make_rng("digest12", i, t))
            h.update(question_text(build_program(t, params)).encode())
    assert h.hexdigest() == OLD_DIGEST


OLD_DIGEST = "db13a928b07c52d16ba1da8f1095419eed02ff309acb6c9fd274454cc6fce500"


# ------------------------------------------------------------------ statistics against published or hand-computed values
def test_wilson_against_newcombe_1998():
    """Newcombe (1998), Statistics in Medicine 17:857, Table I, score method without continuity correction."""
    assert [round(x, 4) for x in an.wilson(81, 263)] == [0.2553, 0.3662]
    assert [round(x, 4) for x in an.wilson(15, 148)] == [0.0624, 0.1605]
    assert [round(x, 4) for x in an.wilson(0, 20)] == [0.0, 0.1611]
    assert [round(x, 4) for x in an.wilson(1, 29)] == [0.0061, 0.1718]


def test_fisher_exact_hand_values():
    # Fisher's tea tasting: [[3,1],[1,3]] -> (1 + 16 + 16 + 1) / 70
    assert an.fisher_exact(3, 1, 1, 3) == pytest.approx(34 / 70)
    # margins 4, 4 / 4, 4 with all on the diagonal: (1 + 1) / 70
    assert an.fisher_exact(4, 0, 0, 4) == pytest.approx(2 / 70)
    assert an.fisher_exact(0, 10, 0, 10) == 1.0


def test_mcnemar_exact_hand_values():
    assert an.mcnemar_exact(1, 9) == pytest.approx(2 * (1 + 10) / 1024)
    assert an.mcnemar_exact(5, 5) == 1.0 and an.mcnemar_exact(0, 0) == 1.0
    assert an.mcnemar_exact(0, 6) == pytest.approx(2 / 64)


def test_cmh_hand_values():
    """Two strata [[10,5],[5,10]] and [[8,2],[4,6]] by hand: a - E(a) = 2.5 + 2 = 4.5; variances
    15*15*15*15/(900*29) = 1.939655 and 10*10*12*8/(400*19) = 1.263158; chi2 = 20.25 / 3.202813 = 6.32256;
    MH OR = (100/30 + 48/20) / (25/30 + 8/20)."""
    r = an.cmh({"s1": (10, 5, 5, 10), "s2": (8, 2, 4, 6)})
    assert r["chi2"] == pytest.approx(20.25 / (50625 / 26100 + 9600 / 7600))
    assert r["p"] == pytest.approx(math.erfc(math.sqrt(r["chi2"] / 2)))
    assert r["or_mh"] == pytest.approx((100 / 30 + 48 / 20) / (25 / 30 + 8 / 20)) and r["direction"] is True


def test_cmh_against_the_ucb_admissions_example():
    """R's mantelhaen.test(UCBAdmissions, correct = FALSE): Mantel-Haenszel X-squared = 1.5246, p = 0.2169, common OR 0.9047.
    Cells per department: male admitted, male rejected, female admitted, female rejected."""
    ucb = {"A": (512, 313, 89, 19), "B": (353, 207, 17, 8), "C": (120, 205, 202, 391), "D": (138, 279, 131, 244),
           "E": (53, 138, 94, 299), "F": (22, 351, 24, 317)}
    r = an.cmh(ucb)
    assert round(r["chi2"], 4) == 1.5246 and round(r["p"], 4) == 0.2169 and round(r["or_mh"], 4) == 0.9047 and r["direction"] is False


def test_cmh_skips_and_lists_uninformative_strata():
    r = an.cmh({"a": (0, 0, 1, 1), "b": (1, 1, 0, 0), "c": (0, 3, 0, 3), "d": (3, 0, 3, 0), "e": (2, 1, 1, 2)})
    assert r["skipped"] == {"a": "no flagged", "b": "no unflagged", "c": "no error variation", "d": "no error variation"}
    assert r["n_strata"] == 1
    assert an.cmh({"a": (0, 0, 1, 1)}) == {"p": 1.0, "chi2": None, "or_mh": None, "direction": False, "n_strata": 0,
                                          "skipped": {"a": "no flagged"}}


def test_holm():
    out = an.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert out == {"a": pytest.approx(0.03), "c": pytest.approx(0.06), "b": pytest.approx(0.06)}


def test_worst_case_bootstrap_resamples_within_each_case(monkeypatch):
    """Cases of different sizes: every draw must resample each case from its own scenes only, to its own size."""
    calls = []

    class Spy(random.Random):
        def choices(self, population, k=1):
            calls.append((len(population), k, frozenset(population)))
            return super().choices(population, k=k)

    monkeypatch.setattr(an.random, "Random", Spy)
    an.worst_case_bootstrap({"x": [1, 1, 1], "y": [0] * 5}, {"x": [0] * 3, "y": [1] * 5}, draws=4, seed=0)
    assert Counter(calls) == {(3, 3, frozenset({(1, 0)})): 4, (5, 5, frozenset({(0, 1)})): 4}


def test_worst_case_bootstrap_difference_and_p():
    good = {c: [1] * 40 for c in s12.CASES}
    bad = {**good, "B2_eq": [0] * 40}
    r = an.worst_case_bootstrap(good, bad, draws=200, seed=1)
    assert r["diff"] == 1.0 and r["ci"] == [1.0, 1.0] and r["p"] == pytest.approx(2 * 1 / 201)
    same = an.worst_case_bootstrap(bad, bad, draws=200, seed=1)
    assert same["diff"] == 0 and same["p"] == 1.0


# ------------------------------------------------------------------ self-consistency
def test_self_consistency_on_hand_made_answers():
    def scene(case, c1, c2, got1, got2, says_yes):
        w = {"w_more": {"raw": says_yes, "cal": says_yes, "truth": c1 > c2}}
        return {"case": case, "sub": s12.sub_of(c1, c2), "c1": c1, "c2": c2, "w": w, "count": {"count_c1": got1, "count_c2": got2}}

    scenes = [scene("B2_eq", 2, 2, 2, 2, False),     # counts right, answer agrees (2 > 2 is no)
              scene("B2_eq", 2, 2, 2, 2, True),      # counts right, answer disagrees
              scene("B1_gt", 3, 1, 1, 2, False),     # a count wrong, answer agrees with its own counts
              scene("B3_lt", 1, 2, 3, 2, False)]     # a count wrong, disagrees
    r = an.count_report(scenes, "raw")
    assert r["self_consistency"]["all"]["pct"] == 50.0
    assert r["self_consistency"]["both_counts_right"] == {**r["self_consistency"]["both_counts_right"], "n": 2, "k": 1}
    assert r["self_consistency"]["some_count_wrong"]["pct"] == 50.0
    assert r["B2_both_counts_right_w_more"]["pct"] == 50.0 and r["count_accuracy"]["B1_gt"]["c1"]["pct"] == 0.0


# ------------------------------------------------------------------ calibration
def _logps(rows, margin_of, blank=0.0):
    out = {}
    for r in rows:
        if r["kind"].startswith("count"):
            out[r["qid"]] = {str(d): (0.0 if str(d) == r["answer"] else -5.0) for d in range(9)}
        else:
            m = margin_of(r)
            out[r["qid"]] = {"yes": m, "no": 0.0}
            out[an.blank_key(r["question"])] = {"yes": blank, "no": 0.0}
    return out


def test_calibration_recovers_a_shifted_cut_off_and_tie_breaks(built):
    rows = built["dev"][1]
    cal = an.fit_calibration(rows, {"m": _logps(rows, lambda r: 3.0 + (1.0 if r["answer"] == "yes" else -1.0))}, CFG)["m"]["w_more"]
    assert cal["balanced_accuracy"] == 1.0 and cal["lambda"] == 0.0 and cal["tau"] == 2.0        # smallest lambda, then smallest |tau|
    assert cal["dev_margin_range"] == [2.0, 4.0] and not cal["tau_near_grid_edge"]
    assert cal["n_grid_taus_at_best"] == 40 and len(cal["curve"]) > 30
    edge = an.fit_calibration(rows, {"m": _logps(rows, lambda r: 14.8 + (0.1 if r["answer"] == "yes" else 0.0))}, CFG)["m"]["w_more"]
    assert edge["tau_near_grid_edge"]


def test_calibration_uses_the_blank_margin(built):
    rows = built["dev"][1]
    logps = _logps(rows, lambda r: 0)
    rng = random.Random(0)
    for r in rows:
        if not r["kind"].startswith("count"):
            b = rng.uniform(-4, 4)
            logps[an.blank_key(r["question"])] = {"yes": b, "no": 0.0}
    for r in rows:
        if not r["kind"].startswith("count"):
            logps[r["qid"]] = {"yes": logps[an.blank_key(r["question"])]["yes"] + (0.3 if r["answer"] == "yes" else -0.3), "no": 0.0}
    cal = an.fit_calibration(rows, {"m": logps}, CFG)["m"]["w_more"]
    assert cal["lambda"] == 1.0 and cal["balanced_accuracy"] == 1.0


def test_calibration_cannot_see_test(built):
    rows = built["dev"][1] + built["test"][1][:7]
    with pytest.raises(ValueError, match="dev only"):
        an.fit_calibration(rows, {}, CFG)
    src = (ROOT / "colab" / "stage12a_frozen.py").read_text()
    body = src[src.index("def cmd_fit_calibration"):src.index("def cmd_analyse")]
    assert '"test"' not in body and "questions_test" not in body and "edits_test" not in body
    contents = JOB.dev_fingerprint_contents(CFG)
    assert set(contents["dev_files_sha256"]) == {"questions_dev", "scenes_dev"} and "active" not in contents["config"]
    assert JOB.dev_fingerprint_contents({**CFG, "active": True}) == contents


def test_scoring_test_needs_a_committed_unchanged_matching_calibration(tmp_path):
    git = lambda *a: subprocess.run(["git", "-c", "user.email=t@t", "-c", "user.name=t", *a], cwd=tmp_path, check=True, capture_output=True)
    git("init", "-q")
    path = tmp_path / "calibration.json"
    good = {"dev_fingerprint": "abc", "models": {m: {w: {"lambda": 0, "tau": 0} for w in WORDINGS} for m in JOB.MODELS}}
    check = lambda fp="abc": JOB.check_calibration(path, fp, root=tmp_path)
    with pytest.raises(SystemExit, match="does not exist"):
        check()
    path.write_text(json.dumps(good))
    with pytest.raises(SystemExit, match="not committed"):
        check()
    git("add", "calibration.json")
    git("commit", "-qm", "c")
    assert check() == good
    with pytest.raises(SystemExit, match="dev fingerprint"):
        check("other")
    path.write_text(json.dumps(good) + " ")
    with pytest.raises(SystemExit, match="differs from the committed"):
        check()


# ------------------------------------------------------------------ outcome table
def _values(**over):
    v = {"raw": {"B1_near": 70, "B2": 50, "B3": 90, "B4": 95, "B2_k1": 60, "B2_k3": 40},
         "cal": {"B1_near": 70, "B2": 68, "B3": 75, "B4": 95, "B2_k1": 70, "B2_k3": 60},
         "auc_tie": 75.0, "yesboth_B2": 10, "yesboth_B3": 5, "same_B2": 60, "same_B2_k1": 70, "same_B2_k3": 60, "same_ba": 90}
    for key, val in over.items():
        if key in ("raw", "cal"):
            v[key] = {**v[key], **val}
        else:
            v[key] = val
    return v


@pytest.mark.parametrize("code,values", [
    ("H0", _values(raw={"B2": 85, "B1_near": 90})),
    ("H1", _values(cal={"B2": 40, "B3": 30, "B4": 90})),
    ("H2", _values(cal={"B2": 40, "B3": 90}, yesboth_B2=40, yesboth_B3=5)),
    ("H2", _values(cal={"B2": 40, "B3": 90}, same_B2=85)),
    ("H3", _values(cal={"B2": 60, "B3": 70, "B2_k1": 85, "B2_k3": 30}, same_B2_k1=80, same_B2_k3=50)),
    ("H4", _values(raw={"B2": 50, "B1_near": 80}, cal={"B2": 75, "B1_near": 78}, auc_tie=93.0)),
    ("H5", _values()),
])
def test_outcome_table(code, values):
    assert an.outcome(values)[0] == code


def test_outcome_order_boundaries_and_counting_note():
    assert an.outcome(_values(raw={"B2": 80, "B1_near": 80}, cal={"B2": 40, "B3": 30}))[0] == "H0"           # checked first
    assert an.outcome(_values(cal={"B2": 40, "B3": 90, "B2_k1": 80, "B2_k3": 50}, same_B2=80))[1]
    assert an.outcome(_values(raw={"B2": 50, "B1_near": 80}, cal={"B2": 75, "B1_near": 74}, auc_tie=93.0))[0] == "H5"
    assert an.decision({"a": "H4", "b": "H4"}, {}).startswith("H4 on both")
    assert "12B runs" in an.decision({"a": "H0", "b": "H2"}, {})
    assert "not run" in an.decision({"a": "H0", "b": "H0"}, {"a": 90, "b": 81})
    assert "amendment" in an.decision({"a": "H0", "b": "H0"}, {"a": 90, "b": 80})
    assert "Not covered" in an.decision({"a": "H0", "b": "H4"}, {})


@pytest.mark.parametrize("ba,amended", [(50, "H5"), (69.99, "H5"), (70, "H2"), (90, "H2")])
def test_amendment_the_w_same_clause_of_h2_needs_70_balanced_accuracy(ba, amended):
    v = _values(cal={"B2": 40, "B3": 90}, same_B2=100, same_ba=ba)
    assert an.outcome(v)[0] == amended and an.outcome(v, same_ba_min=0)[0] == "H2"
    assert an.outcome({**v, "yesboth_B2": 40, "yesboth_B3": 5})[0] == "H2"          # the YesBoth clause does not depend on w_same


def test_amendment_h3_cannot_be_assigned_below_70():
    v = _values(cal={"B2": 60, "B3": 70, "B2_k1": 85, "B2_k3": 30}, same_B2_k1=80, same_B2_k3=50, same_ba=69)
    assert an.outcome(v)[0] == "H5" and an.outcome(v, same_ba_min=0)[0] == "H3" and an.outcome({**v, "same_ba": 70})[0] == "H3"


def test_an_always_yes_w_same_model_does_not_reach_h2_through_that_clause(built):
    rows, edits = built["test"][1], built["test"][2]
    # w_more: everything right except B2, always wrong; w_fewer: all "no", so YesBoth is 0; w_same: "yes" to everything
    margin = {"w_more": lambda r: 1.0 if (r["answer"] == "yes") != (r["case"] == "B2_eq") else -1.0, "w_fewer": lambda r: -1.0,
              "w_same": lambda r: 1.0}
    logps = _logps(rows, lambda r: margin.get(r["kind"], lambda r: 1.0 if r["answer"] == "yes" else -1.0)(r))
    for e in edits:
        for name in ("relevant", "irrelevant"):
            logps[e[name]["scene_id"]] = {"yes": 1.0 if e[name]["answer"] == "yes" else -1.0, "no": 0.0}
    cal = {w: {"lambda": 0.0, "tau": 0.0} for w in WORDINGS}
    rep = an.model_report(rows, logps, edits, cal, 20, 0)
    assert rep["outcome"]["inputs"]["same_B2"] == 100 and rep["same_balanced_accuracy"] == 50
    assert rep["outcome"]["code"] == "H5" and rep["outcome_original"]["code"] == "H2"
    md = an.summary_md({"models": {"m": rep}, "calibration": {"m": {w: {**c, "tau_near_grid_edge": False} for w, c in cal.items()}},
                        "cta": {}, "decision": "d", "decision_original": "o", "pass_rules": an.pass_rules({"m": rep})})
    assert "Outcome **H5**" in md and "amendment): H2." in md and "decides nothing): o" in md


# ------------------------------------------------------------------ attribution: models that fail in one place only
def _failing(built, fails):
    rows = base_rows(built["test"][1])
    scenes = [{**{k: r[k] for k in ("scene_id", "case", "sub", "c1", "c2", "n_objects", "flag_drop_color", "flag_drop_shape")},
               "w": {"w_more": {"truth": r["answer"] == "yes", "cal": (r["answer"] == "yes") != bool(fails(r))}}} for r in rows]
    return an.attribution(scenes, "cal")


def test_a_model_that_fails_only_on_b2_supports_only_the_tie_rule(built):
    got = _failing(built, lambda r: r["case"] == "B2_eq")
    assert {k: v["supported"] for k, v in got.items()} == {"ties_mean_yes": True, "more_or_equal": False, "existence": False,
                                                           "drop_color": False, "drop_shape": False}
    assert got["drop_color"]["n_strata"] == 0 and got["drop_color"]["skipped"]


def test_a_model_that_fails_only_on_flagged_drop_colour_scenes_supports_only_that_rule(built):
    got = _failing(built, lambda r: r["flag_drop_color"])
    assert {k: v["supported"] for k, v in got.items()} == {"ties_mean_yes": False, "more_or_equal": False, "existence": False,
                                                           "drop_color": True, "drop_shape": False}
    assert got["drop_color"]["or_mh"] == "inf"
    assert any(name.startswith("B1_gt") for name in got["drop_color"]["skipped"])


# ------------------------------------------------------------------ count_then_answer parsing
def test_parse_yes_no():
    assert an.parse_yes_no("There are no red squares. Answer: Yes.") == "yes"
    assert an.parse_yes_no("YES? no!") == "no"
    assert an.parse_yes_no("nothing, yesterday, none") is None
    assert an.parse_yes_no("yes", cut_off=True) is None
    assert an.parse_yes_no("") is None


def test_parse_count():
    assert an.parse_count("There are 3 red squares and 2 circles.", "red squares") == 3
    assert an.parse_count("There are 3 red squares and 2 circles.", "circles") == 2
    assert an.parse_count("There is one circle.", "circles") == 1
    assert an.parse_count("There are no red squares, so no.", "red squares") == 0
    assert an.parse_count("Red squares: 4\nCircles: 0", "circles") == 0
    assert an.parse_count("The number of circles is two", "circles") == 2
    assert an.parse_count("red squares: 4 circles: 0", "circles") == 0
    assert an.parse_count("I count red squares, 2 circles.", "red squares") is None
    assert an.parse_count("I cannot tell.", "circles") is None


def test_cta_prompt():
    row = {"params": {"color": "red", "shape_a": "square", "shape_b": "circle"}, "question": "Are there more red squares than circles?"}
    assert s12.cta_prompt(row)[0] == ("Are there more red squares than circles? Count the red squares, count the circles, "
                                      "then answer yes or no.")


# ------------------------------------------------------------------ count tokenisation and generation
def _tokenizer(model):
    hub = pytest.importorskip("huggingface_hub")
    tokenizers = pytest.importorskip("tokenizers")
    spec = CFG["models"][model]
    try:
        path = hub.hf_hub_download(spec["model_id"], "tokenizer.json", revision=spec["revision"], local_files_only=True)
    except Exception:          # noqa: BLE001 - tokenizer files are not committed; say so rather than pass silently
        pytest.skip(f"the pinned tokenizer of {spec['model_id']} is not in the local cache")
    tok = tokenizers.Tokenizer.from_file(path)
    return lambda s: tok.encode(s, add_special_tokens=False).ids, tok


@pytest.mark.parametrize("model", ["qwen", "smolvlm2"])
def test_bare_count_digits_are_single_tokens(model):
    encode, _ = _tokenizer(model)
    assert all(len(encode(str(d))) == 1 for d in range(9))
    for d in range(9):
        assert len(encode(f" {d}")) == 2          # a space, then the digit: neither model has a " 3" token


def test_smolvlm2_digit_follows_the_space_in_the_scoring_prompt():
    """The scoring prompt ends "Assistant: ", so the space is already written and each digit is the next single token."""
    encode, tok = _tokenizer("smolvlm2")
    prompt = "User:<image>How many circles are there? Answer with only a number.<end_of_utterance>\nAssistant:"
    spaced = encode(prompt + JOB.COUNT_PREFIX)
    assert tok.id_to_token(spaced[-1]) == "Ġ"
    for d in range(9):
        assert encode(f"{prompt} {d}") == spaced + encode(str(d))
    assert all(answer_table(encode, ["count_cs"])["count_cs"][str(d)] == encode(str(d)) for d in range(9))
    assert encode(" yes") != encode("yes") and len(encode(" yes")) == 1


def test_only_smolvlm2_count_items_get_the_space_and_test_also_scores_the_bare_digit():
    from siftvqa.models.smolvlm2 import SmolVLM2Adapter
    items = [{"key": k, "template": t, "question": "q", "path": "p", "truth": "1"} for k, t in
             (("a", "compare_cs"), ("c", "count_cs"), ("s", "count_s"), ("blank::q", "count_s"))]
    original = copy.deepcopy(items)
    dev, test = JOB.smolvlm_items(items, "dev"), JOB.smolvlm_items(items, "test")
    assert items == original                                             # Qwen scores these, untouched
    assert [i.get("answer_prefix") for i in dev] == [None, " ", " ", " "] and [i["key"] for i in dev] == ["a", "c", "s", "blank::q"]
    assert [(i["key"], i.get("answer_prefix")) for i in test[4:]] == [("bare::c", None), ("bare::s", None)]

    class Proc:
        def apply_chat_template(self, msgs, tokenize, add_generation_prompt):
            return "Assistant:"

    ad = SmolVLM2Adapter()
    ad.proc = Proc()
    assert [ad.item_prompt(i) for i in test] == ["Assistant:", "Assistant: ", "Assistant: ", "Assistant: ", "Assistant:", "Assistant:"]


def test_bare_digit_counts_are_reported_apart_and_decide_nothing(built):
    rows = built["test"][1]
    edits = built["test"][2]
    logps = _logps(rows, lambda r: 1.0 if r["answer"] == "yes" else -1.0)
    for e in edits:
        for name in ("relevant", "irrelevant"):
            logps[e[name]["scene_id"]] = {"yes": 1.0 if e[name]["answer"] == "yes" else -1.0, "no": 0.0}
    cal = {w: {"lambda": 0.0, "tau": 0.0} for w in WORDINGS}
    plain = an.model_report(rows, logps, edits, cal, 50, 0)
    wrong = {an.BARE + r["qid"]: {str(d): (0.0 if str(d) != r["answer"] and d == (0 if r["answer"] != "0" else 1) else -5.0) for d in range(9)}
             for r in rows if r["kind"].startswith("count")}
    both = an.model_report(rows, {**logps, **wrong}, edits, cal, 50, 0)
    assert "counts_bare_digit" not in plain and both["counts"] == plain["counts"] and both["outcome"] == plain["outcome"]
    assert both["counts"]["raw"]["count_accuracy"]["B2_eq"]["c1"]["pct"] == 100
    assert both["counts_bare_digit"]["raw"]["count_accuracy"]["B2_eq"]["c1"]["pct"] == 0
    md = an.summary_md({"models": {"m": both}, "calibration": {"m": {w: {**c, "tau_near_grid_edge": False} for w, c in cal.items()}},
                        "cta": {}, "decision": "d", "pass_rules": an.pass_rules({"m": both})})
    assert "after the space (decides)" in md and "bare digit (secondary)" in md


def test_qwen_counts_need_no_leading_space():
    """Qwen's prompt ends with a newline after 'assistant', so the answer starts directly with the digit."""
    hub = pytest.importorskip("huggingface_hub")
    spec = CFG["models"]["qwen"]
    try:
        path = hub.hf_hub_download(spec["model_id"], "chat_template.json", revision=spec["revision"], local_files_only=True)
    except Exception:          # noqa: BLE001
        pytest.skip("the pinned chat template is not in the local cache")
    assert json.loads(Path(path).read_text())["chat_template"].endswith("{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")


def test_smolvlm2_generate_is_greedy_and_preprocesses_like_choice_scoring():
    torch = pytest.importorskip("torch")
    from siftvqa.models.smolvlm2 import SmolVLM2Adapter
    calls = {"images": [], "texts": []}

    class Tok:
        eos_token_id, padding_side = 2, "right"

        def convert_tokens_to_ids(self, t):
            return 3

        def batch_decode(self, ids, skip_special_tokens):
            return ["yes" for _ in ids]

    class Proc:
        tokenizer = Tok()

        def apply_chat_template(self, msgs, tokenize, add_generation_prompt):
            return msgs[0]["content"][1]["text"]

        def __call__(self, text, images, return_tensors, padding):
            calls["texts"] += text
            return {"input_ids": torch.zeros((len(text), 4), dtype=torch.long)}

    class Model:
        device, generation_config = "cpu", None

        def eval(self):
            return self

        def generate(self, input_ids, **kw):
            calls["kw"] = kw
            return torch.tensor([[0, 0, 0, 0, 7, 3], [0, 0, 0, 0, 7, 7]])

    ad = SmolVLM2Adapter()
    ad.proc, ad.model = Proc(), Model()
    ad.load_image = lambda path: calls["images"].append(path) or path
    out = ad.generate([{"key": "a", "path": "p1", "prompt": "Q one"}, {"key": "b", "path": "p2", "prompt": "Q two"}], 96)
    assert calls["kw"]["do_sample"] is False and calls["kw"]["num_beams"] == 1 and calls["kw"]["max_new_tokens"] == 96
    assert calls["images"] == ["p1", "p2"] and calls["texts"] == ["Q one", "Q two"]          # no answer-format suffix
    assert ad.proc.tokenizer.padding_side == "left" and out == {"a": ("yes", False), "b": ("yes", True)}
    assert ad.chat_text("How many circles are there?", "count_s").endswith("Answer with only a number.")


def test_run_choice_keeps_counts_only_when_asked():
    src = (ROOT / "colab" / "stage4_feasibility.py").read_text()
    assert "keep_all=False" in src and 'keep_all or formats.answer_kind(c["template"]) == "yesno"' in src


# ------------------------------------------------------------------ the job, on the CPU, from a clean data directory
def _clean_copy(tmp_path):
    """The repository as Kaggle has it after `git checkout`: code, configs, committed manifests and reports, no data."""
    dst = tmp_path / "repo"
    for d in ("src", "scripts", "configs", "colab", "reports"):
        shutil.copytree(ROOT / d, dst / d, ignore=shutil.ignore_patterns("__pycache__", "*.egg-info"))
    shutil.copytree(ROOT / "data" / "manifests", dst / "data" / "manifests")
    shutil.copy(ROOT / "requirements-gpu.txt", dst / "requirements-gpu.txt")
    return dst


def _job(dst, *args):
    env = {**os.environ, "PYTHONPATH": str(dst / "src")}
    return subprocess.run([sys.executable, str(dst / "colab" / "stage12a_frozen.py"), *args], cwd=dst, env=env, capture_output=True, text=True)


@pytest.mark.slow
def test_prepare_and_dry_run_from_a_clean_data_directory(tmp_path):
    dst = _clean_copy(tmp_path)
    before = {p.name: p.read_bytes() for p in (dst / "data" / "manifests").glob("*.json")}
    out = str(dst / "out")
    tracked = dst / "reports" / "stage12a" / "calibration.json"
    committed = tracked.read_bytes() if tracked.exists() else None
    r = _job(dst, "prepare", "--out", out)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert "hash match with committed Stage 12A manifest: True" in r.stdout
    assert {p.name: p.read_bytes() for p in (dst / "data" / "manifests").glob("*.json")} == before

    config_path = dst / "configs" / "stage12a.yaml"
    text = config_path.read_text()
    config_path.write_text(text.replace("\nactive: true", "\nactive: false"))          # the copy only: an inactive config refuses a real run
    real = _job(dst, "run", "--split", "dev", "--out", out)
    assert real.returncode != 0 and "not active" in real.stdout + real.stderr
    config_path.write_text(text)
    early = _job(dst, "run", "--split", "test", "--dry-run", "--out", out)
    assert early.returncode != 0 and "does not exist" in early.stdout + early.stderr
    for args in (["run", "--split", "dev"], ["analyse", "--fit-calibration"], ["run", "--split", "test"], ["analyse"]):
        r = _job(dst, *args, "--dry-run", "--out", out)
        assert r.returncode == 0, str(args) + r.stdout[-2000:] + r.stderr[-2000:]
    a = json.loads((Path(out) / "analysis.json").read_text())
    for m in ("qwen", "smolvlm2"):
        assert a["models"][m]["outcome"]["code"] == "H0"           # the stand-in follows the truth
        assert a["models"][m]["edits"]["raw"]["joint"]["pct"] == 100 and a["models"][m]["counts"]["raw"]["self_consistency"]["all"]["pct"] == 100
        assert ("counts_bare_digit" in a["models"][m]) == (m == "smolvlm2")
        assert a["cta"][m]["n"] == 200 and a["cta"][m]["unparseable"] == 0
        assert a["cta"][m]["written_count_1_accuracy"]["pct"] == 100 and a["cta"][m]["written_count_2_accuracy"]["pct"] == 100
    assert (tracked.read_bytes() if tracked.exists() else None) == committed        # a dry run writes nothing tracked

    next((dst / "data" / "stage12a" / "images").glob("s12t*.png")).unlink()
    gone = _job(dst, "run", "--split", "test", "--dry-run", "--out", str(dst / "out2"))
    assert gone.returncode != 0


def test_item_counts(built):
    """The exact number of choice items per model and split."""
    for split, scenes, edits in (("dev", 300, 0), ("test", 500, 500)):
        rows = built[split][1]
        assert Counter(r["kind"] for r in rows) == {k: scenes for k in (*WORDINGS, "count_c1", "count_c2")}
        assert len(built[split][2]) == edits and len(rows) == 7 * scenes


def test_each_session_cell_is_pinned_to_one_full_commit():
    import re
    t = (ROOT / "kaggle" / "STAGE12A_CELL.md").read_text()
    assert len(set(re.findall(r"^C=([0-9a-f]{40})$", t, re.M))) == 2 and not re.findall(r"^C=<", t, re.M)
    assert t.count("git checkout -q -f $C") == 2 and "reset --hard" not in t and "NOT ACTIVE" not in t
    assert "run --split dev --out $O" in t and "run --split test --out $O" in t
