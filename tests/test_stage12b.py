"""Stage 12B: training-set compositions, pairs, flags, batch order, evaluation set, disjointness, analysis gate, job gates (no model, no GPU)."""
import copy
import importlib.util
import json
import re
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from siftvqa import stage12b as an
from siftvqa import stage12bdata as b12
from siftvqa import stage12data as s12
from siftvqa.config import load_config
from siftvqa.eval_shortcuts import load_eval_shortcuts
from siftvqa.leakage import scene_hash
from siftvqa.shortcuts import load_shortcuts

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config(ROOT / "configs" / "stage12b.yaml")
GCFG = load_config(ROOT / "configs" / "generator.yaml")
WHAT_IF = load_eval_shortcuts(ROOT / "configs" / "eval_shortcuts.yaml")
SHORTCUTS = load_shortcuts(ROOT / "configs" / "shortcuts.yaml")
MANIFEST = json.loads((ROOT / "data" / "manifests" / "stage12b_manifest.json").read_text())


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


JOB = _load("stage12b_pairs", "colab/stage12b_pairs.py")


@pytest.fixture(scope="module")
def pools():
    """{seed: (arms, scenes)} built as the builder builds them."""
    hashes = b12.Hashes(MANIFEST["redrawn_against_earlier"])
    return {s: b12.build_seed(s, CFG, GCFG, WHAT_IF, SHORTCUTS, hashes, lambda _m: None) for s in CFG["seeds"]}


def compare(rows):
    return [r for r in rows if r["template"] == "compare_cs"]


def case_sub(rows):
    return Counter((r["case"], r["sub"]) for r in compare(rows))


def test_every_arm_has_400_rows_200_compare_80_yes_120_no_and_the_shared_base(pools):
    for arms, _ in pools.values():
        assert set(arms) == set(b12.ARMS)
        shared = None
        for rows in arms.values():
            assert len(rows) == 400 and len(compare(rows)) == 200
            assert Counter(r["answer"] for r in compare(rows)) == {"yes": 80, "no": 120}
            base = [r["qid"] for r in rows if r["template"] != "compare_cs"]
            assert Counter((r["template"], r["answer"]) for r in rows if r["template"] == "exists_cs") == {("exists_cs", "yes"): 40,
                                                                                                         ("exists_cs", "no"): 40}
            assert Counter(r["template"] for r in rows if r["qid"] in set(base)) == {"count_cs": 80, "exists_cs": 80, "compare_shape": 40}
            shared = shared or base
            assert base == shared                       # same examples in the same order in every arm of a seed


def test_compositions(pools):
    for arms, _ in pools.values():
        sift = case_sub(arms["sift_pairs"])
        assert sift[("B1_gt", "near")] == 70 and sift[("B1_gt", "far")] == 10
        assert sum(sift[("B2_eq", f"k{k}")] for k in (1, 2, 3)) == 56
        assert (sift[("B3_lt", None)], sift[("B4_lt0", None)], sift[("B5_zero", None)]) == (36, 14, 14)
        assert case_sub(arms["group_balanced"]) == {("B1_gt", "near"): 40, ("B1_gt", "far"): 40, ("B2_eq", "k1"): 10, ("B2_eq", "k2"): 10,
                                                    ("B2_eq", "k3"): 10, ("B3_lt", None): 30, ("B4_lt0", None): 30, ("B5_zero", None): 30}


def test_training_holds_no_w_fewer_w_same_or_compare_cc(pools):
    for arms, _ in pools.values():
        for rows in arms.values():
            assert {r["template"] for r in rows} == {"compare_cs", "count_cs", "exists_cs", "compare_shape"}
            assert not any(re.search(r"fewer|same number", r["question"]) for r in rows)
            for r in compare(rows):
                assert re.fullmatch(r"Are there more \w+ (square|circle|triangle)s than (square|circle|triangle)s\?", r["question"])


def test_pairs_stay_in_one_batch_and_every_batch_is_one_kind_in_the_same_order(pools):
    for arms, _ in pools.values():
        kinds = {a: [{r["template"] == "compare_cs" for r in rows[i:i + 4]} for i in range(0, 400, 4)] for a, rows in arms.items()}
        assert all(len(k) == 1 for per in kinds.values() for k in per)
        assert len({json.dumps([sorted(k) for k in per]) for per in kinds.values()}) == 1
        rows = arms["sift_pairs"]
        for i in range(0, 400, 4):
            batch = compare(rows[i:i + 4])
            assert not batch or (batch[0]["pair"] == batch[1]["pair"] and batch[2]["pair"] == batch[3]["pair"])


def _one_edit_apart(a, b):
    """Scene b is a single-object edit of scene a: add, remove, recolour, reshape, move or resize of exactly one object."""
    key = lambda o: (o["color"], o["shape"], o["x"], o["y"], o["size"])
    x, y = Counter(map(key, a["objects"])), Counter(map(key, b["objects"]))
    gone, new = sum((x - y).values()), sum((y - x).values())
    return (gone, new) in ((1, 1), (1, 0), (0, 1))


def test_sift_pairs_are_single_edits_with_the_planned_cases(pools):
    for arms, scenes in pools.values():
        pairs = {}
        for r in compare(arms["sift_pairs"]):
            pairs.setdefault(r["pair"], []).append(r)
        assert len(pairs) == 100 and all(len(p) == 2 for p in pairs.values())
        rel, irr = Counter(), Counter()
        for a, b in pairs.values():
            assert _one_edit_apart(scenes[a["scene_id"]], scenes[b["scene_id"]]) and a["params"] == b["params"]
            if a["pair_kind"] == "relevant":
                near, no = sorted((a, b), key=lambda r: r["answer"], reverse=True)
                assert near["sub"] == "near" and near["answer"] == "yes" and no["answer"] == "no"
                rel[no["case"], no["sub"]] += 1
            else:
                assert (a["case"], a["sub"], a["answer"]) == (b["case"], b["sub"], b["answer"])
                irr[a["case"], a["sub"]] += 1
        assert rel == {("B2_eq", "k1"): 14, ("B2_eq", "k2"): 13, ("B2_eq", "k3"): 13, ("B3_lt", None): 20}
        assert sum(irr.values()) == 40 and irr[("B1_gt", "near")] == 5 and irr[("B1_gt", "far")] == 5 and irr[("B3_lt", None)] == 8


def test_matched_unpaired_matches_sift_slot_by_slot(pools):
    for arms, scenes in pools.values():
        a, b = compare(arms["sift_pairs"]), compare(arms["matched_unpaired"])
        same = ("case", "sub", "c1", "c2", "n_objects", "answer", "flag_drop_color", "flag_drop_shape")
        for x, y in zip(a, b):
            assert [x[k] for k in same] == [y[k] for k in same]
            roles = lambda r: b12.roles(scenes[r["scene_id"]], r["params"])
            assert roles(x) == roles(y)                  # includes the C-coloured S2 and (C, S3) counts
            assert x["scene_id"] != y["scene_id"]
        ids = [r["scene_id"] for r in b]
        assert not any(_one_edit_apart(scenes[p], scenes[q]) for i, p in enumerate(ids) for q in ids[i + 1:])


def test_flags_are_the_what_if_rules_and_the_exception_is_limited(pools):
    for arms, scenes in pools.values():
        exception = {"sift_pairs": 0, "matched_unpaired": 0}
        for arm, rows in arms.items():
            partner = {}
            if arm == "sift_pairs":
                for r in compare(rows):
                    partner.setdefault(r["pair"], []).append(r)
            for i, r in enumerate(compare(rows)):
                sc = scenes[r["scene_id"]]
                b12.assert_flags(r, sc, WHAT_IF)
                roles = b12.roles(sc, r["params"])
                if arm == "matched_random" or r["case"] == "B1_gt":
                    continue
                broken = ((roles["SH"] > 0 and not r["flag_drop_color"]) or (roles["C2"] + roles["C3"] > 0 and not r["flag_drop_shape"]))
                if not broken:
                    continue
                # only the drop_shape side of an unflagged B3 image may hold a distractor: exactly one C-coloured S2, no (C, S3)
                assert arm in exception and r["case"] == "B3_lt" and not r["flag_drop_shape"] and roles["C2"] == 1 and roles["C3"] == 0
                assert roles["SH"] == 0 or r["flag_drop_color"]
                if arm == "sift_pairs":
                    assert r["pair_kind"] == "relevant"
                exception[arm] += 1
        assert exception["sift_pairs"] == exception["matched_unpaired"] > 0


def test_exception_images_are_unflagged(pools):
    for arms, scenes in pools.values():
        hit = [r for r in compare(arms["sift_pairs"]) if r["case"] == "B3_lt" and r["roles"]["C2"] == 1 and r["roles"]["C3"] == 0
               and not r["flag_drop_shape"]]
        assert hit
        for r in hit:
            objs = scenes[r["scene_id"]]["objects"]
            p = r["params"]
            c1 = sum(o["color"] == p["color"] and o["shape"] == p["shape_a"] for o in objs)
            colour_only = sum(o["color"] == p["color"] for o in objs)          # drop_shape counts every object of the colour
            c2 = sum(o["shape"] == p["shape_b"] for o in objs)
            assert colour_only == c1 + 1 and not colour_only > c2 and r["answer"] == "no"


def test_scenes_are_distinct_across_seeds_and_arms(pools):
    hashes = [scene_hash(s) for _arms, scenes in pools.values() for s in scenes.values()]
    assert len(hashes) == len(set(hashes))


def test_compositions_in_the_manifest_match_the_build(pools):
    build = _load("build_stage12b", "scripts/build_stage12b.py")
    for seed, (arms, _) in pools.items():
        for arm, rows in arms.items():
            assert json.loads(json.dumps(build.composition(rows))) == MANIFEST["compositions"][str(seed)][arm]


def test_evaluation_composition():
    counts = MANIFEST["eval_counts"]
    cs = {k.split(":", 1)[1]: n for k, n in counts.items() if k.startswith("compare_cs")}
    assert cs == {"B1_gt:near": 60, "B1_gt:far": 30, "B2_eq:k1": 40, "B2_eq:k2": 40, "B2_eq:k3": 40, "B3_lt:None": 60, "B4_lt0:None": 60,
                  "B5_zero:None": 60}
    cc = {k.split(":", 1)[1]: n for k, n in counts.items() if k.startswith("compare_cc")}
    assert cc == {"B1_gt:near": 30, "B1_gt:far": 30, "B2_eq:k1": 20, "B2_eq:k2": 20, "B2_eq:k3": 20, "B3_lt:None": 60, "B4_lt0:None": 60,
                  "B5_zero:None": 60}
    assert MANIFEST["label_audit_mismatches"] == 0
    assert {"main", "test_ext", "stage12_dev", "stage12_test"} <= set(MANIFEST["earlier_scene_hashes_by_source"])


def test_no_12b_code_opens_a_stage12_test_file():
    for path in ("src/siftvqa/stage12bdata.py", "src/siftvqa/stage12b.py", "colab/stage12b_pairs.py"):
        text = (ROOT / path).read_text()
        assert "questions_test" not in text and "scenes_test" not in text and "edits_test" not in text and "cta_test" not in text
        assert not re.search(r"build_split\([\"']test", text), path
    # the builder re-derives the split in memory and keeps scene hashes only
    text = (ROOT / "scripts" / "build_stage12b.py").read_text()
    body = text[text.index("def stage12a_hashes"):text.index("def audit_examples")]
    assert "write_text" not in body and "open(" not in body and "hashes_of" in body


def test_train_shuffles_unless_a_fixed_order_is_asked():
    src = (ROOT / "src" / "siftvqa" / "models" / "smolvlm2.py").read_text()
    assert 'if not cfg.get("fixed_order"):' in src and "rng.shuffle(order)" in src
    assert "fixed_order" not in (ROOT / "colab" / "stage9s_smolvlm.py").read_text()


def test_config_is_active_for_smolvlm2_only():
    assert CFG["active"] is True and "SmolVLM2" in CFG["model"]["model_id"] and CFG["seeds"] == [101, 102, 103] and CFG["model"]["revision"].startswith("be92141c")


def test_cell_is_pinned_to_one_full_commit():
    t = (ROOT / "kaggle" / "STAGE12B_CELL.md").read_text()
    assert len(re.findall(r"^C=[0-9a-f]{40}$", t, re.M)) == 1 and not re.findall(r"^C=<", t, re.M)
    assert "NOT ACTIVE" not in t and "git checkout -q -f $C" in t
    assert "--resume-from /kaggle/input" in t and "Save & Run All" in t and "RUN INCOMPLETE" in t


# ------------------------------------------------------------------ gate
BASE = {"joint": 50.0, "bm_raw": 60.0, "bm_cal": 65.0, "auc_tie": 80.0, "cc_joint": 40.0, "fewer_b1": 80.0, "fewer_b3": 80.0, "retention": 90.0}


def _values(**arms):
    return {a: [{**BASE, **arms.get(a, {})} for _ in range(3)] for a in b12.ARMS}


WIN = {"joint": 56.0, "bm_raw": 66.0, "bm_cal": 75.0}


def test_gate_all_hold_and_each_condition_alone():
    got = an.gate(_values(sift_pairs=WIN))
    assert all(got["conditions"].values()) and got["outcomes"] == ["all four conditions hold: Stage 12C"]
    fail = lambda **kw: an.gate(_values(sift_pairs={**WIN, **kw}))["conditions"]
    assert not fail(joint=52.9)["1_pairing_helps"] and not fail(bm_raw=59.9)["1_pairing_helps"]
    assert not fail(bm_cal=69.9)["2_more_than_a_cut_off_shift"] and fail(bm_cal=65.0, auc_tie=83.0)["2_more_than_a_cut_off_shift"]
    assert not fail(cc_joint=37.9)["3_transfer_holds"] and not fail(fewer_b3=76.9)["3_transfer_holds"]
    assert not fail(retention=88.4)["4_retention"]


def test_gate_condition_one_needs_both_comparators_and_every_seed():
    v = _values(sift_pairs=WIN, matched_unpaired={"joint": 54.0})
    assert not an.gate(v)["conditions"]["1_pairing_helps"]
    v = _values(sift_pairs=WIN)
    for i, j in enumerate((49.0, 60.0, 62.0)):           # mean above, one seed not higher
        v["sift_pairs"][i]["joint"] = j
    assert not an.gate(v)["conditions"]["1_pairing_helps"]


def test_listed_outcomes():
    mix = an.gate(_values(sift_pairs={"joint": 52.0, "bm_cal": 75.0}, matched_unpaired={"joint": 51.0, "bm_cal": 74.0}))["outcomes"]
    assert any("mix of cases matters" in o for o in mix)
    cover = an.gate(_values(sift_pairs={"joint": 51.0, "bm_cal": 68.0}, group_balanced={"joint": 50.0, "bm_cal": 68.0}))["outcomes"]
    assert any("coverage of the cases matters" in o for o in cover)
    a = an.gate(_values(sift_pairs={"bm_raw": 66.0, "joint": 40.0}, matched_random={"bm_raw": 50.0, "bm_cal": 68.0}))["outcomes"]
    assert any("sub-case A (sift_pairs)" in o for o in a)
    b = an.gate(_values(sift_pairs={"joint": 40.0}))["outcomes"]
    assert any("sub-case B" in o for o in b)
    none = an.gate(_values(sift_pairs={"joint": 30.0, "bm_cal": 55.0}))
    assert none["outcomes"] == [an.INCONCLUSIVE]


def test_case_joint_is_the_average_of_the_cases_not_of_the_scenes():
    outcomes = [{"case": c, "joint": int(c == "B2_eq")} for c in s12.CASES for _ in range(120 if c == "B2_eq" else 60)]
    assert an.case_joint(outcomes)["case_average"] == 20


# ------------------------------------------------------------------ job
def _clean_copy(tmp_path):
    dst = tmp_path / "repo"
    skip = shutil.ignore_patterns(".git", ".venv", "runs", "__pycache__", "data")
    shutil.copytree(ROOT, dst, ignore=skip)
    shutil.copytree(ROOT / "data" / "manifests", dst / "data" / "manifests")
    return dst


def _job(dst, *args):
    return subprocess.run([sys.executable, "colab/stage12b_pairs.py", *args], cwd=dst, capture_output=True, text=True,
                          env={"PATH": "/usr/bin:/bin", "PYTHONPATH": str(dst / "src")})


@pytest.mark.slow
def test_prepare_and_dry_run_from_a_clean_data_directory(tmp_path):
    dst = _clean_copy(tmp_path)
    out = str(dst / "out")
    r = _job(dst, "prepare")
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert "hash match with committed Stage 12B manifest: True" in r.stdout and "stage12_test was not built" in r.stdout
    assert not list(dst.glob("data/**/*test*.jsonl")), "a test file was written"
    config_path = dst / "configs" / "stage12b.yaml"                      # an inactive config still refuses a real run
    text = config_path.read_text()
    config_path.write_text(text.replace("active: true", "active: false"))
    real = _job(dst, "run", "--out", out)
    assert real.returncode != 0 and "not active" in real.stdout + real.stderr
    config_path.write_text(text)
    for args in (["run", "--dry-run"], ["analyse", "--dry-run"]):
        r = _job(dst, *args, "--out", out)
        assert r.returncode == 0, str(args) + r.stdout[-3000:] + r.stderr[-3000:]
    a = json.loads((Path(out) / "analysis.json").read_text())
    assert a["frozen"]["joint"] == 100 and a["frozen"]["retention"] == 100 and a["frozen"]["cc_joint"] == 100
    assert a["gate"]["outcomes"] == [an.INCONCLUSIVE] or a["gate"]["outcomes"]          # identical stand-in arms: no win
    assert not a["gate"]["conditions"]["1_pairing_helps"]
    assert len(list(Path(out).glob("scores_*.json"))) == 13
    assert an.RETENTION_NOTE in (Path(out) / "summary.md").read_text()
    again = _job(dst, "run", "--dry-run", "--out", str(dst / "out2"), "--resume-from", out)
    assert again.returncode == 0, again.stdout[-3000:] + again.stderr[-3000:]
    assert again.stdout.count("reused from an earlier session") == 13 and again.stdout.count("skip (complete)") == 13


def _earlier(folder, name="frozen", **change):
    rec = {"fingerprint": "fp", "commit": "c1", "complete": True, "logps": {"a": 0, "b": 0}, **change}
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"scores_{name}.json").write_text(json.dumps(rec))


def _reuse(source, out):
    out.mkdir(exist_ok=True)
    JOB.reuse(source, out, ["frozen", "sift_pairs_seed101"], "fp", {"a", "b"}, "c1")


def test_finished_runs_of_an_earlier_session_are_reused(tmp_path):
    _earlier(tmp_path / "input" / "notebook" / "stage12b_results")
    _reuse(tmp_path / "input", tmp_path / "out")
    assert [p.name for p in (tmp_path / "out").iterdir()] == ["scores_frozen.json"]
    _reuse(tmp_path / "nothing_attached", tmp_path / "empty")
    assert not list((tmp_path / "empty").iterdir())


@pytest.mark.parametrize("change, message", [({"fingerprint": "other"}, "different data or configuration"), ({"commit": "c2"}, "scored at commit"),
                                             ({"complete": False}, "not a complete run"), ({"logps": {"a": 0}}, "not a complete run")])
def test_a_run_from_another_job_stops_the_reuse(tmp_path, change, message):
    _earlier(tmp_path / "input", **change)
    with pytest.raises(SystemExit, match=message):
        _reuse(tmp_path / "input", tmp_path / "out")
    assert not list((tmp_path / "out").iterdir())


def test_two_different_copies_stop_the_reuse(tmp_path):
    _earlier(tmp_path / "input" / "one")
    _earlier(tmp_path / "input" / "two", extra=1)
    with pytest.raises(SystemExit, match="different copies"):
        _reuse(tmp_path / "input", tmp_path / "out")
