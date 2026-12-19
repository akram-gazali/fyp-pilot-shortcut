"""Stage 11a (dev, headroom pilot for compositional splits): LeftOf node, new templates, pair filter, tie guard, byte-for-byte checks of the old generator,
split definitions, balanced selections, evaluation items, scoring, Go rule, config / protocol / job wiring, clean-data-directory prepare. CPU only."""
import hashlib
import importlib.util
import json
import os
import random
import subprocess
import sys

import pytest

from siftvqa import compsplit as cs
from siftvqa import dsl
from siftvqa.audit import audit_scene, objects_from_pixels
from siftvqa.compstudy import analyse_headroom, qualifies, summary_md
from siftvqa.config import ROOT, load_config
from siftvqa.executor import answer_to_str, execute
from siftvqa.scene import render, sample_scene
from siftvqa.seeding import make_rng
from siftvqa.templates import (DEV_CANDIDATE_CR, DEV_HELD_OUT, DEV_HELD_OUT_6C, TEMPLATES, TIE_PX, build_program, question_text, sample_params,
                               tie_ambiguous)

CFG = load_config(ROOT / "configs" / "stage11a.yaml")
GCFG = load_config(ROOT / "configs" / "generator.yaml")
OLD_DIGEST = "da39ec9e54a919600b997616a107585fafbc38a6a192a96927aa353190899a76"      # measured on the code BEFORE Stage 11a (git HEAD 2b189e4)


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _scene(i):
    return sample_scene(GCFG, make_rng("t11a", i), f"x{i}")


# ---------------------------------------------------------------- the old generator is byte for byte unchanged
def test_old_templates_scenes_programs_and_audit_are_unchanged():
    h, bad = hashlib.sha256(), 0
    for i in range(150):
        sc = sample_scene(GCFG, make_rng("digest", i), f"x{i}")
        img = render(sc)
        h.update(img.tobytes())
        qs = []
        for t in [*TEMPLATES, DEV_HELD_OUT, DEV_HELD_OUT_6C, DEV_CANDIDATE_CR]:
            params = sample_params(t, sc, GCFG, make_rng("digest", i, t))
            p = build_program(t, params)
            q = {"qid": f"{i}{t}", "template": t, "params": params, "question": question_text(p), "answer": answer_to_str(execute(p, sc)), "program": dsl.to_dict(p)}
            h.update(json.dumps(q, sort_keys=True).encode())
            qs.append(q)
        bad += len(audit_scene(img, sc, qs))
    assert h.hexdigest() == OLD_DIGEST and bad == 0


def test_the_pair_filter_is_off_by_default_and_a_full_filter_changes_nothing():
    full = {(c, s) for c in GCFG["colors"] for s in GCFG["shapes"]}
    for i in range(40):
        sc = _scene(i)
        assert sample_params("count_cs", sc, GCFG, make_rng("f", i)) == sample_params("count_cs", sc, GCFG, make_rng("f", i), full)


# ---------------------------------------------------------------- LeftOf and the new templates
def _tiny(objs):
    return {"scene_id": "s", "image_size": 224, "objects": [{"id": i, "shape": "square", "color": c, "x": x, "y": 50, "size": 10} for i, (c, x) in enumerate(objs)]}


def test_leftof_executes_serializes_and_reads_as_english():
    p = build_program("left_cc", {"color_a": "red", "color_b": "blue"})
    assert isinstance(p, dsl.LeftOf) and p.out_type() == dsl.BOOL and dsl.from_dict(dsl.to_dict(p)) == p
    assert dsl.to_str(p) == "left_of(filter_color[red](scene), filter_color[blue](scene))" and dsl.length(p) == 5
    assert question_text(p) == "Is there a red object to the left of a blue object?"
    assert execute(p, _tiny([("red", 30), ("blue", 100)])) is True
    assert execute(p, _tiny([("red", 100), ("blue", 30)])) is False
    assert execute(p, _tiny([("red", 30), ("red", 150), ("blue", 100)])) is True        # SOME red object is left of SOME blue one
    assert execute(p, _tiny([("red", 30)])) is False and execute(p, _tiny([("blue", 30)])) is False
    with pytest.raises(dsl.ProgramTypeError):
        dsl.LeftOf(dsl.Count(dsl.Scene()), dsl.Scene()).out_type()


def test_new_templates_read_as_english_and_agree_with_the_pixel_audit():
    texts = {"count_c": "How many red objects are there?", "count_s": "How many squares are there?", "exists_c": "Is there a red object?",
             "exists_s": "Is there a square?"}
    ps = {"count_c": {"color": "red"}, "count_s": {"shape": "square"}, "exists_c": {"color": "red"}, "exists_s": {"shape": "square"}}
    for t, txt in texts.items():
        assert question_text(build_program(t, ps[t])) == txt
    n = {t: 0 for t in (*texts, "left_cc")}
    for i in range(120):
        sc = _scene(i)
        img = render(sc)
        qs = []
        for t in n:
            params = sample_params(t, sc, GCFG, make_rng("a", i, t))
            p = build_program(t, params)
            qs.append({"qid": f"{i}{t}", "template": t, "params": params, "answer": answer_to_str(execute(p, sc))})
            n[t] += 1
        assert audit_scene(img, sc, qs) == [], i


def test_tie_guard_never_samples_a_close_call_and_the_audit_flags_one():
    for i in range(300):
        sc = _scene(i)
        params = sample_params("left_cc", sc, GCFG, make_rng("tie", i))
        assert not tie_ambiguous("left_cc", params, sc)
    sc = _tiny([("red", 100), ("blue", 100 + TIE_PX - 3)])
    assert tie_ambiguous("left_cc", {"color_a": "red", "color_b": "blue"}, sc)
    assert not tie_ambiguous("left_cc", {"color_a": "red", "color_b": "green"}, sc) and not tie_ambiguous("count_cs", {}, sc)
    far = _tiny([("red", 100), ("blue", 100 + TIE_PX)])
    assert not tie_ambiguous("left_cc", {"color_a": "red", "color_b": "blue"}, far)
    objs, _ = objects_from_pixels(render(sc | {"image_size": 224}))
    assert sorted(o["cx"] for o in objs) == [100, 100 + TIE_PX - 3] or len(objs) == 2


# ---------------------------------------------------------------- split definitions
def test_split_definitions_hold_out_only_combinations_whose_parts_are_all_seen():
    held_c, g = cs.held_cs_pairs(CFG), cs.groups(CFG)
    assert len(held_c) == 6 and len({c for c, _ in held_c}) == 6 and sorted(s for _, s in held_c) == ["circle", "circle", "square", "square", "triangle", "triangle"]
    seen_c = g["C_seen"][1]
    assert len(seen_c) == 12 and not seen_c & held_c and {c for c, _ in seen_c} == set(CFG["colors"]) and {s for _, s in seen_c} == set(CFG["shapes"])
    held_r, seen_r = g["R_held"][1], g["R_seen"][1]
    assert len(held_r) == 12 and len(seen_r) == 18 and not held_r & seen_r and len(held_r | seen_r) == 30
    assert {a for a, _ in seen_r} == set(CFG["colors"]) == {b for _, b in seen_r}
    assert ("red", "green") in held_r and ("red", "yellow") in held_r and ("red", "blue") in seen_r        # offsets 2 and 3 from red
    assert all(cs.r_pair_is_held(CFG, a, b) == ((CFG["colors"].index(b) - CFG["colors"].index(a)) % 6 in (2, 3)) for a, b in seen_r | held_r)


# ---------------------------------------------------------------- quotas and selections (small synthetic pool, then the real one)
def test_even_quotas_and_draw_are_exact_and_refuse_thin_classes():
    assert cs.even_quotas(400, cs.COUNT_CLASSES) == {"0": 67, "1": 67, "2": 67, "3": 67, "4": 66, "5": 66}
    assert cs.even_quotas(500, cs.COUNT_CLASSES)["0"] == 84 and sum(cs.even_quotas(500, cs.COUNT_CLASSES).values()) == 500
    assert cs.even_quotas(400, cs.YESNO) == {"yes": 200, "no": 200}
    rows = [{"qid": f"q{i}", "template": "exists_s", "answer": "yes" if i % 2 else "no"} for i in range(1000)]
    got = cs.draw(rows, 100, random.Random(0), "t")
    assert len(got) == 100 and sum(r["answer"] == "yes" for r in got) == 50
    with pytest.raises(ValueError, match="raise the scene count"):
        cs.draw(rows, 100, random.Random(0), "t", min_multiple=11)


@pytest.fixture(scope="module")
def small_pool():
    forbid = set()
    cfg = {**CFG, "n_pool_scenes": 2500}
    sc = cs.cov_scenes(GCFG, CFG["seed_namespace"], "pool", cfg["n_pool_scenes"], forbid)
    return cfg, cs.question_rows(sc, "pool", cfg, GCFG)


def test_training_selections_have_the_protocol_composition(small_pool):
    cfg, pool = small_pool
    by, g = {r["qid"]: r for r in pool}, cs.groups(CFG)
    held_c, held_r = g["C_held"][1], g["R_held"][1]
    for seed in (0, 1):
        c_r = [by[q] for q in cs.select_training(pool, "C", "random", seed, cfg)]
        assert len(c_r) == 400 == len({r["qid"] for r in c_r}) and all((r["params"]["color"], r["params"]["shape"]) not in held_c for r in c_r)
        assert [sum(r["answer"] == str(k) for r in c_r) for k in range(6)] == [67, 67, 67, 67, 66, 66]
        c_o = [by[q] for q in cs.select_training(pool, "C", "oracle", seed, cfg)]
        assert sum((r["params"]["color"], r["params"]["shape"]) in held_c for r in c_o) > 50          # the oracle pool includes the held-out pairs
        r_r = [by[q] for q in cs.select_training(pool, "R", "random", seed, cfg)]
        assert sum(r["answer"] == "yes" for r in r_r) == 200 and all((r["params"]["color_a"], r["params"]["color_b"]) not in held_r for r in r_r)
        r_o = [by[q] for q in cs.select_training(pool, "R", "oracle", seed, cfg)]
        assert sum((r["params"]["color_a"], r["params"]["color_b"]) in held_r for r in r_o) > 50 and sum(r["answer"] == "yes" for r in r_o) == 200
        q_r = [by[q] for q in cs.select_training(pool, "Q", "random", seed, cfg)]
        assert {t: sum(r["template"] == t for r in q_r) for t in ("count_c", "exists_s")} == {"count_c": 200, "exists_s": 200}
        assert sum(r["template"] == "exists_s" and r["answer"] == "yes" for r in q_r) == 100
        q_o = [by[q] for q in cs.select_training(pool, "Q", "oracle", seed, cfg)]
        assert {t: sum(r["template"] == t for r in q_o) for t in ("count_c", "count_s", "exists_c", "exists_s")} == {t: 100 for t in ("count_c", "count_s", "exists_c", "exists_s")}
        assert sum(r["template"] == "exists_c" and r["answer"] == "yes" for r in q_o) == 50
    assert cs.select_training(pool, "C", "random", 0, cfg) == cs.select_training(pool, "C", "random", 0, cfg) != cs.select_training(pool, "C", "random", 1, cfg)


def test_coverage_report_counts_seen_combinations(small_pool):
    cfg, pool = small_pool
    by = {r["qid"]: r for r in pool}
    for split, total in (("C", 12), ("R", 18), ("Q", 9)):
        rows = [by[q] for q in cs.select_training(pool, split, "random", 0, cfg)]
        c = cs.coverage(rows, split, cfg)
        assert c["seen_combinations"] == total and c["covered"] + c["none"] == total and c["min"] <= c["median"] <= c["max"]
    hand = [{"template": "count_cs", "params": {"color": "red", "shape": "circle"}}] * 3
    c = cs.coverage(hand, "C", cfg)
    assert c["covered"] == 1 and c["none"] == 11 and c["max"] == 3 and c["min"] == 0


@pytest.fixture(scope="module")
def eval_pool():
    forbid = set()
    cfg = {**CFG, "n_eval_scenes": 6000}
    sc = cs.cov_scenes(GCFG, CFG["seed_namespace"], "eval", cfg["n_eval_scenes"], forbid)
    return cs.question_rows(sc, "eval", cfg, GCFG)


def test_eval_items_are_balanced_disjoint_by_scene_and_held_out_only_on_the_held_side(eval_pool):
    g = cs.groups(CFG)
    for split in ("C", "R", "Q"):
        e = cs.select_eval(eval_pool, split, CFG)
        assert len(e["id"]) == len(e["held"]) == 500
        assert not {r["scene_id"] for r in e["id"]} & {r["scene_id"] for r in e["held"]}
        if split == "C":
            assert all((r["params"]["color"], r["params"]["shape"]) in g["C_seen"][1] for r in e["id"])
            assert all((r["params"]["color"], r["params"]["shape"]) in g["C_held"][1] for r in e["held"])
            assert [sum(r["answer"] == str(k) for r in e["held"]) for k in range(6)] == [84, 84, 83, 83, 83, 83]
        if split == "R":
            assert sum(r["answer"] == "yes" for r in e["held"]) == 250 and sum(r["answer"] == "yes" for r in e["id"]) == 250
            assert all((r["params"]["color_a"], r["params"]["color_b"]) in g["R_held"][1] for r in e["held"])
        if split == "Q":
            assert {r["template"] for r in e["id"]} == {"count_c", "exists_s"} and {r["template"] for r in e["held"]} == {"count_s", "exists_c"}
            assert sum(r["template"] == "exists_c" and r["answer"] == "yes" for r in e["held"]) == 125


# ---------------------------------------------------------------- scoring
def test_scores_use_balanced_accuracy_for_yes_no_plain_accuracy_for_counts_and_the_mean_of_types():
    items = [{"key": f"y{i}", "side": "held", "template": "exists_c", "truth": "yes"} for i in range(8)] + \
            [{"key": f"n{i}", "side": "held", "template": "exists_c", "truth": "no"} for i in range(2)] + \
            [{"key": f"c{i}", "side": "held", "template": "count_s", "truth": str(i % 2)} for i in range(4)]
    ans = {f"y{i}": "yes" for i in range(8)} | {"n0": "yes", "n1": "yes"} | {"c0": "0", "c1": "0", "c2": "0", "c3": "1"}
    s = cs.score_split(items, ans)
    assert s["per_type"]["held"] == {"exists_c": 50.0, "count_s": 75.0} and s["held"] == 62.5      # yes 100%, no 0% -> 50; counts 3 of 4
    assert s["chance_per_type"] == {"exists_c": 50.0, "count_s": 50.0} and s["chance"] == 50.0 and s["id"] is None and s["gap"] is None
    both = items + [{**i, "key": i["key"] + "b", "side": "id"} for i in items]
    s2 = cs.score_split(both, {**ans, **{k + "b": "no" for k in ans}})
    assert s2["id"] is not None and s2["gap"] == round(s2["id"] - s2["held"], 2)


# ---------------------------------------------------------------- Go rule and analysis
def _rec(split, arm, epochs, seed, id_, held, blind, chance=50.0, fp="f", dry=False):
    return {"split": split, "arm": arm, "epochs": epochs, "seed": seed, "fingerprint": fp, "dry_run": dry, "loss_last10": 0.01,
            "score": {"id": id_, "held": held, "blind": blind, "gap": round(id_ - held, 2), "chance": chance, "per_type": {"id": {}, "held": {}}}}


def _runs(per_split):
    """per_split: {split: (id, held_random, blind, held_oracle)} used for every seed, plus a 1-epoch random run."""
    runs, frozen = [], {}
    for sp in CFG["splits"]:
        i, h, b, o = per_split[sp]
        frozen[sp] = _rec(sp, "frozen", None, None, i - 5, h - 5, b)
        for s in CFG["seeds"]:
            runs += [_rec(sp, "random", 1, s, i, h + 3, b), _rec(sp, "random", 4, s, i, h, b), _rec(sp, "oracle", 4, s, i, o, b)]
    return runs, frozen


def test_go_rule_needs_all_four_conditions_and_is_checked_at_the_boundaries():
    ok = qualifies(CFG, [95, 95, 95], [85, 85, 85], [52, 52, 52], 50.0, [92, 92, 92])
    assert ok["qualifies"] and ok["gap_per_seed"] == [10.0] * 3 and ok["oracle_gain_per_seed"] == [7.0] * 3
    assert qualifies(CFG, [95, 95, 95], [85, 85, 85], [50] * 3, 50.0, [92] * 3)["conditions"]["1_gap_at_least"]
    assert not qualifies(CFG, [95, 95, 95], [85, 85, 85.5], [50] * 3, 50.0, [92] * 3)["conditions"]["1_gap_at_least"]            # one seed under 10
    assert not qualifies(CFG, [99, 99, 99], [90, 90, 90], [50] * 3, 50.0, [99] * 3)["conditions"]["2_heldout_below"]             # 90 is not below 90
    assert qualifies(CFG, [99] * 3, [89.9] * 3, [50] * 3, 50.0, [99] * 3)["conditions"]["2_heldout_below"]
    assert qualifies(CFG, [95] * 3, [80] * 3, [60, 60, 60], 50.0, [90] * 3)["conditions"]["3_blind_within_chance_margin"]       # chance + 10 is allowed
    assert not qualifies(CFG, [95] * 3, [80] * 3, [60, 60, 60.1], 50.0, [90] * 3)["conditions"]["3_blind_within_chance_margin"]
    assert qualifies(CFG, [95] * 3, [80] * 3, [50] * 3, 50.0, [90, 85.01, 84.99 + 0.02])["conditions"]["4_oracle_gain"] is True         # mean 5.0, all positive
    assert not qualifies(CFG, [95] * 3, [80] * 3, [50] * 3, 50.0, [95, 95, 79])["conditions"]["4_oracle_gain"]                    # one seed negative
    assert not qualifies(CFG, [95] * 3, [80] * 3, [50] * 3, 50.0, [84, 84, 84])["conditions"]["4_oracle_gain"]                    # mean 4
    assert not qualifies(CFG, [95] * 3, [80] * 3, [50] * 3, 50.0, [80, 99, 99])["qualifies"]                                      # a zero gain in one seed


def test_preference_is_the_largest_oracle_gain_then_the_largest_gap():
    runs, fz = _runs({"C": (95, 80, 50, 90), "R": (95, 78, 50, 92), "Q": (95, 82, 50, 87)})
    an = analyse_headroom(runs, fz, CFG)
    assert an["qualifying_splits"] == ["R", "C", "Q"] and an["preferred_split"] == "R"                    # gains 14, 10, 5
    tie = analyse_headroom(*_runs({"C": (95, 80, 50, 90), "R": (95, 85, 50, 95), "Q": (99, 99, 50, 99)}), CFG)
    assert tie["qualifying_splits"] == ["C", "R"] and tie["preferred_split"] == "C"                       # equal gain 10: the larger gap (15 vs 10) wins
    none = analyse_headroom(*_runs({sp: (95, 94, 50, 95) for sp in CFG["splits"]}), CFG)
    assert none["preferred_split"] is None and none["qualifying_splits"] == []
    md = summary_md(an)
    assert "DEV / PILOT ONLY - NOT RESULTS (Stage 11a" in md and "Qualifying splits" in md


def test_analysis_refuses_missing_duplicate_mixed_or_frozen_less_runs():
    runs, fz = _runs({sp: (95, 80, 50, 90) for sp in CFG["splits"]})
    with pytest.raises(ValueError, match="missing"):
        analyse_headroom(runs[:-1], fz, CFG)
    with pytest.raises(ValueError, match="duplicated"):
        analyse_headroom(runs + [runs[0]], fz, CFG)
    with pytest.raises(ValueError, match="frozen"):
        analyse_headroom(runs, {k: v for k, v in fz.items() if k != "Q"}, CFG)
    with pytest.raises(ValueError, match="fingerprints"):
        analyse_headroom([dict(runs[0], fingerprint="x")] + runs[1:], fz, CFG)
    with pytest.raises(ValueError, match="mix dry"):
        analyse_headroom([dict(r, dry_run=True) for r in runs[:5]] + runs[5:], fz, CFG)


# ---------------------------------------------------------------- config, protocol, manifest, job wiring
def test_config_matches_the_protocol_and_stage10a_settings():
    a = load_config(ROOT / "configs" / "stage10a.yaml")
    for k in ("batch_size", "lr", "lora_r", "eval_batch_size", "resolution", "dtype", "seeds", "epochs_list"):
        assert CFG[k] == a[k], k
    assert CFG["n_train"] == 400 and CFG["n_eval_per_side"] == 500 and CFG["oracle_epochs"] == 4 and CFG["splits"] == ["C", "R", "Q"]
    assert (CFG["rule_min_gap"], CFG["rule_max_heldout"], CFG["rule_blind_margin"], CFG["rule_min_oracle_gain"]) == (10.0, 90.0, 10.0, 5.0)
    t = (ROOT / "PROTOCOL.md").read_text()
    sec = t[t.index("# Stage 11a (dev)"):]
    for needle in ("(red, square), (blue, circle), (green, triangle), (yellow, square), (purple, circle), (orange, triangle)", "offset (index of B minus index of A, modulo 6) is 2 or 3",
                   "at most chance + 10", "at least 5 points on the mean over seeds", "largest mean (oracle held-out score minus random-arm held-out score)",
                   "8 px", "clean-data-directory test"):
        assert needle in sec, needle


def test_committed_manifest_records_pool_eval_and_supply():
    m = json.loads((ROOT / "data" / "manifests" / "stage11a_manifest.json").read_text())
    assert m["counts"]["pool_scenes"] == 8000 and m["counts"]["eval_scenes"] == 6000 and m["counts"]["label_audit_mismatches"] == 0
    assert all(v >= CFG["min_supply_multiple"] for v in m["counts"]["supply_min_multiple"].values())
    assert {"pool", "eval_pool", "eval_items", "selection_C_seed0", "selection_R_seed1", "selection_Q_seed2"} <= set(m["files_sha256"])


def test_job_gates_before_the_gpu_checks_images_first_and_seeds_before_lora():
    m = _load("stage11a", "colab/stage11a_headroom.py")
    assert m.run_name("Q", "oracle", 4, 2) == "run_Q_oracle_ep4_seed2"
    src = (ROOT / "colab" / "stage11a_headroom.py").read_text()
    assert src.index('if not cfg["active"]') < src.index("s4.require_gpu(args)")
    assert src.index("s4.seed_all(seed)") < src.index("ad.load(trainable")
    assert src.index("check_images(cfg)\n        fp =") < src.index("one_run(args, cfg, out, f\"frozen_{split}\"")
    assert "cmd_prepare" in src and src.count("check_images(") >= 4
    args = type("A", (), {"dry_run": True})()
    assert m.fingerprint(CFG, args) == m.fingerprint({**CFG, "active": False}, args) != m.fingerprint({**CFG, "epochs_list": [1, 3]}, args)


# ---------------------------------------------------------------- the Kaggle condition: a clean data directory
def _clean_copy(tmp_path):
    import shutil
    dst = tmp_path / "repo"
    for d in ("src", "scripts", "configs", "colab"):
        shutil.copytree(ROOT / d, dst / d, ignore=shutil.ignore_patterns("__pycache__", "*.egg-info"))
    shutil.copytree(ROOT / "data" / "manifests", dst / "data" / "manifests")
    return dst


def _job(dst, *args):
    env = {**os.environ, "PYTHONPATH": str(dst / "src")}
    return subprocess.run([sys.executable, str(dst / "colab" / "stage11a_headroom.py"), *args, "--dry-run", "--out", str(dst / "out")],
                          cwd=dst, env=env, capture_output=True, text=True)


@pytest.mark.slow
def test_prepare_from_a_clean_data_directory_renders_every_image_and_changes_no_manifest(tmp_path):
    dst = _clean_copy(tmp_path)
    before = {p.name: p.read_bytes() for p in (dst / "data" / "manifests").glob("*.json")}
    r = _job(dst, "prepare")
    assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-1500:]
    assert "hash match with committed Stage 11a manifest: True" in r.stdout and "all present" in r.stdout
    assert {p.name: p.read_bytes() for p in (dst / "data" / "manifests").glob("*.json")} == before
    victim = next((dst / "data" / "dev" / "stage11a" / "images").glob("c*.png"))
    victim.unlink()
    r2 = _job(dst, "check")
    assert r2.returncode != 0 and "missing" in (r2.stdout + r2.stderr)


def test_stage11a_is_activated_in_protocol_and_config():
    t = (ROOT / "PROTOCOL.md").read_text()
    assert "(ACTIVE from 2026-12-18, approved by the owner)" in t.split("# Stage 11a (dev)")[1].splitlines()[0]
    assert CFG["active"] is True


def test_cell_is_pinned_to_one_full_commit():
    import re
    t = (ROOT / "kaggle" / "STAGE11A_CELL.md").read_text()
    c = re.findall(r"^C=([0-9a-f]{40})$", t, re.M)
    assert len(c) == 1 and "git checkout -q -f $C" in t and "reset --hard" not in t and "DO NOT RUN" not in t
    assert "python colab/stage11a_headroom.py all --out $O" in t and "python -m zipfile -c stage11a_results.zip" in t and "rm -rf $O" in t
