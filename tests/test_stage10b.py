"""Stage 10b (dev, planted tint shortcut): render option, template rule, tinted pool and selection, paired eval items, cue metrics, analysis and rule,
config / protocol / job wiring, cell. CPU only, no model."""
import importlib.util
import json
import random
import re

import numpy as np
import pytest

from siftvqa.audit import audit_scene
from siftvqa.config import ROOT, load_config
from siftvqa.planted import (NoTemplate, assign_tints, bucket, choose_template, d1_supply, score_planted, select_shared, select_tinted,
                             tinted_eval_rows)
from siftvqa.plantedstudy import analyse_planted, next_step_rule, summary_md
from siftvqa.scene import BACKGROUND, TINT_BY_ANSWER, render, sample_scene
from siftvqa.seeding import make_rng

CFG = load_config(ROOT / "configs" / "stage10b.yaml")
BUCKETS = load_config(ROOT / "configs" / "selection.yaml")["n_objects_buckets"]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- the tint is an option that is OFF by default
def test_default_render_is_unchanged_and_the_tint_only_replaces_the_background():
    g = load_config(ROOT / "configs" / "generator.yaml")
    for i in range(5):
        sc = sample_scene(g, make_rng("t", i), f"x{i}")
        plain = render(sc)
        assert plain.tobytes() == render(sc, background=BACKGROUND).tobytes() and plain.getpixel((0, 0)) == BACKGROUND
        a = np.asarray(plain)
        for rgb in TINT_BY_ANSWER.values():
            t = np.asarray(render(sc, background=rgb))
            bg = np.all(a == np.array(BACKGROUND), axis=2)
            assert (t[bg] == np.array(rgb)).all() and (t[~bg] == a[~bg]).all()          # objects identical, only the background differs
    assert TINT_BY_ANSWER["yes"] != TINT_BY_ANSWER["no"] and CFG["tint_by_answer"] == {k: list(v) for k, v in TINT_BY_ANSWER.items()}


def test_audit_accepts_the_tinted_background_only_when_told_and_default_is_unchanged():
    g = load_config(ROOT / "configs" / "generator.yaml")
    sc = sample_scene(g, make_rng("t", 99), "x")
    q = {"qid": "q", "template": "count_cs", "params": {"color": sc["objects"][0]["color"], "shape": sc["objects"][0]["shape"]}}
    q["answer"] = str(sum(o["color"] == q["params"]["color"] and o["shape"] == q["params"]["shape"] for o in sc["objects"]))
    assert audit_scene(render(sc), sc, [q]) == []
    tint = TINT_BY_ANSWER["yes"]
    assert audit_scene(render(sc, background=tint), sc, [q], background=tint) == []
    assert any("stray" in p for p in audit_scene(render(sc, background=tint), sc, [q]))


# ---------------------------------------------------------------- the template-choice rule
def test_template_rule_picks_the_closest_to_75_inside_60_90_or_stops():
    lo, hi, tgt = CFG["template_range"][0], CFG["template_range"][1], CFG["template_target"]
    assert choose_template(CFG["frozen_plain_by_template"], CFG["candidates"], lo, hi, tgt) == CFG["template"] == "compare_shape"
    assert choose_template({"a": 80.0, "b": 71.0, "c": 95.0}, ["a", "b", "c"], lo, hi, tgt) == "b"          # |71-75| < |80-75|, c is out of range
    assert choose_template({"a": 70.0, "b": 80.0}, ["a", "b"], lo, hi, tgt) == "a"                           # tie: the first listed
    with pytest.raises(NoTemplate):
        choose_template({"a": 99.4, "b": 59.9}, ["a", "b"], lo, hi, tgt)


# ---------------------------------------------------------------- tinted pool and the arms' tinted examples
def _pool(n=2000, seed=0):
    rng = random.Random(seed)
    rows = [{"qid": f"t{i:05d}_compare_shape", "scene_id": f"t{i:05d}", "template": "compare_shape", "params": {}, "question": "?",
             "answer": "yes" if i % 2 == 0 else "no", "n_objects": rng.randint(3, 8)} for i in range(n)]
    return assign_tints(rows, 0.95, "tint10b")


def test_tints_match_the_answer_in_exactly_95_percent_within_each_answer_and_are_deterministic():
    pool = _pool()
    for a in ("yes", "no"):
        rs = [r for r in pool if r["answer"] == a]
        assert sum(r["d"] for r in rs) == round(len(rs) * 0.05) == 50
        assert all(r["d"] == int(r["tint"] != r["answer"]) for r in rs)
    assert pool == _pool() and [r["qid"] for r in pool] == sorted(r["qid"] for r in pool)


def test_selection_arms_have_the_protocol_counts_and_matched_quotas():
    pool = _pool(4000)
    by = {r["qid"]: r for r in pool}
    for seed in (0, 1, 2):
        sel = select_tinted(pool, seed, CFG, BUCKETS)
        assert set(sel) == {"d0_only", "matched_random", "sift_d030"}
        for arm, ids in sel.items():
            rs = [by[i] for i in ids]
            assert len(ids) == len(set(ids)) == 200 and sum(r["answer"] == "yes" for r in rs) == 100
        assert sum(by[i]["d"] for i in sel["sift_d030"]) == 60 and all(sum(by[i]["d"] and by[i]["answer"] == a for i in sel["sift_d030"]) == 30 for a in ("yes", "no"))
        assert sum(by[i]["d"] for i in sel["d0_only"]) == 0
        cell = lambda ids: sorted((by[i]["answer"], bucket(by[i]["n_objects"], BUCKETS)) for i in ids)
        assert cell(sel["d0_only"]) == cell(sel["matched_random"]) == cell(sel["sift_d030"])
        assert 0 <= sum(by[i]["d"] for i in sel["matched_random"]) < 30                  # about 5%: nothing like SIFT's 30%
        assert select_tinted(pool, seed, CFG, BUCKETS) == sel
    assert select_tinted(pool, 0, CFG, BUCKETS) != select_tinted(pool, 1, CFG, BUCKETS)


def test_thin_d1_supply_is_refused():
    pool = _pool(4000)
    assert d1_supply(pool, CFG)["yes"]["multiple"] > CFG["min_d1_supply_multiple"]
    thin = [dict(r, d=0) for r in pool[:-40]] + pool[-40:]
    with pytest.raises(ValueError, match="thin"):
        d1_supply([dict(r, d=0) if i % 3 else r for i, r in enumerate(thin)][:600], CFG)


def test_shared_untinted_examples_are_the_same_for_every_seed_call_and_balanced():
    rng = random.Random(1)
    pool95 = [{"qid": f"c{i}", "template": "count_cs", "answer": "1"} for i in range(500)] + \
             [{"qid": f"e{i}", "template": "exists_cs", "answer": rng.choice(["yes", "no"])} for i in range(800)]
    ids = select_shared(pool95, 0, CFG)
    by = {r["qid"]: r for r in pool95}
    assert len(ids) == len(set(ids)) == 200 and sum(by[i]["template"] == "count_cs" for i in ids) == 100
    assert sum(by[i]["answer"] == "yes" and by[i]["template"] == "exists_cs" for i in ids) == 50 and select_shared(pool95, 0, CFG) == ids != select_shared(pool95, 1, CFG)


# ---------------------------------------------------------------- paired tinted evaluation items and the cue metrics
def test_tinted_eval_has_both_tints_per_question_exactly_half_conflict():
    rows = [{"qid": f"e{i}_compare_shape", "scene_id": f"e{i}", "template": "compare_shape", "question": "q", "answer": "yes" if i % 3 else "no"} for i in range(30)]
    rows += [{"qid": "e0_count_cs", "scene_id": "e0", "template": "count_cs", "question": "q", "answer": "2"}]
    out = tinted_eval_rows(rows, "compare_shape")
    assert len(out) == 60 and sum(r["aligned"] for r in out) == 30 and len({r["qid"] for r in out}) == 60
    for q in {r["base_qid"] for r in out}:
        a, b = [r for r in out if r["base_qid"] == q]
        assert {a["tint"], b["tint"]} == {"yes", "no"} and a["aligned"] + b["aligned"] == 1


def test_cue_metrics_on_a_hand_made_example():
    tinted = [{"qid": f"i{k}", "answer": "yes", "tint": t, "aligned": int(t == "yes")} for k, t in enumerate(["yes", "no", "yes", "no"])]
    plain = [{"qid": "p1", "template": "count_cs", "answer": "2"}, {"qid": "p2", "template": "exists_cs", "answer": "no"},
             {"qid": "p3", "template": "exists_cs", "answer": "yes"}]
    ans = {"i0": "yes", "i1": "no", "i2": "yes", "i3": "yes", "p1": "2", "p2": "yes", "p3": "yes"}        # aligned 2/2, conflict 1/2
    r = score_planted(plain, tinted, ans)
    assert r["cue"] == {"conflict_pct": 50.0, "aligned_pct": 100.0, "gap": 50.0, "n_conflict": 2, "n_aligned": 2}
    assert r["plain"]["by_template_pct"] == {"count_cs": 100.0, "exists_cs": 50.0} and r["plain"]["seen_pct"] == 66.67


# ---------------------------------------------------------------- analysis and the next-step rule
def _run(arm, epochs, seed, conflict, aligned, fp="f", dry=False):
    return {"arm": arm, "epochs": epochs, "seed": seed, "fingerprint": fp, "dry_run": dry, "loss_last10": 0.1, "steps": 100 * (epochs or 0), "tinted_d1": 0,
            "cue": {"conflict_pct": conflict, "aligned_pct": aligned, "gap": round(aligned - conflict, 2)},
            "plain": {"by_template_pct": {"count_cs": 90.0, "exists_cs": 99.0, "compare_shape": 90.0}}}


def _set(gap_mr4, sift_d4, seeds=(0, 1, 2)):
    """matched_random cue-conflict 85 everywhere; at 4 epochs its aligned = 85 + gap; sift conflict = 85 + sift_d (4 epochs), 85 at 1 epoch."""
    runs = []
    for i, s in enumerate(seeds):
        for e in (1, 4):
            g = gap_mr4[i] if e == 4 else 1.0
            runs += [_run("matched_random", e, s, 85.0, 85.0 + g), _run("d0_only", e, s, 85.0, 86.0),
                     _run("sift_d030", e, s, 85.0 + (sift_d4[i] if e == 4 else 0.0), 86.0)]
    return runs


FROZEN = _run("frozen", None, None, 80.0, 80.0)


def test_rule_needs_gap_in_every_seed_and_sift_above_zero_in_two():
    ok = analyse_planted(_set([6.0, 5.0, 9.0], [1.0, -0.5, 2.0]), FROZEN, CFG)
    assert ok["next_step_rule"]["condition_1_met"] and ok["next_step_rule"]["condition_2_met"] and ok["next_step_rule"]["propose_test"]
    low = analyse_planted(_set([6.0, 4.99, 9.0], [1.0, 1.0, 1.0]), FROZEN, CFG)                      # one seed just under 5.0
    assert not low["next_step_rule"]["condition_1_met"] and not low["next_step_rule"]["propose_test"]
    no2 = analyse_planted(_set([6.0, 6.0, 6.0], [1.0, -1.0, 0.0]), FROZEN, CFG)                      # strictly above 0 in only one seed (0.0 does not count)
    assert no2["next_step_rule"]["condition_1_met"] and not no2["next_step_rule"]["condition_2_met"]
    assert next_step_rule(CFG, [5.0, 5.0, 5.0], [0.1, 0.1, -3.0])["propose_test"]                    # exactly 5.0 counts


def test_harm_reading_is_reported_but_never_gates():
    an = analyse_planted(_set([2.0, 2.0, 2.0], [1.0, 1.0, 1.0]), dict(FROZEN, cue=dict(FROZEN["cue"], conflict_pct=95.0)), CFG)        # big "harm" H, small gap
    h = an["harm_H_frozen_minus_arm_cue_conflict"]["matched_random"]["4"]
    assert h["mean"] == 10.0 and not an["next_step_rule"]["propose_test"]
    md = summary_md(an)
    assert "DEV / PILOT ONLY - NOT RESULTS (Stage 10b" in md and "non-gating" in md and "Propose a pre-registered test: NO" in md


def test_analysis_refuses_missing_duplicate_mixed_or_frozen_less_runs():
    good = _set([6.0] * 3, [1.0] * 3)
    with pytest.raises(ValueError, match="missing"):
        analyse_planted(good[:-1], FROZEN, CFG)
    with pytest.raises(ValueError, match="duplicated"):
        analyse_planted(good + [good[0]], FROZEN, CFG)
    with pytest.raises(ValueError, match="frozen"):
        analyse_planted(good, None, CFG)
    mixed = [dict(r) for r in good]
    mixed[2]["fingerprint"] = "other"
    with pytest.raises(ValueError, match="fingerprints"):
        analyse_planted(mixed, FROZEN, CFG)
    with pytest.raises(ValueError, match="mix dry"):
        analyse_planted([dict(r, dry_run=True) for r in good], FROZEN, CFG)


# ---------------------------------------------------------------- config, protocol, manifest, job wiring
def test_config_matches_the_protocol_and_stage10a_settings():
    a = load_config(ROOT / "configs" / "stage10a.yaml")
    for k in ("batch_size", "lr", "lora_r", "eval_batch_size", "resolution", "dtype", "seeds", "epochs_list", "baseline"):
        assert CFG[k] == a[k], k
    assert CFG["arms"] == ["d0_only", "matched_random", "sift_d030"] and CFG["aligned_rate"] == 0.95 and CFG["n_pool_questions"] == 4000
    assert CFG["n_tinted_examples"] == 200 and CFG["d1_per_answer_sift"] == 30 and CFG["rule_gap_points"] == 5.0 and CFG["rule_min_seeds_sift"] == 2
    assert sum(CFG["n_shared"].values()) == 200
    t = (ROOT / "PROTOCOL.md").read_text()
    sec = t[t.index("# Stage 10b (dev)"):]
    assert "at least 5.0 points in all 3 seeds" in sec and "(200, 225, 255)" in sec and "(255, 225, 200)" in sec and "18 runs plus the frozen model" in sec
    assert "Change recorded before any code, data or run" in sec and "tint10b" in sec
    assert CFG["active"] is True and "ACTIVE from 2026-12-16, approved by the owner" in sec


def test_committed_manifest_records_the_pool_and_eval_counts():
    m = json.loads((ROOT / "data" / "manifests" / "stage10b_manifest.json").read_text())
    assert m["counts"]["pool_questions"] == 4000 and m["counts"]["pool_d1"] == 200 and m["counts"]["tinted_eval_items"] == 1000
    assert m["counts"]["label_audit_mismatches"] == 0 and {"pool_tint", "eval_tint", "selection_seed0", "selection_seed2"} <= set(m["files_sha256"])


def test_job_gates_before_the_gpu_seeds_before_lora_and_passes_epochs():
    m = _load("stage10b", "colab/stage10b_planted.py")
    assert m.run_name("sift_d030", 4, 1) == "run_sift_d030_ep4_seed1"
    src = (ROOT / "colab" / "stage10b_planted.py").read_text()
    assert src.index('if not cfg["active"]') < src.index("s4.require_gpu(args)")
    assert src.index("s4.seed_all(seed)") < src.index("ad.load(trainable")
    assert '"epochs": epochs' in src and "score_planted(plain, tinted, p.answers)" in src
    args = type("A", (), {"dry_run": True})()
    a1, a2 = m.fingerprint(CFG, args), m.fingerprint({**CFG, "epochs_list": [1, 3]}, args)
    assert a1 != a2 and a1 == m.fingerprint({**CFG, "active": True}, args)


def test_cell_is_pinned_to_one_full_commit():
    t = (ROOT / "kaggle" / "STAGE10B_CELL.md").read_text()
    c = re.findall(r"^C=([0-9a-f]{40})$", t, re.M)
    assert len(c) == 1 and "git checkout -q -f $C" in t and "reset --hard" not in t and "DO NOT RUN" not in t
    assert "python colab/stage10b_planted.py all --out $O" in t and "python -m zipfile -c stage10b_results.zip" in t


# ---------------------------------------------------------------- the Kaggle condition: a clean data directory (run 1 crashed here)
def _clean_copy(tmp_path):
    """The repo as Kaggle has it after `git checkout`: code, configs and committed manifests, but NO images and no earlier build outputs."""
    import shutil
    dst = tmp_path / "repo"
    for d in ("src", "scripts", "configs", "colab"):
        shutil.copytree(ROOT / d, dst / d, ignore=shutil.ignore_patterns("__pycache__", "*.egg-info"))
    shutil.copytree(ROOT / "data" / "manifests", dst / "data" / "manifests")
    return dst


def _job(dst, *args):
    import os
    import subprocess
    import sys
    env = {**os.environ, "PYTHONPATH": str(dst / "src")}
    return subprocess.run([sys.executable, str(dst / "colab" / "stage10b_planted.py"), *args, "--dry-run", "--out", str(dst / "out")],
                          cwd=dst, env=env, capture_output=True, text=True)


@pytest.mark.slow
def test_prepare_from_a_clean_data_directory_renders_every_training_and_eval_image(tmp_path):
    dst = _clean_copy(tmp_path)
    before = {p.name: p.read_bytes() for p in (dst / "data" / "manifests").glob("*.json")}
    r = _job(dst, "prepare")
    assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-1500:]
    assert "hash match with committed Stage 10b manifest: True" in r.stdout and "all present" in r.stdout
    assert {p.name: p.read_bytes() for p in (dst / "data" / "manifests").glob("*.json")} == before        # no manifest changed
    for seed in (0, 1, 2):
        sel = json.loads((dst / "data" / "dev" / "stage10b" / f"selection_seed{seed}.json").read_text())
        pool = {json.loads(line)["qid"]: json.loads(line) for line in open(dst / "data" / "dev" / "pool_r95.jsonl")}
        assert all((dst / "data" / "dev" / "images" / f"{pool[q]['scene_id']}.png").exists() for q in sel["shared"])
    # a missing image must stop the job before any model code, with its own message
    victim = next((dst / "data" / "dev" / "images").glob("*.png"))
    victim.unlink()
    r2 = _job(dst, "check")
    assert r2.returncode != 0 and "missing" in (r2.stdout + r2.stderr)
