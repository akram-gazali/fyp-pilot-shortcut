"""PROTOCOL v6 / Stage 9: config matches the protocol, fresh scenes are excluded from earlier ones, selections and analysis rules."""
import importlib.util
import json

import pytest

from siftvqa import confirm
from siftvqa.config import ROOT, load_config

CFG = load_config(ROOT / "configs" / "stage9.yaml")


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_config_matches_protocol_v6():
    assert CFG["seeds"] == list(range(21, 37)) and CFG["margin_points"] == 1.0 and CFG["practical_reference_points"] == 2.0 and CFG["n_test_scenes"] == 2000
    assert CFG["arms"] == ["sift_d030", "loss_hard_mining", "matched_random"] and CFG["primary_baseline"] == "loss_hard_mining"
    used = set()
    for name in ("stage6b", "stage6c", "stage7", "stage8"):
        used |= set(load_config(ROOT / "configs" / f"{name}.yaml").get("seeds", []))
    assert not used & set(CFG["seeds"])
    covered = [s for lo, hi in CFG["sessions"] for s in range(lo, hi + 1)]
    assert covered == CFG["seeds"]


def test_test_ext2_manifest():
    m = json.loads((ROOT / "data" / "manifests" / "test_ext2_manifest.json").read_text())
    assert m["namespace"] == "test_ext2" and m["counts"]["scenes"] == 2000 and m["counts"]["label_audit_mismatches"] == 0
    assert m["n_scene_hashes_excluded"] == json.loads((ROOT / "data" / "manifests" / "test_ext_manifest.json").read_text())["n_scene_hashes_excluded"] + 1500


def test_new_scenes_skip_forbidden_content():
    ext = _load("build_test_ext", "scripts/build_test_ext.py")
    gcfg = load_config(ROOT / "configs" / "generator.yaml")
    ecfg = {"n_scenes": 5, "seed_namespace": "test_ext2"}
    first, _ = ext.new_scenes(gcfg, ecfg, set())
    from siftvqa.leakage import scene_hash
    again, skipped = ext.new_scenes(gcfg, ecfg, {scene_hash(first[0])})
    assert skipped >= 1 and scene_hash(first[0]) not in {scene_hash(s) for s in again}


def test_scripts_never_read_an_earlier_test_file():
    for p in ("colab/stage9_test.py", "scripts/build_stage9.py", "scripts/build_test_ext2.py"):
        src = (ROOT / p).read_text()
        for bad in ("test.jsonl", '"splits"', '"test_edits"', 'data" / "test_ext"'):
            assert bad not in src, (p, bad)


def test_real_run_requires_active_protocol():
    src = (ROOT / "colab" / "stage9_test.py").read_text()
    assert src.index("require_active()\n        s4.require_gpu") > 0


def _run(arm, seed, conflict, seen=90.0, consistent=95.0, items=(1, 1, 0, 0)):
    nc = {"pct": 90.0}
    return {"arm": arm, "seed": seed, "conflict": {"all_with_a_shortcut": {"conflict_pct": conflict, "consistent_pct": consistent},
                                                   "by_template": {t: {"conflict_pct": conflict} for t in ("count_cs", "exists_cs")}},
            "plain": {"seen_pct": seen}, "held_out": {"compare_cx": {"conflict_pct": 70.0, "non_conflict_yes": nc, "non_conflict_no": nc}},
            "trained_conflict_items": {f"q{i}": v for i, v in enumerate(items)}}


def _runs(gain, seen_drop=0.0, noise=0.1):
    out = []
    for i, s in enumerate(CFG["seeds"]):
        out.append(_run("sift_d030", s, 80 + gain + noise * (i % 2), seen=90 - seen_drop, items=(1, 1, 1, 0)))
        out.append(_run("loss_hard_mining", s, 80, items=(1, 1, 0, 0)))
        out.append(_run("matched_random", s, 79))
    return out


def test_success_rule_needs_margin_interval_and_both_guards():
    ok = confirm.analyse(_runs(2.5), None, CFG)
    assert ok["success_rule"]["success"] and ok["primary"]["items"]["discordant_share_mean"] == 0.25
    assert confirm.analyse(_runs(1.5), None, CFG)["success_rule"]["success"]                         # above the 1.0 margin (version 6.1)
    assert not confirm.analyse(_runs(0.8), None, CFG)["success_rule"]["success"]                     # below the margin
    assert not confirm.analyse(_runs(2.5, seen_drop=3.0), None, CFG)["success_rule"]["success"]      # seen guard
    assert ok["replication"]["comparison"] == "sift_d030 minus matched_random"
    assert "Success rule" in confirm.summary_md(ok)


def test_analysis_refuses_a_missing_run():
    with pytest.raises(ValueError):
        confirm.analyse(_runs(2.5)[:-1], None, CFG)


def test_stage9s_is_a_draft_with_stage8b_settings():
    s9s, s8b = load_config(ROOT / "configs" / "stage9s.yaml"), load_config(ROOT / "configs" / "stage8.yaml")
    assert s9s["active"] is False and s9s["seeds"] == [0, 1, 2]
    assert s9s["arms"] == ["matched_random", "loss_hard_mining", "sift_d030", "loss_hard_mining_qwen"]
    for k in ("epochs", "batch_size", "lr", "baseline", "held_out_templates", "seen_guard_points", "yes_guard_points"):
        assert s9s[k] == s8b[k], k
    assert "# Stage 9s (DRAFT" in (ROOT / "PROTOCOL.md").read_text()
    src = (ROOT / "colab" / "stage9s_smolvlm.py").read_text()
    assert src.index('if not cfg["active"]') < src.index("s4.require_gpu(args)")
    assert src.index("s4.seed_all(seed)") < src.index("ad.load(trainable")


def test_reference_of_2_points_never_gates_success():
    low = confirm.analyse(_runs(1.5), None, CFG)
    assert low["success_rule"]["success"] and not low["practical_reference"]["practically_meaningful"]
    high = confirm.analyse(_runs(3.0), None, CFG)
    assert high["practical_reference"]["practically_meaningful"] and high["practical_reference"]["mean_minus_reference"] == 1.05
    guarded = confirm.analyse(_runs(3.0, seen_drop=3.0), None, CFG)          # large gain but a failed guard: not supported, not "meaningful"
    assert not guarded["practical_reference"]["practically_meaningful"] and guarded["practical_reference"]["ci_lower_at_least_reference"]
    assert "does not gate success" in confirm.summary_md(high)


def test_v61_is_written_in_the_protocol():
    t = (ROOT / "PROTOCOL.md").read_text()
    v = t[t.index("# Version 6.1"):t.index("# Stage 8c: feasibility")]
    assert "**1.0 point**" in v and "does not gate success" in v and "before any Stage 9 GPU run" in v


def test_9s_hard_mining_uses_its_own_scores_and_qwen_arm_is_the_8b_set(tmp_path, monkeypatch):
    m = _load("stage9s", "colab/stage9s_smolvlm.py")
    calls = []
    monkeypatch.setattr(m.s8, "training_rows", lambda cfg, arm, seed: calls.append(arm) or ([], "sha"))
    monkeypatch.setattr(m, "own_hard_mining", lambda *a: calls.append("own") or ([], "sha"))
    for arm in ("loss_hard_mining", "loss_hard_mining_qwen", "sift_d030"):
        m.training_set({}, None, arm, 0, tmp_path)
    assert calls == ["own", "loss_hard_mining", "sift_d030"]
