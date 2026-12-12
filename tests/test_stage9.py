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
    assert CFG["seeds"] == list(range(21, 37)) and CFG["margin_points"] == 2.0 and CFG["n_test_scenes"] == 2000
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
    assert not confirm.analyse(_runs(1.5), None, CFG)["success_rule"]["success"]                     # below the margin
    assert not confirm.analyse(_runs(2.5, seen_drop=3.0), None, CFG)["success_rule"]["success"]      # seen guard
    assert ok["replication"]["comparison"] == "sift_d030 minus matched_random"
    assert "Success rule" in confirm.summary_md(ok)


def test_analysis_refuses_a_missing_run():
    with pytest.raises(ValueError):
        confirm.analyse(_runs(2.5)[:-1], None, CFG)


def test_stage9s_is_a_draft_with_stage8b_settings():
    s9s, s8b = load_config(ROOT / "configs" / "stage9s.yaml"), load_config(ROOT / "configs" / "stage8.yaml")
    assert s9s["active"] is False and s9s["seeds"] == [0, 1, 2] and set(s9s["arms"]) <= set(s8b["arms"])
    for k in ("epochs", "batch_size", "lr", "baseline", "held_out_templates", "seen_guard_points", "yes_guard_points"):
        assert s9s[k] == s8b[k], k
    assert "# Stage 9s (DRAFT" in (ROOT / "PROTOCOL.md").read_text()
    src = (ROOT / "colab" / "stage9s_smolvlm.py").read_text()
    assert src.index('if not cfg["active"]') < src.index("s4.require_gpu(args)")
    assert src.index("s4.seed_all(seed)") < src.index("ad.load(trainable")
