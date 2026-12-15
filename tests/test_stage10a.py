"""Stage 10a (dev, training-length sweep): epochs loop, analysis and next-step rule, config, protocol, job wiring, cell. CPU only, no model."""
import importlib.util
import json
import re
import sys

import pytest

from siftvqa.config import ROOT, load_config
from siftvqa.lengthstudy import analyse_lengths, next_step_rule, summary_md

CFG = load_config(ROOT / "configs" / "stage10a.yaml")


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- the epochs loop of the adapter (stub model, no weights)
def _adapter(monkeypatch, torch):
    from siftvqa.models.smolvlm2 import SmolVLM2Adapter
    seen = []

    class Out:
        def __init__(self, loss):
            self.loss = loss

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1))

        def forward(self, **b):
            return Out((self.w - b["x"]).pow(2).mean())

    ad = object.__new__(SmolVLM2Adapter)
    ad.dry, ad.model, ad.dtype = False, Net(), torch.float32
    ad.encode = lambda s: [1]
    ad._train_batch = lambda rows, targets: seen.append([r["qid"] for r in rows]) or {"x": torch.tensor([float(len(rows))])}
    for f in ("reset_peak_memory_stats", "synchronize"):
        monkeypatch.setattr(torch.cuda, f, lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda *a, **k: 0)
    return ad, seen


def test_adapter_epochs_loop_reshuffles_and_epoch_one_equals_the_one_pass_order(monkeypatch):
    torch = pytest.importorskip("torch")
    ex = [{"qid": f"q{i}", "answer": "yes", "question": "?", "template": "t"} for i in range(8)]
    ad, one = _adapter(monkeypatch, torch)
    r1 = ad.train(ex, {"batch_size": 4, "lr": 1e-3}, seed=0)              # no "epochs" key: one pass, exactly as before Stage 10a
    ad4, four = _adapter(monkeypatch, torch)
    r4 = ad4.train(ex, {"batch_size": 4, "lr": 1e-3, "epochs": 4}, seed=0)
    assert r1["steps"] == 2 and r4["steps"] == 8 and len(r4["losses"]) == 8
    assert four[:2] == one                                                   # epoch 1 of a 4-epoch run is the 1-epoch run
    epochs = [sum(four[2 * k:2 * k + 2], []) for k in range(4)]
    assert all(sorted(e) == sorted(x["qid"] for x in ex) for e in epochs)    # every epoch sees every example once
    assert len({tuple(e) for e in epochs}) > 1                               # and reshuffles
    ad5, capped = _adapter(monkeypatch, torch)
    assert ad5.train(ex, {"batch_size": 4, "lr": 1e-3, "epochs": 4, "max_steps": 3}, seed=0)["steps"] == 3


# ---------------------------------------------------------------- analysis and the next-step rule
def _run(arm, epochs, seed, tc, fp="f", dry=False):
    return {"arm": arm, "epochs": epochs, "seed": seed, "fingerprint": fp, "dry_run": dry, "loss_last10": 0.1,
            "conflict": {"all_with_a_shortcut": {"conflict_pct": tc, "consistent_pct": 95.0}}, "plain": {"seen_pct": 94.0},
            "held_out": {"compare_cx": {"conflict_pct": 99.0, "non_conflict_yes": {"pct": 55.0}}},
            "selected_d1": {"all": {"d1_pct": 0.0 if arm == "d0_only" else 18.0}}, "steps": 100 * (epochs or 0)}


def _set(harm4, gain1, gain4, seeds=(0, 1, 2)):
    """base 90 everywhere; d0_only = base + harm (per seed, epochs 4; 0 at 1 epoch); sift = base + gain."""
    runs = []
    for i, s in enumerate(seeds):
        for e in (1, 4):
            runs += [_run("matched_random", e, s, 90.0),
                     _run("d0_only", e, s, 90.0 + (harm4[i] if e == 4 else 0.0)),
                     _run("sift_d030", e, s, 90.0 + (gain1 if e == 1 else gain4)[i])]
    return runs


FROZEN = _run("frozen", None, None, 60.0)


def test_rule_proposes_a_test_only_when_both_conditions_hold():
    an = analyse_lengths(_set([-3.0, -2.5, -1.5], [1.0, 1.0, 1.0], [2.0, 0.5, 3.0]), FROZEN, CFG)
    assert an["readings"]["a_shortcut_harm_d0_only_minus_matched_random"]["4"]["mean"] == -2.333
    assert an["next_step_rule"]["condition_a_met"] and an["next_step_rule"]["condition_b_met"] and an["next_step_rule"]["propose_test"]
    no_b = analyse_lengths(_set([-3.0, -2.5, -1.5], [1.0, 1.0, 1.0], [2.0, 0.5, 0.5]), FROZEN, CFG)      # larger in only 1 of 3 seeds
    assert no_b["next_step_rule"]["condition_a_met"] and not no_b["next_step_rule"]["condition_b_met"] and not no_b["next_step_rule"]["propose_test"]
    one_pos = analyse_lengths(_set([-5.0, -4.0, 0.5], [1.0, 1.0, 1.0], [2.0, 2.0, 2.0]), FROZEN, CFG)    # mean -2.83 but one seed not negative
    assert not one_pos["next_step_rule"]["condition_a_met"]
    weak = analyse_lengths(_set([-2.0, -1.5, -1.9], [1.0, 1.0, 1.0], [2.0, 2.0, 2.0]), FROZEN, CFG)      # all negative, mean -1.8 > -2.0
    assert not weak["next_step_rule"]["condition_a_met"] and not weak["next_step_rule"]["propose_test"]
    tie = analyse_lengths(_set([-3.0, -3.0, -3.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]), FROZEN, CFG)        # "strictly larger": equal does not count
    assert not tie["next_step_rule"]["condition_b_met"]


def test_exact_boundary_of_condition_a_is_met():
    r = next_step_rule(CFG, {"mean": -2.0, "per_seed": [-1.0, -2.0, -3.0]}, [1, 1, 1], [0, 0, 0])
    assert r["condition_a_met"] and r["propose_test"]


def test_readings_c_and_signs_and_summary_banner():
    an = analyse_lengths(_set([-3.0, -3.0, -3.0], [1.0, 2.0, 3.0], [2.0, 3.0, 3.0]), FROZEN, CFG)
    c = an["readings"]["c_change_in_b_longest_minus_shortest"]
    assert c["per_seed"] == [1.0, 1.0, 0.0] and c["mean"] == 0.667 and c["df"] == 2 and c["signs"]["zero"] == 1
    md = summary_md(an)
    assert "DEV / PILOT ONLY - NOT RESULTS (Stage 10a" in md and "Propose a pre-registered SIFT-versus-random test: YES" in md
    assert "reported, not read" in md and an["training"]["d0_only"]["realised_d1_pct_all"] == [0.0, 0.0, 0.0]


def test_dry_run_results_without_training_losses_still_analyse():
    runs = [dict(r, loss_last10=None, dry_run=True) for r in _set([-3.0] * 3, [1.0] * 3, [2.0] * 3)]
    an = analyse_lengths(runs, dict(FROZEN, dry_run=True), CFG)
    assert an["per_arm"]["loss_last10"]["d0_only"]["4"]["mean"] is None and "Stage 10a" in summary_md(an)


def test_analysis_refuses_missing_duplicate_mixed_or_frozen_less_runs():
    good = _set([-3.0, -3.0, -3.0], [1.0] * 3, [2.0] * 3)
    with pytest.raises(ValueError, match="missing"):
        analyse_lengths(good[:-1], FROZEN, CFG)
    with pytest.raises(ValueError, match="duplicated"):
        analyse_lengths(good + [good[0]], FROZEN, CFG)
    with pytest.raises(ValueError, match="frozen"):
        analyse_lengths(good, None, CFG)
    mixed = [dict(r) for r in good]
    mixed[3]["fingerprint"] = "other"
    with pytest.raises(ValueError, match="fingerprints"):
        analyse_lengths(mixed, FROZEN, CFG)
    dry = [dict(r, dry_run=True) for r in good]
    with pytest.raises(ValueError, match="mix dry"):
        analyse_lengths(dry, FROZEN, CFG)


# ---------------------------------------------------------------- config, protocol, job wiring
def test_config_matches_the_protocol_and_stage9s_settings():
    s9s = load_config(ROOT / "configs" / "stage9s.yaml")
    assert CFG["active"] is True and CFG["arms"] == ["d0_only", "matched_random", "sift_d030"] and CFG["seeds"] == [0, 1, 2]
    assert CFG["epochs_list"] == [1, 4] and CFG["rule_harm_points"] == 2.0 and CFG["rule_min_seeds_b"] == 2
    for k in ("batch_size", "lr", "lora_r", "eval_batch_size", "resolution", "dtype", "held_out_templates", "baseline"):
        assert CFG[k] == s9s[k], k
    t = (ROOT / "PROTOCOL.md").read_text()
    sec = t[t.index("# Stage 10a (dev)"):]
    assert "ACTIVE from 2026-12-15, approved by the owner" in sec and "18 runs plus the frozen model" in sec and "No Stage 9s run is reused" in sec
    assert "mean <= -2.0 points" in sec and "at least 2 of 3 seeds" in sec


def test_job_uses_stage8_sets_names_runs_per_length_and_gates_before_the_gpu(tmp_path, monkeypatch):
    m = _load("stage10a", "colab/stage10a_length.py")
    assert m.run_name("d0_only", 4, 2) == "run_d0_only_ep4_seed2"
    src = (ROOT / "colab" / "stage10a_length.py").read_text()
    assert src.index('if not cfg["active"]') < src.index("s4.require_gpu(args)")
    assert src.index("s4.seed_all(seed)") < src.index("ad.load(trainable")
    assert '"epochs": epochs' in src and "s8.training_rows(s8cfg, arm, seed)" in src and "pool_scores" not in src
    calls = []
    args = type("A", (), {"dry_run": True})()
    a1, a2 = m.fingerprint(CFG, args), m.fingerprint({**CFG, "epochs_list": [1, 3]}, args)
    assert a1 != a2 and a1 == m.fingerprint({**CFG, "active": False}, args)


def test_cell_is_pinned_to_one_full_commit():
    t = (ROOT / "kaggle" / "STAGE10A_CELL.md").read_text()
    c = re.findall(r"^C=([0-9a-f]{40})$", t, re.M)
    assert len(c) == 1 and "git checkout -q -f $C" in t and "reset --hard" not in t and "DO NOT RUN" not in t
    assert "python colab/stage10a_length.py all --out $O" in t and "python -m zipfile -c stage10a_results.zip" in t
