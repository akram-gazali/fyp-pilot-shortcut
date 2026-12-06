"""Stage 6b follow-up: paired-sd detectable difference, sign counts, shortcut applicability, option costs."""
import pytest

from siftvqa import dsl
from siftvqa.config import ROOT, load_config
from siftvqa.devdata import dev_scenes, main_scene_hashes, make_question
from siftvqa.followup import (hypothetical_conflict, items_for_margin, measured_timing, metric_block, option_costs, paired_mdd,
                              sign_counts, structure, correlation)
from siftvqa.power import min_detectable_delta
from siftvqa.seeding import make_rng

GCFG = load_config(ROOT / "configs" / "generator.yaml")


def test_sign_counts_exact():
    assert sign_counts([1, 2, 3, 4, 5]) == {"positive": 5, "zero": 0, "negative": 0, "sign_test_p": 0.0625}
    assert sign_counts([1, -1, 0, 2]) == {"positive": 2, "zero": 1, "negative": 1, "sign_test_p": 1.0}
    assert sign_counts([0, 0])["sign_test_p"] is None


def test_paired_mdd_matches_the_power_model():
    # SE^2 = (psi - delta^2)/n + sd_diff^2/k, i.e. power.py with sigma = sd_diff / sqrt(2)
    got = paired_mdd(355, 0.05, 2.0, 8)
    ref = min_detectable_delta(355, 0.05, 2.0 / 2 ** 0.5 / 100, 8)
    assert got == pytest.approx(100 * ref, abs=0.01)
    assert paired_mdd(355, 0.05, 4.0, 5) is None                     # seed noise alone too large
    assert paired_mdd(355, 0.05, 1.0, 8) < paired_mdd(355, 0.05, 2.0, 8)


def test_pairing_helps_only_when_seeds_are_correlated():
    base = [74, 79, 79, 81, 86]
    shared = [b - 2 + 0.3 * i for i, b in enumerate(base)]            # same seed effect: paired sd small
    mixed = [86, 74, 81, 79, 79]
    a = metric_block(shared, base, 0.05, {"n": 355}, coverage=0.71)
    b = metric_block(mixed, base, 0.05, {"n": 355}, coverage=0.71)
    assert a["sd_paired_difference"] < a["sd_independent_pooled"] and a["seed_correlation_arm_vs_baseline"] > 0.95
    assert b["sd_paired_difference"] > b["sd_independent_pooled"]
    assert set(a["mdd_points"]["n"]) == {"k=5", "k=8"} and "items_for_3_point_margin" in a
    assert a["signs"]["negative"] == 5 and correlation([1, 1, 1], [1, 2, 3]) is None


def test_items_for_margin_floor_and_unreachable():
    assert items_for_margin(0.01, 0.0, 5, 0.5)["items"] == items_for_margin(0.03, 0.0, 5, 0.5)["items"]   # psi raised to the margin
    assert items_for_margin(0.05, 6.0, 8, 0.71) == {"items": None, "scenes": None}
    r = items_for_margin(0.05, 1.0, 8, 0.5)
    assert r["scenes"] == pytest.approx(2 * r["items"], abs=1)


def test_which_templates_contain_the_count_program():
    assert structure("compare_cs")["contains_count_cs_program"] and structure("compare_cs")["n_terms_with_colour_and_shape"] == 1
    for t in ("compare_cc", "compare_shape", "exists_cs"):
        assert not structure(t)["contains_count_cs_program"] and structure(t)["n_terms_with_colour_and_shape"] == 0
    assert structure("count_cs")["n_terms_with_colour_and_shape"] == 1


def test_what_if_shortcut_on_compare_cs_only_changes_intended_no():
    forbidden = main_scene_hashes({**GCFG, "n_scenes": 50})
    scenes, _ = dev_scenes(GCFG, "dev", "eval", 80, forbidden)
    n_no = n_flip = 0
    for sc in scenes:
        q = make_question(sc, "compare_cs", GCFG, make_rng("t", sc["scene_id"]), sc["scene_id"], [])
        h = hypothetical_conflict(dsl.from_dict(q["program"]), sc, q["answer"])
        if q["answer"] == "yes":
            assert h["any_differs"] == 0        # dropping a filter can only raise the left count
        else:
            n_no += 1
            n_flip += h["any_differs"]
    assert n_no > 0 and n_flip > 0


def test_option_costs_arithmetic():
    runs = [{"train_seconds": 130.0, "steps": 100, "sec_per_eval_item": 0.1, "n_eval_items": 2838, "wall_seconds": 130 + 283.8 + 10}] * 3
    t = measured_timing(runs)
    assert t["sec_per_step"] == pytest.approx(1.3) and t["overhead_sec"] == pytest.approx(10)
    c = option_costs(t)
    assert c["per_run_hours"]["dev_6b_eval"] == pytest.approx((130 + 283.8 + 10) / 3600, abs=0.01)
    assert c["dev_confirmation_hours"]["b_seeds_5_to_7_matched_random_and_shortcut_aware"] == pytest.approx(6 * 0.1178 + 0.25, abs=0.02)
    assert c["test_study_hours"]["1000_scenes"]["hours_per_run"] > c["test_study_hours"]["500_scenes"]["hours_per_run"]


def test_followup_code_never_reads_a_test_file():
    for f in ("src/siftvqa/followup.py", "scripts/analyse_stage6b_followup.py"):
        text = (ROOT / f).read_text()
        assert "test.jsonl" not in text and "test_edits" not in text and '"splits" /' not in text and "SPL" not in text, f
