"""Noise diagnostic (dev, descriptive): threshold, proxy metrics, MDD, seeding facts read from the job sources."""
import importlib.util
import re

import pytest

from siftvqa.config import ROOT
from siftvqa.noise import best_threshold, mdd_seed_only, paired_row, parent_qid, proxy_metrics


def test_best_threshold_separates_and_prefers_zero():
    t = best_threshold([1.0, 2.0, 3.0], [-3.0, -2.0, -1.0])
    assert -1.0 < t < 1.0
    assert best_threshold([], [1.0]) is None


def test_proxy_metrics_calibrated_beats_raw_when_model_is_shifted():
    # model scores everything 2.0 too high: raw margin>0 calls all 'yes'; calibration on non-conflict edits fixes it
    m = {f"q{i}__rel": [2.0 + (1.0 if i % 2 else -1.0), "yes" if i % 2 else "no"] for i in range(20)}
    m.update({"c1__rel": [1.5, "no"], "c2__rel": [1.6, "no"]})
    px = proxy_metrics(m, {"c1", "c2"})
    assert px["n_conflict_linked"] == 2 and px["raw_acc"] == 0.0 and px["calibrated_acc"] == 100.0
    assert parent_qid("x00002_t_compare_cs_0__rel") == "x00002_t_compare_cs_0"


def test_paired_row_and_mdd():
    r = paired_row([1, 2, 3, 4, 5], [2, 3, 4, 6, 6])
    assert r["mean_diff"] == 1.2 and r["df"] == 4 and r["paired_sd"] > 0
    m = mdd_seed_only(1.0, 16, 15)
    assert abs(m["point"] - (2.131 + 0.866) / 4) < 0.01 and m["upper95"] > m["point"]
    with pytest.raises(ValueError):
        mdd_seed_only(1.0, 9, 8)


def test_seeding_order_in_jobs_matches_the_noise_memo():
    """Arms of one seed share the init because seed_all runs before the model (and its LoRA) is built, and the shuffle is Random(seed)."""
    for f in ("colab/stage8_selectors.py", "colab/stage7_test.py", "colab/stage6c_heldout.py"):
        p = ROOT / f
        if not p.exists():
            continue
        t = p.read_text()
        if "seed_all(seed)" in t:
            assert t.index("seed_all(seed)") < t.index("load_model(args, for_training=True)"), f
    s4 = (ROOT / "colab" / "stage4_feasibility.py").read_text()
    assert "random.Random(seed)" in s4 and "rng.shuffle(order)" in s4
    spec = importlib.util.spec_from_file_location("check_seeding", ROOT / "scripts" / "check_seeding.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    a, b = [f"e{i}" for i in range(10)], [f"e{i}" for i in range(8)] + ["x1", "x2"]
    pa, pb = m.positions(a, 3), m.positions(b, 3)
    assert all(pa[q] == pb[q] for q in a[:8])            # same index in the file means same training step
    assert re.search(r"seed", (ROOT / "colab" / "stage8_selectors.py").read_text())
