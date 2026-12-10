"""PROTOCOL v6 draft (test, confirmatory, NOT active): draft marker, fixed seeds, no test-split reads, planning arithmetic."""
import importlib.util

from siftvqa.config import ROOT

spec = importlib.util.spec_from_file_location("plan_v6", ROOT / "scripts" / "plan_v6.py")
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)


def test_v6_is_a_draft_and_declares_primary_and_seeds():
    t = (ROOT / "PROTOCOL.md").read_text()
    v6 = t[t.index("# Version 6 (DRAFT"):]
    assert "NOT ACTIVE" in v6 and "**21-36**" in v6 and "`sift_d030` minus `loss_hard_mining`" in v6
    assert "`sift_d100` is exploratory only" in v6 and "--save-logprobs" in v6 and "test_ext2" in v6


def test_planning_script_never_reads_a_test_split():
    src = (ROOT / "scripts" / "plan_v6.py").read_text()
    assert "test.jsonl" not in src and "splits/test" not in src and "data/test" not in src


def test_gpu_estimate_matches_stage7_timings():
    g = P.gpu(1000)
    assert g["eval_items_per_run"] == 5000 and abs(g["hours_per_run"] - (120 + 30 + 5000 * 0.0866) / 3600) < 0.001
    assert [s["runs"] for s in g["sessions"]] == [16, 15, 18]


def test_power_is_monotone_in_items():
    rows = {(r["planning_sd_value"], r["conflict_items"], r["psi"], r["delta"]): r["power"] for r in P.power_table([880, 1760])}
    assert rows[(1.108, 1760, 0.03, 2.0)] > rows[(1.108, 880, 0.03, 2.0)]
