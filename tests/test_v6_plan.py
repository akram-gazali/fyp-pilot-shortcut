"""PROTOCOL v6 (test, confirmatory): owner values, fixed seeds, no test-split reads, planning arithmetic."""
import importlib.util

from siftvqa.config import ROOT

spec = importlib.util.spec_from_file_location("plan_v6", ROOT / "scripts" / "plan_v6.py")
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)


def test_v6_is_active_with_the_owner_values():
    t = (ROOT / "PROTOCOL.md").read_text()
    v6 = t[t.index("# Version 6 (ACTIVE"):t.index("# Stage 8c: feasibility")]
    assert "**2.0 points**" in v6 and "**2000 scenes**" in v6 and "OWNER:" not in v6 and "DRAFT;" not in v6
    assert "**21-36**" in v6 and "`sift_d030` minus `loss_hard_mining`" in v6 and "`sift_d100` is exploratory only" in v6
    assert "at most 0.50" in v6


def test_success_rule_power_is_half_at_the_margin():
    assert abs(P.rule_power(2.0, 2.0, 0.5) - 0.5) < 1e-9
    assert P.rule_power(2.43, 2.0, 0.5) > 0.75


def test_planning_script_never_reads_a_test_split():
    src = (ROOT / "scripts" / "plan_v6.py").read_text()
    assert "test.jsonl" not in src and "splits/test" not in src and "data/test" not in src


def test_gpu_estimate_per_session_from_stage7_timings():
    g = P.gpu(2000, 9936)
    assert [s["training_runs"] for s in g["sessions"]] == [18, 18, 18, 18] and [s["frozen"] for s in g["sessions"]] == [True, False, False, False]
    assert abs(g["hours_per_run"] - (1085 - 850 * 0.0887) / 3600) < 0.001 and all(5.0 < s["hours"] < 6.0 for s in g["sessions"])


def test_power_is_monotone_in_items():
    rows = {(r["planning_sd_value"], r["conflict_items"], r["psi"], r["delta"]): r["power"] for r in P.power_table([880, 1760])}
    assert rows[(1.108, 1760, 0.03, 2.0)] > rows[(1.108, 880, 0.03, 2.0)]


def test_more_seeds_shrink_only_the_seed_noise():
    new, old = P.power_table([1703], 24), P.power_table([1703], 16)
    assert all(n["se"] < o["se"] for n, o in zip(new, old))
    floor = (0.06 / 1703 * 1e4) ** 0.5                       # the item part, common to all seeds
    assert min(r["se"] for r in P.power_table([1703], 24) if r["psi"] == 0.06) > floor
