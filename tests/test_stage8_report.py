"""Stage 8 official report (dev): hand-check logic and contrasts on a tiny synthetic analysis; committed report carries the banner."""
import importlib.util

from siftvqa.config import ROOT

spec = importlib.util.spec_from_file_location("report_stage8", ROOT / "scripts" / "report_stage8.py")
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)


def tiny():
    def arm(vals):
        return {"per_seed": vals, "mean": sum(vals) / 5, "sd": 1.0}
    pa = {m: {a: arm([v + i for i in range(5)]) for a, v in (("matched_random", 90.0), ("sift_d030", 92.0), ("loss_hard_mining", 90.0),
                                                              ("d0_only", 90.5), ("sift_d100", 93.0))} for m in (R.CX, R.TRAINED, R.COUNT)}
    return {"per_arm": pa}


def test_contrasts_are_paired_differences():
    c = R.contrasts(tiny())
    one = c["sift_d030 minus loss_hard_mining, trained-template conflict"]
    assert one["mean"] == 2.0 and one["paired_sd"] == 0.0


def test_committed_report_has_banner_and_no_pass_fail():
    t = (ROOT / "reports" / "stage8" / "REPORT.md").read_text()
    assert "DEV / PILOT ONLY" in t and "d0_only" in t
    assert "supported" not in t.lower().replace("not supported", "")


def test_stage8c_report_states_negative_verdict_and_banner():
    t = (ROOT / "reports" / "stage8c" / "REPORT.md").read_text()
    assert "DEV / PILOT ONLY" in t and "negative feasibility result" in t and "0 of 12534" in t and "num2words" in t


def test_stage8c_report_covers_d2_d3_and_the_no_bias():
    t = (ROOT / "reports" / "stage8c" / "REPORT.md").read_text()
    assert "it fits" in t and "fit check only" in t and 'reflects a "no" bias' in t and "closed as a SIFT testbed for both models" in t
    assert "Lowest family that meets the floor: `cmp_L2_R2` at 89.0%" in t and "cmp_L1_R1` at 85.19%" in t


def test_smolvlm_shares_on_a_hand_made_case():
    import importlib.util
    spec = importlib.util.spec_from_file_location("cx", ROOT / "scripts" / "smolvlm_cx_shares.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    rows = [{"qid": "a", "answer": "no", "what_if_d": 1}, {"qid": "b", "answer": "yes", "what_if_d": 0},
            {"qid": "c", "answer": "yes", "what_if_d": 0}, {"qid": "d", "answer": "no", "what_if_d": 0}]
    r = m.shares(rows, {k: "no" for k in "abcd"})                  # an always-"no" model
    assert r["conflict_pct"] == 100.0 and r["non_conflict_yes"]["pct"] == 0.0 and r["pred_share_all_pct"] == {"yes": 0.0, "no": 100.0}
