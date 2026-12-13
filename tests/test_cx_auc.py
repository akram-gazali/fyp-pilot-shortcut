"""Stage 9 addendum: bias-free compare_cx. Tiny hand-made examples only."""
import importlib.util

import pytest

from siftvqa.config import ROOT, load_config
from siftvqa.diagnostics import auc
from siftvqa.vlm_eval import held_out_conflict_report

_spec = importlib.util.spec_from_file_location("cx_auc", ROOT / "scripts" / "analyse_stage9_cx_auc.py")
M = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(M)
CFG = load_config(ROOT / "configs" / "stage9.yaml")


def _row(i, answer, trap):
    return {"qid": f"y{i}_compare_cx_0", "answer": answer, "what_if_d": trap, "what_if_d_per_shortcut": {}}


ROWS = [_row(0, "yes", False), _row(1, "yes", False), _row(2, "no", True), _row(3, "no", False)]
QIDS = [r["qid"] for r in ROWS]
MARGINS = dict(zip(QIDS, [3.0, 1.0, 1.0, -2.0]))
PREDS = {q: "yes" if v > 0 else "no" for q, v in MARGINS.items()}


def _rec(arm, seed, preds=PREDS):
    h = held_out_conflict_report(ROWS, preds)
    return {"arm": arm, "seed": seed, "git_commit": "917df5d" + "0" * 33, "git_dirty": False, "fingerprint": "f", "dry_run": False, "complete": True,
            "n_eval_items": 4, "trained_conflict_items": {"q": 1}, "held_out": {"compare_cx": h},
            "held_out_conflict_items": {"compare_cx": {QIDS[2]: int(preds[QIDS[2]] == "no")}}}


def test_auc_by_hand_with_a_tie():
    # positives 3, 1 against negatives 1, -2: pairs 3>1, 3>-2, 1=1 (half), 1>-2 -> 3.5 / 4
    assert auc([3.0, 1.0], [1.0, -2.0]) == 0.875
    assert M.measures(ROWS, MARGINS) == (87.5, 75.0)            # B: real yes 3, 1 against the one trap at 1 -> 1.5 / 2


def test_a_shift_towards_no_changes_neither_measure():
    assert M.measures(ROWS, {q: v - 10 for q, v in MARGINS.items()}) == M.measures(ROWS, MARGINS)


def test_margin_band_agrees_with_either_prediction_and_is_counted():
    tiny = {**MARGINS, QIDS[3]: 0.0009}                          # predicted "no", margin barely positive
    assert M.check_run(_rec("frozen", None), ROWS, PREDS, tiny)["in_band"] == 1
    with pytest.raises(ValueError, match="outside the band"):
        M.check_run(_rec("frozen", None), ROWS, PREDS, {**MARGINS, QIDS[3]: 0.001})


def test_logps_that_do_not_belong_to_the_run_are_refused():
    other = {**PREDS, QIDS[0]: "no"}
    with pytest.raises(ValueError, match="accuracy"):
        M.check_run(_rec("frozen", None), ROWS, other, MARGINS)
    with pytest.raises(ValueError, match="flags"):
        M.check_run(_rec("frozen", None), ROWS, {**PREDS, QIDS[2]: "no"}, MARGINS)


def test_all_or_nothing():
    runs = [_rec(a, s) for a in CFG["arms"] for s in CFG["seeds"]]
    frozen = _rec("frozen", None)
    preds = {M.name_of(r): PREDS for r in [*runs, frozen]}
    margins = {M.name_of(r): MARGINS for r in [*runs, frozen]}
    out = M.analyse(runs, frozen, CFG, ROWS, preds, margins)
    assert out["n_runs"] == 72 and out["paired"]["sift_d030 minus loss_hard_mining"]["auc_a"]["mean"] == 0
    assert M.markdown(out).count("EXPLORATORY - NOT A CLAIM") == 1
    for bad in ((runs[:-1], frozen, preds, margins), (runs, None, preds, margins), (runs, frozen, preds, {**margins, "frozen": {}}),
                (runs, frozen, {k: v for k, v in preds.items() if k != "frozen"}, margins),
                ([{**r, "git_commit": "a" * 40} for r in runs], {**frozen, "git_commit": "a" * 40}, preds, margins)):
        with pytest.raises(ValueError, match="refusing"):
            M.analyse(bad[0], bad[1], CFG, ROWS, bad[2], bad[3])
