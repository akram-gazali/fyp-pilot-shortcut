"""Scoring of model answers: answer normalisation, plain accuracy, and the paired-subset joint
score. No model or GPU needed here, so it is unit-tested locally. The Colab script calls it.

Two endpoints are always kept separate:
  plain accuracy  - original image, ALL questions
  joint score     - PAIRED subset only: original, relevant edit and irrelevant edit all correct
"""
import re
from collections import defaultdict

from .edits import joint_correct

_WORDS = {"zero": "0", "none": "0", "no objects": "0", "one": "1", "two": "2", "three": "3", "four": "4",
          "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10"}


def normalize_answer(text):
    """Map free-form model output to the canonical answer string ("yes"/"no"/digits).
    Takes the first yes/no/number found; anything else is returned stripped (and scores wrong)."""
    t = text.strip().lower()
    m = re.search(r"\b(yes|no)\b", t)
    d = re.search(r"\b\d+\b", t)
    w = re.search(r"\b(" + "|".join(k for k in _WORDS if " " not in k) + r")\b", t)
    cands = [(x.start(), x.group(1) if x is m or x is w else x.group(0)) for x in (m, d, w) if x]
    if not cands:
        return t
    _, val = min(cands)
    return _WORDS.get(val, val)


def accuracy(rows, preds):
    """% correct over rows (dicts with qid, answer); preds: qid -> normalised answer. Missing = wrong."""
    return round(100 * sum(preds.get(r["qid"]) == r["answer"] for r in rows) / len(rows), 2) if rows else None


def plain_accuracy_report(test_rows, preds, held_out_template):
    """Plain accuracy on ALL questions, split seen / held-out and by template."""
    seen = [r for r in test_rows if r["template"] != held_out_template]
    held = [r for r in test_rows if r["template"] == held_out_template]
    by_t = defaultdict(list)
    for r in test_rows:
        by_t[r["template"]].append(r)
    return {"n_all": len(test_rows), "all_pct": accuracy(test_rows, preds),
            "seen_pct": accuracy(seen, preds), "n_seen": len(seen),
            "held_out_pct": accuracy(held, preds), "n_held_out": len(held),
            "by_template_pct": {t: accuracy(rs, preds) for t, rs in sorted(by_t.items())}}


def joint_report(edit_recs, preds_by_scene, held_out_template):
    """Joint score on the paired subset. preds_by_scene: key -> normalised answer, where the keys
    are the original qid, relevant_scene id and irrelevant_scene id of each edit record.
    Records without all three predictions count as wrong."""
    def one(recs):
        if not recs:
            return None
        ok = [joint_correct(preds_by_scene.get(r["qid"]), preds_by_scene.get(r["relevant_scene"]),
                            preds_by_scene.get(r["irrelevant_scene"]), r["answers"]) for r in recs]
        orig = [preds_by_scene.get(r["qid"]) == r["answers"]["original"] for r in recs]
        rel = [preds_by_scene.get(r["relevant_scene"]) == r["answers"]["relevant"] for r in recs]
        irr = [preds_by_scene.get(r["irrelevant_scene"]) == r["answers"]["irrelevant"] for r in recs]
        pc = lambda xs: round(100 * sum(xs) / len(xs), 2)
        return {"n_paired": len(recs), "joint_pct": pc(ok), "original_pct": pc(orig),
                "relevant_edit_pct": pc(rel), "irrelevant_edit_pct": pc(irr)}
    held = [r for r in edit_recs if r["template"] == held_out_template]
    seen = [r for r in edit_recs if r["template"] != held_out_template]
    return {"held_out": one(held), "seen": one(seen), "all_paired": one(edit_recs)}


def conflict_report(rows, preds):
    """Accuracy on conflict items (d=1: at least one shortcut disagrees with the intended answer) and on
    consistent items (d=0), overall and by template. Rows need qid, answer, template, d and "shortcuts".
    A template with no shortcut has no conflict items by definition and is reported as null."""
    def one(rs):
        c = [r for r in rs if r["d"]]
        k = [r for r in rs if not r["d"]]
        return {"n_conflict": len(c), "conflict_pct": accuracy(c, preds),
                "n_consistent": len(k), "consistent_pct": accuracy(k, preds)}
    app = [r for r in rows if r.get("shortcuts")]
    return {"all_with_a_shortcut": one(app) if app else None,
            "by_template": {t: (one([r for r in app if r["template"] == t]) if any(r["template"] == t for r in app) else None)
                            for t in sorted({r["template"] for r in rows})}}


def held_out_conflict_report(rows, preds):
    """Held-out conflict accuracy (PROTOCOL.md version 4 draft): accuracy on the original-image held-out questions whose
    what-if shortcut answer differs from the intended answer, and on the others, with the split by intended answer.
    Rows need qid, answer and what_if_d."""
    def acc(rs):
        return {"n": len(rs), "pct": accuracy(rs, preds)}
    conflict = [r for r in rows if r["what_if_d"]]
    other = [r for r in rows if not r["what_if_d"]]
    return {"n_conflict": len(conflict), "conflict_pct": accuracy(conflict, preds),
            "conflict_intended_answers": {a: sum(r["answer"] == a for r in conflict) for a in ("yes", "no")},
            "non_conflict": acc(other), "non_conflict_yes": acc([r for r in other if r["answer"] == "yes"]),
            "non_conflict_no": acc([r for r in other if r["answer"] == "no"]),
            "by_rule": {n: sum(r["what_if_d_per_shortcut"].get(n, 0) for r in rows)
                        for n in sorted({n for r in rows for n in r["what_if_d_per_shortcut"]})}}
