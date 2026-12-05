"""Descriptive diagnostics on dev predictions (Stage 6b). None of them is a criterion."""


def auc(pos, neg):
    """Probability that a random positive scores above a random negative (ties count half)."""
    if not pos or not neg:
        return None
    ranked = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    rank_sum, i = 0.0, 0
    while i < len(ranked):
        j = i
        while j < len(ranked) and ranked[j][0] == ranked[i][0]:
            j += 1
        rank_sum += (i + j + 1) / 2 * sum(lbl for _v, lbl in ranked[i:j])     # mean 1-based rank of the tie group
        i = j
    return (rank_sum - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def relevant_edit_yesno(edits, preds, logps, held_out_template):
    """Held-out relevant edits: accuracy by true answer, and (if log-probs were kept) the AUC of
    log p(yes) - log p(no) for true-yes against true-no items."""
    recs = [e for e in edits if e["template"] == held_out_template]
    by = {a: [e for e in recs if e["answers"]["relevant"] == a] for a in ("yes", "no")}
    out = {f"true_{a}": {"n": len(rs), "correct": sum(preds.get(e["relevant_scene"]) == a for e in rs)} for a, rs in by.items()}
    margins = None
    if logps:
        margins = {e["relevant_scene"]: [round(logps[e["relevant_scene"]]["yes"] - logps[e["relevant_scene"]]["no"], 5),
                                         e["answers"]["relevant"]] for e in recs}
    out["auc"] = None
    if margins:
        a = auc([m for m, t in margins.values() if t == "yes"], [m for m, t in margins.values() if t == "no"])
        out["auc"] = None if a is None else round(a, 5)
    out["margins"] = margins
    return out


def count_conflict_errors(rows, preds, template="count_cs"):
    """Conflict (d=1) count questions, true answer 0-2 against 3 and more, with the direction of errors."""
    out = {}
    for name, keep in (("true_0_2", lambda a: a <= 2), ("true_3_plus", lambda a: a >= 3)):
        rs = [r for r in rows if r["template"] == template and r["d"] and keep(int(r["answer"]))]
        c = {"n": len(rs), "correct": 0, "under": 0, "over": 0, "other": 0}
        for r in rs:
            p = preds.get(r["qid"])
            if p == r["answer"]:
                c["correct"] += 1
            elif p is None or not p.isdigit():
                c["other"] += 1
            else:
                c["under" if int(p) < int(r["answer"]) else "over"] += 1
        out[name] = c
    return out
