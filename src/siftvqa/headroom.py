"""Stage 8a frozen-headroom check (DEV / PILOT ONLY; PROTOCOL.md version 5 draft). A candidate held-out template qualifies for the
selector study only if the FROZEN model's held-out conflict accuracy is at most `qualify_max_conflict_pct` and there are at least
`qualify_min_conflict_items` conflict items. All candidates are reported whether or not they qualify. Dev scenes only."""
from .vlm_eval import accuracy, held_out_conflict_report

BANNER = "DEV / PILOT ONLY - NOT RESULTS (Stage 8a frozen-headroom check; PROTOCOL.md version 5 draft)"


def candidate_row(template, rows, preds, cfg):
    """One row of the headroom report for `template`: rows are its eval questions (with what_if_d), preds {qid: answer}."""
    rs = [r for r in rows if r["template"] == template]
    h = held_out_conflict_report(rs, preds)
    ok_acc = h["n_conflict"] > 0 and h["conflict_pct"] <= cfg["qualify_max_conflict_pct"]
    ok_n = h["n_conflict"] >= cfg["qualify_min_conflict_items"]
    return {"template": template, "n_questions": len(rs), "n_conflict_items": h["n_conflict"],
            "conflict_pct_of_questions": round(100 * h["n_conflict"] / len(rs), 2) if rs else None,
            "frozen_conflict_accuracy_pct": h["conflict_pct"], "frozen_plain_accuracy_pct": accuracy(rs, preds),
            "frozen_non_conflict_yes_pct": h["non_conflict_yes"]["pct"], "conflict_intended_answers": h["conflict_intended_answers"],
            "by_rule": h["by_rule"], "accuracy_ok": ok_acc, "enough_conflict_items": ok_n, "qualifies": bool(ok_acc and ok_n)}


def headroom_report(rows, preds, cfg):
    """All candidates in config order; refuses to drop one."""
    out = [candidate_row(t, rows, preds, cfg) for t in cfg["candidates"]]
    if len(out) != len(cfg["candidates"]) or any(r["n_questions"] == 0 for r in out):
        raise ValueError("a candidate has no questions: every candidate must be scored and reported")
    return {"BANNER": BANNER, "rule": {"max_conflict_accuracy_pct": cfg["qualify_max_conflict_pct"],
                                       "min_conflict_items": cfg["qualify_min_conflict_items"]},
            "candidates": out, "qualifying": [r["template"] for r in out if r["qualifies"]]}


def headroom_md(rep, extra=None):
    L = ["# Stage 8a: frozen-model headroom on candidate held-out templates", "", f"**{rep['BANNER']}**", "",
         f"Rule (fixed before the run): frozen held-out conflict accuracy <= {rep['rule']['max_conflict_accuracy_pct']}% and at least "
         f"{rep['rule']['min_conflict_items']} conflict items. Dev eval scenes only. All four candidates are listed.", "",
         "| template | questions | conflict items | frozen conflict acc % | frozen plain acc % | non-conflict yes % | qualifies |", "|---|---|---|---|---|---|---|"]
    for r in rep["candidates"]:
        L.append(f"| {r['template']} | {r['n_questions']} | {r['n_conflict_items']} | {r['frozen_conflict_accuracy_pct']} | "
                 f"{r['frozen_plain_accuracy_pct']} | {r['frozen_non_conflict_yes_pct']} | **{r['qualifies']}** |")
    L += ["", f"Qualifying: {rep['qualifying'] or 'none'}."]
    if extra:
        L += ["", *extra]
    return "\n".join(L)
