"""Noise diagnostic (DEV / PILOT ONLY, descriptive; Stage 9 prep). Which per-run metric has the best signal-to-noise?

Only data that exists is used. Saved yes-minus-no margins exist ONLY for held-out relevant-edit images (Stages 6b, 6c, 7), not for the
original conflict items, and Stage 8 saved none. So the AUC and calibrated-accuracy columns are PROXIES on edit images and are
labelled so. Nothing here is a criterion."""
from math import sqrt
from statistics import mean, stdev

from siftvqa.diagnostics import auc
from siftvqa.variance import CHI2, T975

BANNER = "DEV / PILOT ONLY - NOT RESULTS (noise diagnostic, descriptive; proxy metrics on edit images)"
T80 = {4: 0.941, 15: 0.866}          # one-sided 80% Student t, df 4 and 15 (power term of the MDD)


def parent_qid(edit_id):
    """'x00002_t_compare_cs_0__rel' -> the original question id it was edited from."""
    return edit_id.split("__")[0]


def best_threshold(yes_margins, no_margins):
    """Threshold t (predict yes iff margin > t) that maximises balanced accuracy on the given items; ties go to the t nearest 0.
    Returns None if one class is empty."""
    if not yes_margins or not no_margins:
        return None
    vals = sorted(set(yes_margins) | set(no_margins))
    cands = [vals[0] - 1.0] + [(a + b) / 2 for a, b in zip(vals, vals[1:])] + [vals[-1] + 1.0]
    def bal(t):
        return (sum(m > t for m in yes_margins) / len(yes_margins) + sum(m <= t for m in no_margins) / len(no_margins)) / 2
    return max(cands, key=lambda t: (round(bal(t), 12), -abs(t)))


def proxy_metrics(margins, conflict_qids):
    """margins: edit id -> [margin, true answer]. Edits whose parent question is a conflict item are 'conflict-linked'.
    -> AUC over all edit items; calibrated and raw (margin > 0) accuracy on the conflict-linked edits, with the threshold fitted
    on the NON-conflict-linked edits (balanced error)."""
    items = {k: (float(m), t) for k, (m, t) in margins.items()}
    a = auc([m for m, t in items.values() if t == "yes"], [m for m, t in items.values() if t == "no"])
    link = {k for k in items if parent_qid(k) in conflict_qids}
    rest = [v for k, v in items.items() if k not in link]
    thr = best_threshold([m for m, t in rest if t == "yes"], [m for m, t in rest if t == "no"])
    out = {"auc": a, "n_items": len(items), "n_conflict_linked": len(link), "threshold": thr, "calibrated_acc": None, "raw_acc": None}
    if link and thr is not None:
        pts = [items[k] for k in link]
        out["calibrated_acc"] = 100.0 * sum((m > thr) == (t == "yes") for m, t in pts) / len(pts)
        out["raw_acc"] = 100.0 * sum((m > 0) == (t == "yes") for m, t in pts) / len(pts)
    if a is not None:
        out["auc"] = 100.0 * a                   # points, so every metric is on the same scale
    return out


def mdd_seed_only(sd_paired, k, df_sd):
    """Seed-noise-only minimum detectable paired difference at k seeds (80% power, two-sided 5%), point sd and upper-95 sd.
    Item sampling noise is NOT included (it is part of the per-run score already when the score is a mean over items)."""
    tcrit = T975[k - 1]
    t80 = T80.get(k - 1)
    if t80 is None:
        raise ValueError("t80 table has df 4 and 15 only")
    lo_hi = CHI2[df_sd]
    up = sd_paired * sqrt(df_sd / lo_hi[0])
    f = (tcrit + t80) / sqrt(k)
    return {"point": round(f * sd_paired, 3), "upper95": round(f * up, 3)}


def paired_row(base, arm):
    """base, arm: per-seed values in the same seed order."""
    d = [x - y for x, y in zip(arm, base)]
    sd = stdev(d)
    return {"mean_diff": round(mean(d), 3), "paired_sd": round(sd, 3), "dz": None if sd == 0 else round(mean(d) / sd, 3),
            "matched_sd": round(stdev(base), 3), "paired_over_matched_sd": None if stdev(base) == 0 else round(sd / stdev(base), 3),
            "n": len(d), "df": len(d) - 1}


def add_mdd16(row):
    """MDD at 16 seeds using this comparison's own paired sd as the planning sd; its upper-95 bound uses the df of that estimate."""
    row["mdd_k16_seed_noise"] = mdd_seed_only(row["paired_sd"], 16, row["df"])
    return row
