"""Answer-label distributions of selected sets, pools and the dev eval set (Stage 6b, task c)."""
from collections import Counter

from .selectors import bucket_of


def label_stats(rows, buckets):
    out = {}
    for t in sorted({r["template"] for r in rows}):
        rs = [r for r in rows if r["template"] == t]
        out[t] = {"n": len(rs), "d1": sum(r["d"] for r in rs),
                  "answers": dict(sorted(Counter(r["answer"] for r in rs).items())),
                  "d1_by_answer": dict(sorted(Counter(r["answer"] for r in rs if r["d"]).items())),
                  "object_buckets": dict(sorted(Counter(str(bucket_of(r["n_objects"], buckets)) for r in rs).items()))}
    return out


def tvd(a, b):
    """Total variation distance between two count dicts, as a share in [0, 1]."""
    na, nb = sum(a.values()), sum(b.values())
    return round(sum(abs(a.get(k, 0) / na - b.get(k, 0) / nb) for k in set(a) | set(b)) / 2, 4)


def label_report(sets, references, buckets, baseline="matched_random"):
    """sets: list of {"group", "seed", "arm", "rows"}; references: {name: rows}, must include "eval" and one
    "pool_<group's rate>" per group (key given by set["pool"]). Each set is compared with the baseline arm of the same
    group and seed, with its pool and with the dev eval set, per template."""
    refs = {k: label_stats(v, buckets) for k, v in references.items()}
    stats = {(s["group"], s["seed"], s["arm"]): label_stats(s["rows"], buckets) for s in sets}
    out = []
    for s in sets:
        key = (s["group"], s["seed"], s["arm"])
        base = stats[s["group"], s["seed"], baseline]
        entry = {"group": s["group"], "seed": s["seed"], "arm": s["arm"], "templates": {}}
        for t, st in stats[key].items():
            entry["templates"][t] = {**st, "tvd_vs_baseline": tvd(st["answers"], base[t]["answers"]),
                                     "tvd_buckets_vs_baseline": tvd(st["object_buckets"], base[t]["object_buckets"]),
                                     "tvd_vs_pool": tvd(st["answers"], refs[s["pool"]][t]["answers"]),
                                     "tvd_vs_eval": tvd(st["answers"], refs["eval"][t]["answers"])}
        out.append(entry)
    return {"baseline": baseline, "references": refs, "sets": out}


def label_md(rep, banner):
    L = ["# Answer-label distributions of selected sets", "", f"**{banner}**", "",
         f"TVD = total variation distance of the answer distribution (0 identical, 1 disjoint). Baseline: {rep['baseline']} "
         "of the same group and seed.", ""]
    templates = sorted({t for s in rep["sets"] for t in s["templates"]})
    for t in templates:
        answers = sorted({a for s in rep["sets"] for a in s["templates"][t]["answers"]}
                         | {a for r in rep["references"].values() if t in r for a in r[t]["answers"]})
        L += [f"## {t}", "", "| set | n | d=1 | " + " | ".join(f"ans {a}" for a in answers) + " | TVD base | TVD pool | TVD eval |",
              "|" + "---|" * (len(answers) + 6)]
        for name, r in rep["references"].items():
            if t in r:
                L.append(f"| {name} (reference) | {r[t]['n']} | {r[t]['d1']} | "
                         + " | ".join(str(r[t]["answers"].get(a, 0)) for a in answers) + " | | | |")
        for s in rep["sets"]:
            v = s["templates"][t]
            L.append(f"| {s['group']} s{s['seed']} {s['arm']} | {v['n']} | {v['d1']} | "
                     + " | ".join(str(v["answers"].get(a, 0)) for a in answers)
                     + f" | {v['tvd_vs_baseline']} | {v['tvd_vs_pool']} | {v['tvd_vs_eval']} |")
        L.append("")
    return "\n".join(L)
