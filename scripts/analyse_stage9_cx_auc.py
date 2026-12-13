"""Stage 9 exploratory addendum (PROTOCOL.md): bias-free compare_cx from the saved yes-minus-no margins. CPU only; no model is run.
Usage: python scripts/analyse_stage9_cx_auc.py --from <s1> <s2> <s3> <s4> [--out reports/stage9]
Measure A: AUC of intended yes against intended no on all compare_cx items. Measure B: AUC of non-conflict intended-yes items against
conflict items (all intended no). All or nothing: writes only if all 72 runs plus frozen pass every check."""
import argparse
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from statistics import mean, stdev

from siftvqa import confirm
from siftvqa.config import ROOT, load_config, sha256_file
from siftvqa.diagnostics import auc
from siftvqa.followup import sign_counts
from siftvqa.formats import write_json_atomic
from siftvqa.variance import compare
from siftvqa.vlm_eval import held_out_conflict_report

BANNER = "EXPLORATORY - NOT A CLAIM (Stage 9 addendum)"
COMMIT = "917df5d"
TEMPLATE = "compare_cx"
BAND = 0.001                              # margins are stored rounded to 4 decimals: inside this band either prediction agrees
MEASURES = {"auc_a": "Measure A: AUC x 100, intended yes vs intended no (all compare_cx items)",
            "auc_b": "Measure B: AUC x 100, non-conflict intended-yes vs conflict items",
            "yes_share": "share of 'yes' predictions on compare_cx, %"}


def name_of(rec):
    return "frozen" if rec["arm"] == "frozen" else f"run_{rec['arm']}_seed{rec['seed']}"


def measures(rows, margins):
    """rows: compare_cx rows (qid, answer, what_if_d). -> (A, B) in points."""
    yes = [margins[r["qid"]] for r in rows if r["answer"] == "yes"]
    no = [margins[r["qid"]] for r in rows if r["answer"] == "no"]
    real_yes = [margins[r["qid"]] for r in rows if r["answer"] == "yes" and not r["what_if_d"]]
    trap = [margins[r["qid"]] for r in rows if r["what_if_d"]]
    return round(100 * auc(yes, no), 4), round(100 * auc(real_yes, trap), 4)


def check_run(rec, rows, preds, margins):
    """logps carry no commit, so tie them to the run: predictions + labels must reproduce the run record, and margins must match predictions.
    -> per-run values. Raises on any mismatch."""
    name = name_of(rec)

    def refuse(why):
        raise ValueError(f"refusing to report: {name}: {why}")

    ids = {r["qid"] for r in rows}
    if {q for q in margins if f"_{TEMPLATE}_" in q} != ids:
        refuse("the margins do not cover exactly the compare_cx items")
    if any(q not in preds for q in ids):
        refuse("predictions are missing for some compare_cx items")
    flags = {r["qid"]: int(preds[r["qid"]] == r["answer"]) for r in rows if r["what_if_d"]}
    if flags != rec["held_out_conflict_items"][TEMPLATE]:
        refuse("per-item conflict flags differ from the run record")
    got, want = held_out_conflict_report(rows, preds), rec["held_out"][TEMPLATE]
    for label, a, b in (("conflict", got["conflict_pct"], want["conflict_pct"]),
                        ("non-conflict yes", got["non_conflict_yes"]["pct"], want["non_conflict_yes"]["pct"]),
                        ("non-conflict no", got["non_conflict_no"]["pct"], want["non_conflict_no"]["pct"])):
        if a != b:
            refuse(f"{label} accuracy {a} differs from the run record {b}")
    in_band = sum(abs(margins[q]) < BAND for q in ids)
    wrong = sorted(q for q in ids if abs(margins[q]) >= BAND and preds[q] != ("yes" if margins[q] > 0 else "no"))
    if wrong:
        refuse(f"{len(wrong)} margins disagree with the prediction outside the band, e.g. {wrong[:3]}")
    a, b = measures(rows, margins)
    return {"auc_a": a, "auc_b": b, "yes_share": round(100 * sum(preds[q] == "yes" for q in ids) / len(ids), 4), "in_band": in_band}


def analyse(runs, frozen, cfg, rows, preds, margins):
    """preds / margins: run name -> dict qid -> value."""
    confirm.validate(runs, frozen, cfg)
    recs = [*runs, frozen]
    if any(r["dry_run"] or not r["git_commit"].startswith(COMMIT) for r in recs):
        raise ValueError(f"refusing to report: not a real run of commit {COMMIT}")
    missing = [name_of(r) for r in recs if name_of(r) not in preds or name_of(r) not in margins]
    if missing:
        raise ValueError(f"refusing to report: preds or logps missing for {len(missing)} runs, e.g. {missing[:3]}")
    per_run = {name_of(r): check_run(r, rows, preds[name_of(r)], margins[name_of(r)]) for r in recs}
    arms, seeds = cfg["arms"], cfg["seeds"]
    values = {m: {a: [per_run[f"run_{a}_seed{s}"][m] for s in seeds] for a in arms} for m in MEASURES}
    out = {"BANNER": BANNER, "git_commit": runs[0]["git_commit"], "fingerprint": runs[0]["fingerprint"], "n_runs": len(runs), "seeds": seeds,
           "measures": MEASURES,
           "items": {"compare_cx": len(rows), "intended_yes": sum(r["answer"] == "yes" for r in rows), "intended_no": sum(r["answer"] == "no" for r in rows),
                     "conflict": sum(bool(r["what_if_d"]) for r in rows), "non_conflict_yes": sum(r["answer"] == "yes" and not r["what_if_d"] for r in rows)},
           "per_arm": {m: {a: {"per_seed": v, "mean": round(mean(v), 3), "sd": round(stdev(v), 3)} for a, v in values[m].items()} for m in MEASURES},
           "frozen": {m: per_run["frozen"][m] for m in MEASURES},
           "margin_band": {"width": BAND, "items_in_band_per_run": {n: v["in_band"] for n, v in per_run.items()}},
           "paired": {}}
    a = cfg["primary_arm"]
    for base in (cfg["primary_baseline"], cfg["replication_baseline"]):
        diffs = {}
        for m in ("auc_a", "auc_b"):
            d = compare(values[m][a], values[m][base])["difference_a_minus_b"]
            d["signs"] = sign_counts(d["per_seed"])
            diffs[m] = d
        out["paired"][f"{a} minus {base}"] = diffs
    return out


def markdown(an):
    n, band = an["items"], an["margin_band"]["items_in_band_per_run"]
    L = ["# Stage 9 addendum: bias-free compare_cx", "", f"**{an['BANNER']}**", "",
         f"{an['n_runs']} runs plus the frozen run, commit `{an['git_commit'][:7]}`, fingerprint `{an['fingerprint']}`. {n['compare_cx']} compare_cx items "
         f"({n['intended_yes']} intended yes, {n['intended_no']} intended no; {n['conflict']} conflict, {n['non_conflict_yes']} non-conflict intended yes). "
         "Definitions: PROTOCOL.md, Stage 9 exploratory addendum. AUC x 100: 50 = chance. No pass/fail.", "",
         "## Per arm (mean (sd) over 24 seeds)", "", "| group | Measure A | Measure B | 'yes' predictions % |", "|---|---|---|---|"]
    L += [f"| {a} | " + " | ".join(f"{an['per_arm'][m][a]['mean']} ({an['per_arm'][m][a]['sd']})" for m in MEASURES) + " |" for a in an["per_arm"]["auc_a"]]
    L += ["| frozen (one run) | " + " | ".join(f"{an['frozen'][m]}" for m in MEASURES) + " |",
          f"| true share of intended yes | | | {round(100 * n['intended_yes'] / n['compare_cx'], 3)} |", "",
          "## Paired differences (points; 95% t interval, df 23)", "", "| comparison | measure | mean [95% CI] | paired sd | signs +/0/- |", "|---|---|---|---|---|"]
    L += [f"| {c} | {'A' if m == 'auc_a' else 'B'} | {d['mean']} [{d['ci95'][0]}, {d['ci95'][1]}] | {d['sd']} | "
          f"{d['signs']['positive']}/{d['signs']['zero']}/{d['signs']['negative']} |" for c, diffs in an["paired"].items() for m, d in diffs.items()]
    L += ["", f"Margin check: items with |yes_minus_no| < {an['margin_band']['width']} per run: total {sum(band.values())}, largest in one run {max(band.values())}; "
          "no disagreement outside the band.", "", "## Per seed", "", "| measure | group | values, seeds 21-44 |", "|---|---|---|"]
    L += [f"| {m} | {a} | {v['per_seed']} |" for m, per in an["per_arm"].items() for a, v in per.items()]
    return "\n".join(L) + "\n"


def load(folders):
    """-> runs, frozen, preds, margins from the session folders."""
    spec = importlib.util.spec_from_file_location("stage9_job", ROOT / "colab" / "stage9_test.py")
    job = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(job)
    runs, frozen, paths = job.read_runs(folders)
    preds, margins = {}, {}
    for file, p in paths.items():
        name = file.removesuffix(".json")
        for store, prefix, key in ((preds, "preds_", "predictions"), (margins, "logps_", "yes_minus_no")):
            q = p.parent / f"{prefix}{file}"
            if q.exists():
                store[name] = json.loads(q.read_text())[key]
    return runs, frozen, preds, margins


def labels():
    """Rebuild test_ext2 and return its compare_cx rows; refuses unless the questions match the committed manifest."""
    subprocess.run([sys.executable, "scripts/build_test_ext2.py", "--check", "--no-audit"], cwd=ROOT, check=True)
    path = ROOT / "data" / "test_ext2" / "questions.jsonl"
    want = json.loads((ROOT / "data" / "manifests" / "test_ext2_manifest.json").read_text())["files_sha256"]["questions"]
    if sha256_file(path) != want:
        raise ValueError("refusing to report: rebuilt test_ext2 differs from the committed manifest")
    return [r for r in map(json.loads, path.read_text().splitlines()) if r["template"] == TEMPLATE]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="sources", nargs="+", required=True)
    ap.add_argument("--out", default=str(ROOT / "reports" / "stage9"))
    args = ap.parse_args()
    runs, frozen, preds, margins = load(args.sources)
    an = analyse(runs, frozen, load_config(ROOT / "configs" / "stage9.yaml"), labels(), preds, margins)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    write_json_atomic(out / "cx_auc.json", an)
    (out / "cx_auc.md").write_text(markdown(an))
    print(markdown(an).split("## Per seed")[0])


if __name__ == "__main__":
    main()
