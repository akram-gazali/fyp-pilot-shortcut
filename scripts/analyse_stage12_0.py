"""Stage 12.0 (PROTOCOL.md "Stage 12"): finish the Stage 7 relevant-edit breakdown. CPU only, EXPLORATORY, post hoc.

Stage 7 saved log p(yes) - log p(no) for every compare_cs relevant edit (diagnostics.relevant_edit.margins of the frozen model and the 32 runs).
This script rebuilds those edited scenes with the unchanged builders, recovers c1 and c2 by running the executor on the two count terms, and
splits the accuracy by the case the edit lands in, by tie size k and by edit kind. The 1,038 test_ext numbers quoted in the protocol must
reproduce before anything about all 1,393 sets is written.

Usage: python scripts/analyse_stage12_0.py"""
import glob
import importlib.util
import json
import statistics as st
import subprocess
import sys

from siftvqa import dsl
from siftvqa.config import ROOT, load_config
from siftvqa.diagnostics import auc
from siftvqa.edits import make_paired_edits
from siftvqa.executor import execute
from siftvqa.formats import write_json_atomic
from siftvqa.scene import render
from siftvqa.seeding import make_rng

BANNER = "DEV / PILOT ONLY - NOT RESULTS (Stage 12.0, post hoc)"
OUT = ROOT / "reports" / "stage12_0"
S7 = ROOT / "reports" / "stage7"
# build_edits.py has no --check and rewrites these two tracked files, so they must be clean before it runs and unchanged after.
TRACKED_BY_BUILD_EDITS = ["reports/stage3_edits.json", "data/manifests/stage3_edits_manifest.json"]
CASES = ("B1_near", "B1_far", "B2_eq", "B3_lt", "B4_lt0", "B5_zero")
# the numbers in PROTOCOL.md Stage 12 (1,038 test_ext sets)
EXPECTED = {"n": 1038, "frozen_tie": {1: 78.2, 2: 36.9, 3: 23.7}, "trained_tie": {1: 65.5, 2: 26.9, 3: 17.5},
            "frozen_auc": 74.3, "trained_auc": (95.7, 87.7, 99.2), "corr": -0.98, "frozen_22_single": (33, 30)}


def git_dirty(paths):
    return subprocess.run(["git", "status", "--porcelain", "--", *paths], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()


def rebuild_inputs():
    """Run both builders unchanged; both must reproduce their committed manifests."""
    dirty = git_dirty(TRACKED_BY_BUILD_EDITS)
    if dirty:
        sys.exit(f"STOP: build_edits.py would overwrite files with uncommitted changes:\n{dirty}")
    subprocess.run([sys.executable, "scripts/build_edits.py"], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
    dirty = git_dirty(TRACKED_BY_BUILD_EDITS)
    if dirty:
        sys.exit(f"STOP: build_edits.py did not reproduce its committed manifest / report:\n{dirty}")
    subprocess.run([sys.executable, "scripts/build_test_ext.py", "--check"], cwd=ROOT, check=True)


def case_of(c1, c2):
    if c1 > c2:
        return "B1_near" if c1 - c2 == 1 else "B1_far"
    if c1 == c2:
        return "B2_eq" if c1 else "B5_zero"
    return "B3_lt" if c1 else "B4_lt0"


def item(program, scene, part):
    c1, c2 = execute(program.left, scene), execute(program.right, scene)
    return {"c1": c1, "c2": c2, "case": case_of(c1, c2), "multi": scene["edit"]["kind"] == "multi", "part": part}


def existing_items():
    """The 500 existing test scenes: the edited scene JSONs written by build_edits.py."""
    out = {}
    for line in open(ROOT / "data" / "splits" / "test.jsonl"):
        q = json.loads(line)
        path = ROOT / "data" / "test_edits" / f"{q['qid']}__rel.json"
        if q["template"] == "compare_cs" and path.exists():
            out[f"{q['qid']}__rel"] = item(dsl.from_dict(q["program"]), json.loads(path.read_text()), "existing")
    return out


def test_ext_items():
    """test_ext keeps only the edited images, so its edited scenes are rebuilt with the builder's own functions and each render is
    compared with the saved PNG."""
    from PIL import Image
    spec = importlib.util.spec_from_file_location("build_test_ext", ROOT / "scripts" / "build_test_ext.py")
    b = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(b)
    gcfg, ecfg, dcfg = (load_config(ROOT / "configs" / f"{n}.yaml") for n in ("generator", "test_ext", "dev"))
    forbidden = b.main_scene_hashes(gcfg)
    b.dev_scenes(gcfg, dcfg["seed_namespace"], "pool", dcfg["n_pool_scenes"], forbidden)
    b.dev_scenes(gcfg, dcfg["seed_namespace"], "eval", dcfg["n_eval_scenes"], forbidden)
    scenes, _ = b.new_scenes(gcfg, ecfg, forbidden)
    by_id = {s["scene_id"]: s for s in scenes}
    saved = {e["qid"] for e in map(json.loads, open(ROOT / "data" / "test_ext" / "edits.jsonl")) if e["template"] == "compare_cs"}
    out = {}
    for q in b.build_questions(scenes, ecfg, gcfg, [], b.load_eval_shortcuts(ROOT / "configs" / "eval_shortcuts.yaml")):
        if q["template"] != "compare_cs":
            continue
        program = dsl.from_dict(q["program"])
        pair = make_paired_edits({**by_id[q["scene_id"]], "scene_id": q["qid"]}, program, gcfg,
                                 make_rng(ecfg["seed_namespace"], "edit", q["qid"]))
        if pair is None:
            continue
        rel = pair["relevant"]
        png = Image.open(ROOT / "data" / "test_ext" / "images" / f"{rel['scene_id']}.png").convert("RGB")
        if png.tobytes() != render(rel).tobytes():
            sys.exit(f"STOP: rebuilt edit {rel['scene_id']} differs from the saved image")
        out[rel["scene_id"]] = item(program, rel, "test_ext")
    if {k[: -len("__rel")] for k in out} != saved:
        sys.exit("STOP: the rebuilt test_ext edits are not the builder's edits")
    return out


def load_margins():
    """{run name: {edited scene id: margin}}; 'frozen' first."""
    files = [S7 / "frozen.json"] + [S7 / p.split("/")[-1] for p in sorted(glob.glob(str(S7 / "run_*.json")))]
    out = {}
    for f in files:
        m = json.loads(f.read_text())["diagnostics"]["relevant_edit"]["margins"]
        out[f.stem] = {k: v[0] for k, v in m.items()}
    return out


def pct(n_right, n):
    return round(100 * n_right / n, 2) if n else None


def run_stats(margins, items, ids):
    """One model on one set of edits. 'yes' is predicted when m > 0; the answer is yes only if c1 > c2."""
    right = {i: (margins[i] > 0) == (items[i]["c1"] > items[i]["c2"]) for i in ids}

    def acc(keep):
        sel = [i for i in ids if keep(items[i])]
        return {"n": len(sel), "acc": pct(sum(right[i] for i in sel), len(sel))}

    ties = [i for i in ids if items[i]["case"] == "B2_eq"]
    pos = [margins[i] for i in ids if items[i]["case"] == "B1_near"]
    out = {"by_case": {c: acc(lambda x, c=c: x["case"] == c) for c in CASES},
           "tie_by_k": {k: acc(lambda x, k=k: x["case"] == "B2_eq" and x["c1"] == k) for k in (1, 2, 3, 4)},
           "by_case_and_kind": {f"{c}:{kind}": acc(lambda x, c=c, kind=kind: x["case"] == c and x["multi"] == (kind == "multi"))
                                for c in CASES for kind in ("single", "multi")},
           "tie_by_k_and_kind": {f"{k}:{kind}": acc(lambda x, k=k, kind=kind: x["case"] == "B2_eq" and x["c1"] == k
                                                    and x["multi"] == (kind == "multi")) for k in (1, 2, 3, 4) for kind in ("single", "multi")},
           "auc_tie": round(100 * auc(pos, [margins[i] for i in ties]), 2),
           "n_auc": [len(pos), len(ties)],
           "median_tie_margin": st.median(margins[i] for i in ties),
           "tie_acc": pct(sum(right[i] for i in ties), len(ties))}
    return out


def spread(values):
    v = [x for x in values if x is not None]
    return {"mean": round(st.mean(v), 2), "min": round(min(v), 2), "max": round(max(v), 2)} if v else None


def analyse(margins, items, ids):
    frozen = run_stats(margins["frozen"], items, ids)
    runs = {name: run_stats(m, items, ids) for name, m in margins.items() if name != "frozen"}
    trained = {}
    for group in ("by_case", "tie_by_k", "by_case_and_kind", "tie_by_k_and_kind"):
        trained[group] = {key: {"n": frozen[group][key]["n"], **(spread(r[group][key]["acc"] for r in runs.values()) or {})}
                          for key in frozen[group]}
    trained["auc_tie"] = spread(r["auc_tie"] for r in runs.values())
    corr = st.correlation([r["median_tie_margin"] for r in runs.values()], [r["tie_acc"] for r in runs.values()])
    return {"n_sets": len(ids), "n_multi": sum(items[i]["multi"] for i in ids), "n_runs": len(runs), "frozen": frozen, "trained": trained,
            "corr_median_tie_margin_vs_tie_acc": round(corr, 3), "runs": runs}


def check_reproduction(a):
    """-> list of numbers that differ from PROTOCOL.md (empty = all reproduce)."""
    bad = []

    def want(name, got, exp):
        if got != exp:
            bad.append(f"{name}: got {got}, protocol says {exp}")

    want("n sets", a["n_sets"], EXPECTED["n"])
    for k, v in EXPECTED["frozen_tie"].items():
        want(f"frozen ({k},{k})", round(a["frozen"]["tie_by_k"][k]["acc"], 1), v)
        want(f"trained mean ({k},{k})", round(a["trained"]["tie_by_k"][k]["mean"], 1), EXPECTED["trained_tie"][k])
    want("frozen AUC_tie", round(a["frozen"]["auc_tie"], 1), EXPECTED["frozen_auc"])
    want("trained AUC_tie", tuple(round(a["trained"]["auc_tie"][x], 1) for x in ("mean", "min", "max")), EXPECTED["trained_auc"])
    want("correlation", round(a["corr_median_tie_margin_vs_tie_acc"], 2), EXPECTED["corr"])
    s = a["frozen"]["tie_by_k_and_kind"]["2:single"]
    want("frozen (2,2) single-object (accuracy, n)", (round(s["acc"]), s["n"]), EXPECTED["frozen_22_single"])
    return bad


def summary_md(an):
    a, e = an["all"], an["test_ext"]

    def cell(x):
        return "-" if x.get("acc") is None else f"{x['acc']:.1f}"

    def tr(x):
        return "-" if x.get("mean") is None else f"{x['mean']:.1f} ({x['min']:.1f} to {x['max']:.1f})"

    L = [f"# Stage 12.0: where the Stage 7 relevant edits fail", "", f"**{BANNER}.** EXPLORATORY: used to motivate Stage 12A, never as a result.", "",
         "Relevant edits of the `compare_cs` test questions. 'Yes' when log p(yes) - log p(no) > 0. Trained = mean (min to max) of the "
         f"{a['n_runs']} Stage 7 runs. `AUC_tie`: c1 - c2 = 1 against c1 = c2 > 0, 0 to 100, 50 = chance.", "",
         f"Reproduction check: the protocol's {e['n_sets']:,} `test_ext` numbers reproduce exactly.", ""]
    for title, part in (("1,038 `test_ext` sets", e), ("All 1,393 sets", a)):
        f, t = part["frozen"], part["trained"]
        L += [f"## {title}", "", f"{part['n_multi']} of {part['n_sets']} relevant edits are `multi` (more than one object changed).", "",
              "| Edit lands on | n | Frozen | Trained |", "|---|---|---|---|"]
        for c in CASES:
            L.append(f"| {c} | {f['by_case'][c]['n']} | {cell(f['by_case'][c])} | {tr(t['by_case'][c])} |")
        L += ["", "| Tie (k, k) | n | Frozen | Trained | Frozen single (n) | Frozen multi (n) | Trained single | Trained multi |", "|---|---|---|---|---|---|---|---|"]
        for k in (1, 2, 3, 4):
            s, m = f["tie_by_k_and_kind"][f"{k}:single"], f["tie_by_k_and_kind"][f"{k}:multi"]
            L.append(f"| ({k},{k}) | {f['tie_by_k'][k]['n']} | {cell(f['tie_by_k'][k])} | {tr(t['tie_by_k'][k])} | {cell(s)} ({s['n']}) | "
                     f"{cell(m)} ({m['n']}) | {tr(t['tie_by_k_and_kind'][f'{k}:single'])} | {tr(t['tie_by_k_and_kind'][f'{k}:multi'])} |")
        L += ["", "| Case | Frozen single (n) | Frozen multi (n) | Trained single | Trained multi |", "|---|---|---|---|---|"]
        for c in CASES:
            s, m = f["by_case_and_kind"][f"{c}:single"], f["by_case_and_kind"][f"{c}:multi"]
            L.append(f"| {c} | {cell(s)} ({s['n']}) | {cell(m)} ({m['n']}) | {tr(t['by_case_and_kind'][f'{c}:single'])} | "
                     f"{tr(t['by_case_and_kind'][f'{c}:multi'])} |")
        L += ["", f"- `AUC_tie` ({f['n_auc'][0]} against {f['n_auc'][1]}): frozen {f['auc_tie']:.1f}; trained {tr(t['auc_tie'])}.",
              f"- Correlation across the {part['n_runs']} runs between the median tie margin and tie accuracy: {part['corr_median_tie_margin_vs_tie_acc']:.3f}.", ""]
    L += ["## Limits", "- Post hoc, on edits that models had already been scored on.",
          "- The (4,4) row has 5 sets.", "- A case also differs in edit kind, object count and the counts themselves; nothing here controls for that.", ""]
    return "\n".join(L)


def main():
    rebuild_inputs()
    items = {**existing_items(), **test_ext_items()}
    margins = load_margins()
    for name, m in margins.items():
        if set(m) != set(items):
            sys.exit(f"STOP: {name} has margins for {len(m)} edits, rebuilt {len(items)}; missing {len(set(m) - set(items))}")
    ids = list(margins["frozen"])
    ext = analyse(margins, items, [i for i in ids if items[i]["part"] == "test_ext"])
    bad = check_reproduction(ext)
    if bad:
        sys.exit("STOP: the protocol's 1,038-set numbers do not reproduce:\n" + "\n".join(bad))
    an = {"BANNER": BANNER, "label": "EXPLORATORY", "test_ext": ext, "all": analyse(margins, items, ids)}
    OUT.mkdir(parents=True, exist_ok=True)
    write_json_atomic(OUT / "analysis.json", an)
    (OUT / "summary.md").write_text(summary_md(an))
    print(summary_md(an))


if __name__ == "__main__":
    main()
