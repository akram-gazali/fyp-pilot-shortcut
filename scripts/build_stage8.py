"""Stage 8b (DEV / PILOT ONLY, PROTOCOL.md version 5), CPU: the training selections of all arms for all seeds from the biased dev pool and the
frozen-model pool scores of Stage 8a, the supply check, the d=1 rate per arm (overall and per template) and the overlap of every arm with
sift_d030's selection, and the images of the selected training scenes. Needs the Stage 6 dev data (scripts/build_dev.py) and
reports/stage8/pool_scores.npz. Reads no test file and scores nothing.

Writes data/dev/stage8/selection_seed*.json (git-ignored), data/manifests/stage8_manifest.json and reports/stage8/selection_report.{json,md}.
--check compares with the committed manifest and changes nothing tracked (--no-audit allowed only with --check).
A supply shortfall (SIFT cannot fill its quota) or a mismatch with the Stage 6b selections stops with an error.
"""
import argparse
import importlib.util
import json
import sys
from statistics import mean

from siftvqa.config import ROOT, load_config, sha256_file
from siftvqa.devdata import d1_report, dev_scenes, main_scene_hashes
from siftvqa.formats import write_json_atomic
from siftvqa.registry import REGISTRY, SelectionContext, load_scores, select
from siftvqa.splits import template_signature


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


bd = _load("build_dev", "scripts/build_dev.py")
OUT = bd.DEV / "stage8"
MANIFEST = ROOT / "data" / "manifests" / "stage8_manifest.json"
REPORT = ROOT / "reports" / "stage8"
SCORES = REPORT / "pool_scores.npz"
BANNER = "DEV / PILOT ONLY - NOT RESULTS (Stage 8b training selections, nothing scored; PROTOCOL.md version 5 draft)"
STAGE6B_NAMES = {"matched_random": "matched_random", "sift_d030": "sa_d030", "sift_d100": "shortcut_aware"}   # arms repeated from Stage 6b/6c


def overlap_with(ref_ids, ids, by_id):
    """Share of the arm's examples that are also in the reference set (all examples, and the d=1 examples of the arm)."""
    ref, mine = set(ref_ids), set(ids)
    d1 = [i for i in ids if by_id[i]["d"]]
    by_t = {}
    for t in sorted({by_id[i]["template"] for i in ids}):
        ti = [i for i in ids if by_id[i]["template"] == t]
        by_t[t] = round(sum(i in ref for i in ti) / len(ti), 4)
    return {"identical_share_of_all": round(len(mine & ref) / len(mine), 4), "identical_share_by_template": by_t,
            "d1_in_arm": len(d1), "d1_also_in_reference": sum(i in ref for i in d1),
            "identical_share_of_arm_d1": round(sum(i in ref for i in d1) / len(d1), 4) if d1 else None}


def arm_report(sel_by_seed, by_id, ref_arm):
    """Per arm: d=1 rate overall / per template (mean over seeds, and per seed) and the overlap with `ref_arm` of the same seed."""
    out = {}
    for arm in next(iter(sel_by_seed.values())):
        per_seed = {s: d1_report([by_id[i] for i in sel[arm]]) for s, sel in sel_by_seed.items()}
        tmpl = sorted({t for r in per_seed.values() for t in r["by_template"]})
        ov = {s: overlap_with(sel[ref_arm], sel[arm], by_id) for s, sel in sel_by_seed.items()}
        out[arm] = {"d1_pct_all_per_seed": {s: r["all"]["d1_pct"] for s, r in per_seed.items()},
                    "d1_pct_all_mean": round(mean(r["all"]["d1_pct"] for r in per_seed.values()), 2),
                    "d1_pct_shortcut_applicable_mean": round(mean(r["shortcut_applicable"]["d1_pct"] for r in per_seed.values()), 2),
                    "d1_pct_by_template_mean": {t: round(mean(r["by_template"][t]["d1_pct"] for r in per_seed.values() if t in r["by_template"]), 2) for t in tmpl},
                    "d1_n_by_template_mean": {t: round(mean(r["by_template"][t]["d1"] for r in per_seed.values() if t in r["by_template"]), 1) for t in tmpl},
                    "overlap_with_" + ref_arm: {"per_seed": ov,
                                               "identical_share_of_all_mean": round(mean(v["identical_share_of_all"] for v in ov.values()), 4),
                                               "identical_share_by_template_mean": {t: round(mean(v["identical_share_by_template"][t] for v in ov.values() if t in v["identical_share_by_template"]), 4)
                                                                                    for t in sorted({t for v in ov.values() for t in v["identical_share_by_template"]})},
                                               "identical_share_of_arm_d1_mean": (None if any(v["identical_share_of_arm_d1"] is None for v in ov.values())
                                                                                  else round(mean(v["identical_share_of_arm_d1"] for v in ov.values()), 4))}}
    return out


def report_md(rep, ref_arm):
    L = ["# Stage 8b: training selections (nothing scored)", "", f"**{rep['BANNER']}**", "",
         f"Arms x seeds from `pool_r95` and the frozen-model pool scores (sha256 `{rep['pool_scores_sha256'][:16]}...`). Budget {rep['budget']} per set.", "",
         "## Realised d=1 rate (share of the 400 training examples with d=1, mean over seeds) and overlap with " + ref_arm, "",
         "| arm | d=1 % all | d=1 % count_cs | d=1 % exists_cs | d=1 count_cs (n) | d=1 exists_cs (n) | identical to " + ref_arm + " (share of all) | identical, count_cs | identical, exists_cs | identical, compare_shape | arm's d=1 examples also in " + ref_arm + " |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for arm, a in rep["arms"].items():
        o = a["overlap_with_" + ref_arm]
        L.append(f"| {arm} | {a['d1_pct_all_mean']} | {a['d1_pct_by_template_mean'].get('count_cs')} | {a['d1_pct_by_template_mean'].get('exists_cs')} | "
                 f"{a['d1_n_by_template_mean'].get('count_cs')} | {a['d1_n_by_template_mean'].get('exists_cs')} | {o['identical_share_of_all_mean']} | "
                 f"{o['identical_share_by_template_mean'].get('count_cs')} | {o['identical_share_by_template_mean'].get('exists_cs')} | {o['identical_share_by_template_mean'].get('compare_shape')} | "
                 f"{o['identical_share_of_arm_d1_mean']} |")
    L += ["", f"Repeatability: seeds 0-4 of {sorted(STAGE6B_NAMES)} are identical to the committed Stage 6b/6c selections "
          f"({rep['repeats_stage6b']}), asserted by the build.", "", "## d=1 supply", "", "```", json.dumps(rep["supply"], indent=1), "```", ""]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--no-audit", action="store_true")
    args = ap.parse_args()
    if args.no_audit and not args.check:
        sys.exit("--no-audit is only allowed with --check")
    cfg, dcfg = load_config(ROOT / "configs" / "stage8.yaml"), load_config(ROOT / "configs" / "dev.yaml")
    gcfg, scfg = load_config(ROOT / "configs" / "generator.yaml"), load_config(ROOT / "configs" / "selection.yaml")
    s6 = json.loads(bd.MANIFEST.read_text())["files_sha256"]
    tag = bd.tag(cfg["study_rate"])
    p = bd.DEV / f"pool_{tag}.jsonl"
    if not p.exists() or sha256_file(p) != s6[f"pool_{tag}"]:
        sys.exit(f"{p} is missing or differs from the Stage 6 manifest: run scripts/build_dev.py --check first")
    pool = [json.loads(line) for line in open(p)]
    by_id = {r["qid"]: r for r in pool}
    if not SCORES.exists():
        sys.exit(f"{SCORES} is missing: it is the committed output of the Stage 8a job")
    scores = load_scores(SCORES)
    held_sigs = {template_signature(t) for t in cfg["held_out_templates"]}

    OUT.mkdir(parents=True, exist_ok=True)
    files, sel_by_seed = {}, {}
    for seed in cfg["seeds"]:
        ctx = SelectionContext(pool, scfg, seed, scores)               # raises on a SIFT shortfall
        sel = {arm: select(arm, ctx)[0] for arm in cfg["arms"]}
        for arm, ids in sel.items():
            assert len(ids) == scfg["budget"] and len(set(ids)) == len(ids), f"{arm} seed {seed}: budget or duplicates"
            assert not any(by_id[i]["signature"] in held_sigs for i in ids), f"{arm} seed {seed}: held-out combination in the training set"
        old = bd.DEV / "stage6b" / f"selection_seed{seed}.json"
        if old.exists():                                                # repeatability: identical to the Stage 6b/6c training sets
            prev = json.loads(old.read_text())
            for arm, name in STAGE6B_NAMES.items():
                assert prev[name] == sel[arm], f"{arm} seed {seed} differs from the Stage 6b selection {name}"
        path = OUT / f"selection_seed{seed}.json"
        path.write_text(json.dumps(sel))
        files[f"selection_seed{seed}"] = path
        sel_by_seed[seed] = sel
    assert set(cfg["arms"]) <= set(REGISTRY)

    wanted = {i: by_id[i] for sel in sel_by_seed.values() for ids in sel.values() for i in ids}
    forbidden = main_scene_hashes(gcfg)
    scenes, _ = dev_scenes(gcfg, dcfg["seed_namespace"], "pool", dcfg["n_pool_scenes"], forbidden)
    q_by_scene = {}
    for r in wanted.values():
        q_by_scene.setdefault(r["scene_id"], []).append(r)
    bad = bd.render_images([s for s in scenes if s["scene_id"] in q_by_scene], q_by_scene, audit=not args.no_audit)
    if bad:
        raise SystemExit(f"label audit failed on {len(bad)} items, e.g. {bad[:3]}")

    ref = "sift_d030"
    rep = {"BANNER": BANNER, "budget": scfg["budget"], "pool_scores_sha256": sha256_file(SCORES), "arms": arm_report(sel_by_seed, by_id, ref),
           "repeats_stage6b": {a: f"= {n}" for a, n in STAGE6B_NAMES.items()}, "supply": {
               t: {"d1_available": sum(r["d"] for r in pool if r["template"] == t)} for t in ("count_cs", "exists_cs")}}
    manifest = {"stage": "8b-dev", "BANNER": BANNER, "stage6_manifest_sha256": sha256_file(bd.MANIFEST),
                "stage8a_manifest_sha256": sha256_file(ROOT / "data" / "manifests" / "stage8a_manifest.json"),
                "pool_scores_sha256": rep["pool_scores_sha256"], "config_sha256": {n: sha256_file(ROOT / "configs" / f"{n}.yaml") for n in ("stage8", "selection")},
                "files_sha256": {n: sha256_file(f) for n, f in sorted(files.items())},
                "counts": {"arms": len(cfg["arms"]), "seeds": len(cfg["seeds"]), "selected_questions": len(wanted), "training_scenes": len(q_by_scene),
                           "label_audit_mismatches": None if args.no_audit else 0}}
    if args.check:
        want = json.loads(MANIFEST.read_text())
        differ = [n for n, h in want["files_sha256"].items() if manifest["files_sha256"].get(n) != h]
        if want["pool_scores_sha256"] != manifest["pool_scores_sha256"]:
            differ.append("pool_scores")
        print("hash match with committed Stage 8b manifest:", not differ)
        if differ:
            sys.exit(f"selections differ from the committed manifest: {differ}")
    else:
        REPORT.mkdir(parents=True, exist_ok=True)
        write_json_atomic(MANIFEST, manifest)
        write_json_atomic(REPORT / "selection_report.json", rep)
        (REPORT / "selection_report.md").write_text(report_md(rep, ref))
    print(json.dumps(manifest["counts"]), flush=True)


if __name__ == "__main__":
    main()
