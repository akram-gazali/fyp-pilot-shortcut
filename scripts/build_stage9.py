"""PROTOCOL v6 (CPU): the training selections of the three arms for the fresh seeds 21-36 from the biased dev pool and the stored frozen-model
pool scores, and the images of the selected training scenes. Needs the Stage 6 dev data (scripts/build_dev.py). Reads no test file, scores nothing.
Writes data/dev/stage9/selection_seed*.json, data/manifests/stage9_manifest.json and reports/stage9/selection_report.json.
--check compares with the committed manifest (--no-audit allowed only with --check). A supply shortfall stops with an error."""
import argparse
import importlib.util
import json
import sys

from siftvqa.config import ROOT, load_config, sha256_file
from siftvqa.devdata import dev_scenes, main_scene_hashes
from siftvqa.formats import write_json_atomic
from siftvqa.registry import SelectionContext, load_scores, select
from siftvqa.splits import template_signature


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


bd = _load("build_dev", "scripts/build_dev.py")
b8 = _load("build_stage8", "scripts/build_stage8.py")
OUT = bd.DEV / "stage9"
MANIFEST = ROOT / "data" / "manifests" / "stage9_manifest.json"
REPORT = ROOT / "reports" / "stage9"
SCORES = ROOT / "reports" / "stage8" / "pool_scores.npz"
BANNER = "PROTOCOL v6 training selections (dev pool), nothing scored"


def selections(cfg, scfg, pool, scores):
    by_id = {r["qid"]: r for r in pool}
    held = template_signature(cfg["held_out_template"])
    out = {}
    for seed in cfg["seeds"]:
        ctx = SelectionContext(pool, scfg, seed, scores)               # raises on a SIFT shortfall
        sel = {arm: select(arm, ctx)[0] for arm in cfg["arms"]}
        for arm, ids in sel.items():
            assert len(ids) == scfg["budget"] == len(set(ids)), f"{arm} seed {seed}: budget or duplicates"
            assert not any(by_id[i]["signature"] == held for i in ids), f"{arm} seed {seed}: held-out combination in the training set"
        out[seed] = sel
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--no-audit", action="store_true")
    args = ap.parse_args()
    if args.no_audit and not args.check:
        sys.exit("--no-audit is only allowed with --check")
    cfg, dcfg = load_config(ROOT / "configs" / "stage9.yaml"), load_config(ROOT / "configs" / "dev.yaml")
    gcfg, scfg = load_config(ROOT / "configs" / "generator.yaml"), load_config(ROOT / "configs" / "selection.yaml")
    tag = bd.tag(cfg["study_rate"])
    p = bd.DEV / f"pool_{tag}.jsonl"
    if not p.exists() or sha256_file(p) != json.loads(bd.MANIFEST.read_text())["files_sha256"][f"pool_{tag}"]:
        sys.exit(f"{p} is missing or differs from the Stage 6 manifest: run scripts/build_dev.py --check first")
    pool = [json.loads(line) for line in open(p)]
    by_id = {r["qid"]: r for r in pool}
    sel_by_seed = selections(cfg, scfg, pool, load_scores(SCORES))
    OUT.mkdir(parents=True, exist_ok=True)
    files = {}
    for seed, sel in sel_by_seed.items():
        path = OUT / f"selection_seed{seed}.json"
        path.write_text(json.dumps(sel))
        files[f"selection_seed{seed}"] = path

    wanted = {i: by_id[i] for sel in sel_by_seed.values() for ids in sel.values() for i in ids}
    scenes, _ = dev_scenes(gcfg, dcfg["seed_namespace"], "pool", dcfg["n_pool_scenes"], main_scene_hashes(gcfg))
    q_by_scene = {}
    for r in wanted.values():
        q_by_scene.setdefault(r["scene_id"], []).append(r)
    bad = bd.render_images([s for s in scenes if s["scene_id"] in q_by_scene], q_by_scene, audit=not args.no_audit)
    if bad:
        sys.exit(f"label audit failed on {len(bad)} items, e.g. {bad[:3]}")

    manifest = {"stage": "v6-selections", "BANNER": BANNER, "pool_scores_sha256": sha256_file(SCORES),
                "config_sha256": {n: sha256_file(ROOT / "configs" / f"{n}.yaml") for n in ("stage9", "selection")},
                "files_sha256": {n: sha256_file(f) for n, f in sorted(files.items())},
                "counts": {"arms": len(cfg["arms"]), "seeds": len(cfg["seeds"]), "selected_questions": len(wanted), "training_scenes": len(q_by_scene),
                           "label_audit_mismatches": None if args.no_audit else 0}}
    if args.check:
        want = json.loads(MANIFEST.read_text())
        differ = [n for n, h in want["files_sha256"].items() if manifest["files_sha256"].get(n) != h]
        if want["pool_scores_sha256"] != manifest["pool_scores_sha256"]:
            differ.append("pool_scores")
        print("hash match with committed Stage 9 manifest:", not differ)
        if differ:
            sys.exit(f"selections differ from the committed manifest: {differ}")
    else:
        REPORT.mkdir(parents=True, exist_ok=True)
        write_json_atomic(MANIFEST, manifest)
        write_json_atomic(REPORT / "selection_report.json", {"BANNER": BANNER, "arms": b8.arm_report(sel_by_seed, by_id, cfg["primary_arm"])})
    print(json.dumps(manifest["counts"]), flush=True)


if __name__ == "__main__":
    main()
