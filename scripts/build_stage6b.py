"""Stage 6b (DEV / PILOT ONLY), CPU: selections for the dose sweep, their training images and the label report.
Needs the Stage 6 dev data (scripts/build_dev.py). Reads no test file.

Writes data/dev/stage6b/ (git-ignored), data/manifests/stage6b_manifest.json and reports/stage6b/labels.{json,md}.
--check: compare with the committed manifest and change nothing tracked (--no-audit allowed only with --check).
"""
import argparse
import importlib.util
import json
import sys

from siftvqa.config import ROOT, load_config, sha256_file
from siftvqa.devdata import dev_scenes, main_scene_hashes
from siftvqa.formats import write_json_atomic
from siftvqa.labels import label_md, label_report
from siftvqa.selectors import run_all_arms, select_dose

_spec = importlib.util.spec_from_file_location("build_dev", ROOT / "scripts" / "build_dev.py")
bd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bd)

OUT = bd.DEV / "stage6b"
MANIFEST = ROOT / "data" / "manifests" / "stage6b_manifest.json"
REPORT = ROOT / "reports" / "stage6b"


def read_jsonl(p):
    return [json.loads(line) for line in open(p)]


def dose_selections(pool, scfg, cfg, seed):
    """-> ({arm: qids}, {arm: info}) for one seed; matched_random and shortcut_aware are the unchanged Stage 6 selectors."""
    arms, _quota, _plan = run_all_arms(pool, scfg, seed)
    sa_ids, sa_info = arms["shortcut_aware"]
    if sa_info["shortfalls"]:
        raise SystemExit(f"shortcut-aware shortfall at seed {seed}: {sa_info}")
    sel, info = {}, {}
    for arm in cfg["arms"]:
        if arm in arms:
            sel[arm], info[arm] = arms[arm]
        else:
            sel[arm], info[arm] = select_dose(pool, sa_ids, cfg["doses"][arm], seed, scfg["n_objects_buckets"])
    return sel, info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--no-audit", action="store_true")
    args = ap.parse_args()
    if args.no_audit and not args.check:
        sys.exit("--no-audit is only allowed with --check")
    cfg, dcfg = load_config(ROOT / "configs" / "stage6b.yaml"), load_config(ROOT / "configs" / "dev.yaml")
    gcfg, scfg = load_config(ROOT / "configs" / "generator.yaml"), load_config(ROOT / "configs" / "selection.yaml")
    s6 = json.loads(bd.MANIFEST.read_text())["files_sha256"]
    tag = bd.tag(cfg["study_rate"])
    for name in (f"pool_{tag}", "eval", "eval_edits", "pool_r90"):
        p = bd.DEV / f"{name}.jsonl"
        if not p.exists() or sha256_file(p) != s6[name]:
            sys.exit(f"{p} is missing or differs from the Stage 6 manifest: run scripts/build_dev.py --check first")
    pools = {k: read_jsonl(bd.DEV / f"pool_{k}.jsonl") for k in ("r90", "r95")}
    pool = pools[tag]
    by_id = {r["qid"]: r for r in pool}

    OUT.mkdir(parents=True, exist_ok=True)
    files, sel_by_seed, info_by_seed, wanted = {}, {}, {}, {}
    for seed in cfg["seeds"]:
        sel, info = dose_selections(pool, scfg, cfg, seed)
        old = bd.DEV / f"selection_{tag}_seed{seed}.json"
        if seed in dcfg["seeds"]:                            # same seeds as Stage 6 must give the same two arms
            prev = json.loads(old.read_text())
            for arm in ("matched_random", "shortcut_aware"):
                assert prev[arm] == sel[arm], f"{arm} seed {seed} differs from Stage 6"
        path = OUT / f"selection_seed{seed}.json"
        path.write_text(json.dumps(sel))
        files[f"selection_seed{seed}"] = path
        sel_by_seed[seed], info_by_seed[seed] = sel, info
        wanted.update({i: by_id[i] for ids in sel.values() for i in ids})

    forbidden = main_scene_hashes(gcfg)
    scenes, _ = dev_scenes(gcfg, dcfg["seed_namespace"], "pool", dcfg["n_pool_scenes"], forbidden)
    q_by_scene = {}
    for r in wanted.values():
        q_by_scene.setdefault(r["scene_id"], []).append(r)
    bad = bd.render_images([s for s in scenes if s["scene_id"] in q_by_scene], q_by_scene, audit=not args.no_audit)
    if bad:
        raise SystemExit(f"label audit failed on {len(bad)} items, e.g. {bad[:3]}")

    manifest = {"stage": "6b-dev", "BANNER": bd.BANNER, "stage6_manifest_sha256": sha256_file(bd.MANIFEST),
                "config_sha256": {n: sha256_file(ROOT / "configs" / f"{n}.yaml") for n in ("stage6b", "selection")},
                "files_sha256": {n: sha256_file(p) for n, p in sorted(files.items())},
                "counts": {"selected_questions": len(wanted), "training_scenes": len(q_by_scene),
                           "label_audit_mismatches": None if args.no_audit else 0}}
    if args.check:
        want = json.loads(MANIFEST.read_text())["files_sha256"]
        differ = [n for n, h in want.items() if manifest["files_sha256"].get(n) != h]
        print("hash match with committed Stage 6b manifest:", not differ)
        if differ:
            sys.exit(f"selections differ from the committed manifest: {differ}")
    else:
        sets = []
        for rate in ("r90", "r95"):
            ids_pool = {r["qid"]: r for r in pools[rate]}
            for seed in dcfg["seeds"]:
                sel = json.loads((bd.DEV / f"selection_{rate}_seed{seed}.json").read_text())
                sets += [{"group": f"stage6-{rate}", "pool": f"pool_{rate}", "seed": seed, "arm": a, "rows": [ids_pool[i] for i in ids]}
                         for a, ids in sel.items()]
        for seed, sel in sel_by_seed.items():
            sets += [{"group": "stage6b", "pool": f"pool_{tag}", "seed": seed, "arm": a, "rows": [by_id[i] for i in ids]}
                     for a, ids in sel.items()]
        refs = {"pool_r90": pools["r90"], "pool_r95": pools["r95"], "eval": read_jsonl(bd.DEV / "eval.jsonl")}
        rep = {"BANNER": bd.BANNER, "selection_info": info_by_seed, **label_report(sets, refs, scfg["n_objects_buckets"])}
        write_json_atomic(REPORT / "labels.json", rep)
        (REPORT / "labels.md").write_text(label_md(rep, bd.BANNER))
        write_json_atomic(MANIFEST, manifest)
    print(json.dumps(manifest["counts"]), flush=True)


if __name__ == "__main__":
    main()
