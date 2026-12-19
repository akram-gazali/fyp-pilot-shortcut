"""Stage 11a (DEV / PILOT ONLY, PROTOCOL.md "Stage 11a (dev): headroom pilot"), CPU: new dev scenes in the seed namespace cov11a, the candidate question
pool of the three compositional splits, the random and oracle training selections of every split and seed, the evaluation items, and the images of
every selected scene (plus one blank image). Reads no test file: dev and main scenes are regenerated from their seeds only to rule out duplicates.

Writes data/dev/stage11a/ (git-ignored) and data/manifests/stage11a_manifest.json. Images are never committed and are not part of any hash.
--check: compare with the committed manifest and change nothing tracked (--no-audit allowed only with --check; missing images are still rendered).
"""
import argparse
import json
import sys

from PIL import Image

from siftvqa import compsplit as cs
from siftvqa.audit import audit_scene
from siftvqa.config import ROOT, load_config, sha256_file
from siftvqa.devdata import dev_scenes, main_scene_hashes
from siftvqa.formats import write_json_atomic
from siftvqa.scene import BACKGROUND, render

OUT = ROOT / "data" / "dev" / "stage11a"
IMG = OUT / "images"
MANIFEST = ROOT / "data" / "manifests" / "stage11a_manifest.json"


def write_jsonl(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--no-audit", action="store_true")
    args = ap.parse_args()
    if args.no_audit and not args.check:
        sys.exit("--no-audit is only allowed with --check")
    cfg, gcfg, dcfg = (load_config(ROOT / "configs" / n) for n in ("stage11a.yaml", "generator.yaml", "dev.yaml"))

    forbidden = main_scene_hashes(gcfg)
    dev_scenes(gcfg, dcfg["seed_namespace"], "pool", dcfg["n_pool_scenes"], forbidden)          # their hashes join `forbidden`
    dev_scenes(gcfg, dcfg["seed_namespace"], "eval", dcfg["n_eval_scenes"], forbidden)
    pool_scenes = cs.cov_scenes(gcfg, cfg["seed_namespace"], "pool", cfg["n_pool_scenes"], forbidden)
    eval_scenes = cs.cov_scenes(gcfg, cfg["seed_namespace"], "eval", cfg["n_eval_scenes"], forbidden)
    pool, evals = cs.question_rows(pool_scenes, "pool", cfg, gcfg), cs.question_rows(eval_scenes, "eval", cfg, gcfg)
    by_qid = {r["qid"]: r for r in pool + evals}

    OUT.mkdir(parents=True, exist_ok=True)
    files = {"pool": OUT / "pool.jsonl", "eval_pool": OUT / "eval_pool.jsonl"}
    write_jsonl(files["pool"], pool)
    write_jsonl(files["eval_pool"], evals)
    eval_sel, report = {}, {"supply_min_multiple": {}, "coverage": {}}
    for split in cfg["splits"]:
        e = cs.select_eval(evals, split, cfg)
        eval_sel[split] = {side: [r["qid"] for r in rows] for side, rows in e.items()}
    files["eval_items"] = OUT / "eval_items.json"
    files["eval_items"].write_text(json.dumps(eval_sel))
    used = {q for sp in eval_sel.values() for ids in sp.values() for q in ids}
    for split in cfg["splits"]:
        for seed in cfg["seeds"]:
            sel = {arm: cs.select_training(pool, split, arm, seed, cfg) for arm in cfg["arms"]}
            files[f"selection_{split}_seed{seed}"] = OUT / f"selection_{split}_seed{seed}.json"
            files[f"selection_{split}_seed{seed}"].write_text(json.dumps(sel))
            report["coverage"][f"{split}_seed{seed}"] = cs.coverage([by_qid[q] for q in sel["random"]], split, cfg)
            used |= {q for ids in sel.values() for q in ids}
        for arm in cfg["arms"]:
            for g, n in cs.train_spec(split, arm, cfg):
                sup, _, _ = cs.supply([r for r in pool if r["group"] == g], n)
                report["supply_min_multiple"][f"{split}_{arm}_{g}"] = min(sup.values())

    IMG.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (gcfg["image_size"], gcfg["image_size"]), BACKGROUND).save(IMG / "blank.png")
    sc_by_id = {s["scene_id"]: s for s in pool_scenes + eval_scenes}
    qs_by_scene = {}
    for q in sorted(used):
        qs_by_scene.setdefault(by_qid[q]["scene_id"], []).append(by_qid[q])
    bad, n_rendered = [], 0
    for sid in sorted(qs_by_scene):
        img = render(sc_by_id[sid])
        if not (IMG / f"{sid}.png").exists():
            img.save(IMG / f"{sid}.png")
            n_rendered += 1
        if not args.no_audit:
            bad += audit_scene(img, sc_by_id[sid], qs_by_scene[sid])
    if bad:
        sys.exit(f"label audit failed on {len(bad)} items, e.g. {bad[:3]}")

    manifest = {"stage": "11a-headroom", "BANNER": cs.BANNER,
                "config_sha256": {n: sha256_file(ROOT / "configs" / f"{n}.yaml") for n in ("stage11a", "dev", "generator")},
                "files_sha256": {n: sha256_file(p) for n, p in sorted(files.items())},
                "counts": {"pool_scenes": len(pool_scenes), "eval_scenes": len(eval_scenes), "pool_questions": len(pool), "eval_pool_questions": len(evals),
                           "scenes_with_images": len(qs_by_scene), "label_audit_mismatches": None if args.no_audit else 0, **report}}
    if args.check:
        want = json.loads(MANIFEST.read_text())["files_sha256"]
        differ = [n for n, h in want.items() if manifest["files_sha256"].get(n) != h]
        print("hash match with committed Stage 11a manifest:", not differ)
        if differ:
            sys.exit(f"Stage 11a data differs from the committed manifest: {differ}")
    else:
        write_json_atomic(MANIFEST, manifest)
    print(json.dumps({**manifest["counts"], "images_rendered_this_run": n_rendered}), flush=True)


if __name__ == "__main__":
    main()
