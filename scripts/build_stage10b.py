"""Stage 10b (DEV / PILOT ONLY, PROTOCOL.md "Stage 10b (dev): planted shortcut"), CPU: the tinted compare_shape pool, the arms' tinted examples, the paired
tinted dev evaluation items and their images. Reads no test file: dev scenes and the tint10b seed namespace only. Needs the Stage 6 dev data
(scripts/build_dev.py).

Writes data/dev/stage10b/ (git-ignored) and data/manifests/stage10b_manifest.json.
--check: compare with the committed manifest and change nothing tracked (--no-audit allowed only with --check; missing images are still rendered).
"""
import argparse
import importlib.util
import json
import sys

from siftvqa.audit import audit_scene
from siftvqa.config import ROOT, load_config, sha256_file
from siftvqa.devdata import dev_scenes, main_scene_hashes, make_question
from siftvqa.formats import write_json_atomic
from siftvqa.planted import (BANNER, NoTemplate, assign_tints, choose_template, d1_supply, select_shared, select_tinted, tint_scenes,
                             tinted_eval_rows)
from siftvqa.scene import render
from siftvqa.seeding import make_rng

_spec = importlib.util.spec_from_file_location("build_dev", ROOT / "scripts" / "build_dev.py")
bd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bd)

OUT = bd.DEV / "stage10b"
IMG = OUT / "images"
MANIFEST = ROOT / "data" / "manifests" / "stage10b_manifest.json"


def read_jsonl(p):
    return [json.loads(line) for line in open(p)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--no-audit", action="store_true")
    args = ap.parse_args()
    if args.no_audit and not args.check:
        sys.exit("--no-audit is only allowed with --check")
    cfg, dcfg, gcfg = (load_config(ROOT / "configs" / n) for n in ("stage10b.yaml", "dev.yaml", "generator.yaml"))
    scfg = load_config(ROOT / "configs" / "selection.yaml")
    s6 = json.loads(bd.MANIFEST.read_text())["files_sha256"]
    for name in ("pool_r95", "eval"):
        p = bd.DEV / f"{name}.jsonl"
        if not p.exists() or sha256_file(p) != s6[name]:
            sys.exit(f"{p} is missing or differs from the Stage 6 manifest: run scripts/build_dev.py --check first")
    try:                                             # the protocol's template-choice rule, applied to the recorded frozen accuracies
        chosen = choose_template(cfg["frozen_plain_by_template"], cfg["candidates"], *cfg["template_range"], cfg["template_target"])
    except NoTemplate as e:
        sys.exit(f"STOP (protocol): {e}")
    assert chosen == cfg["template"], f"the rule picks {chosen}, the config says {cfg['template']}"
    pool95, ev_rows = read_jsonl(bd.DEV / "pool_r95.jsonl"), read_jsonl(bd.DEV / "eval.jsonl")

    forbidden = main_scene_hashes(gcfg)
    pool_scenes, _ = dev_scenes(gcfg, dcfg["seed_namespace"], "pool", dcfg["n_pool_scenes"], forbidden)          # their hashes join `forbidden`
    ev_scenes, _ = dev_scenes(gcfg, dcfg["seed_namespace"], "eval", dcfg["n_eval_scenes"], forbidden)
    scenes = tint_scenes(gcfg, cfg["seed_namespace"], cfg["n_pool_questions"], forbidden)
    rows = [make_question(sc, chosen, gcfg, make_rng(cfg["seed_namespace"], "q", sc["scene_id"]), f"{sc['scene_id']}_{chosen}", []) for sc in scenes]
    pool = assign_tints([{k: r[k] for k in ("qid", "scene_id", "template", "params", "question", "answer", "n_objects")} for r in rows], cfg["aligned_rate"],
                        cfg["seed_namespace"])
    supply = d1_supply(pool, cfg)
    by_id = {r["qid"]: r for r in pool}
    ev_t = tinted_eval_rows(ev_rows, chosen)

    OUT.mkdir(parents=True, exist_ok=True)
    files = {"pool_tint": OUT / "pool_tint.jsonl", "eval_tint": OUT / "eval_tint.jsonl"}
    bd.write_jsonl(files["pool_tint"], pool)
    bd.write_jsonl(files["eval_tint"], ev_t)
    sel_report, wanted, shared_ids = {}, {}, set()
    for seed in cfg["seeds"]:
        sel = select_tinted(pool, seed, cfg, scfg["n_objects_buckets"])
        sel["shared"] = select_shared(pool95, seed, cfg)
        files[f"selection_seed{seed}"] = OUT / f"selection_seed{seed}.json"
        files[f"selection_seed{seed}"].write_text(json.dumps(sel))
        shared_ids.update(sel["shared"])
        sel_report[seed] = {a: {"n": len(ids), "d1": sum(by_id[i]["d"] for i in ids), "yes": sum(by_id[i]["answer"] == "yes" for i in ids)}
                            for a, ids in sel.items() if a != "shared"}
        wanted.update({i: by_id[i] for a, ids in sel.items() if a != "shared" for i in ids})

    IMG.mkdir(parents=True, exist_ok=True)
    sc_by_id = {s["scene_id"]: s for s in scenes + ev_scenes}
    bad, n_rendered = [], 0
    for r in sorted(wanted.values(), key=lambda r: r["qid"]):                      # tinted pool images: only the selected scenes
        sc, bg = sc_by_id[r["scene_id"]], tuple(cfg["tint_by_answer"][r["tint"]])
        img = render(sc, background=bg)
        if not (IMG / f"{r['scene_id']}.png").exists():
            img.save(IMG / f"{r['scene_id']}.png")
            n_rendered += 1
        if not args.no_audit:
            bad += audit_scene(img, sc, [r], background=bg)
    base_by_qid = {r["qid"]: r for r in ev_rows}
    for r in ev_t:                                                                  # both tints of every eval question
        sc, bg = sc_by_id[r["scene_id"]], tuple(cfg["tint_by_answer"][r["tint"]])
        img = render(sc, background=bg)
        if not (IMG / f"{r['qid']}.png").exists():
            img.save(IMG / f"{r['qid']}.png")
            n_rendered += 1
        if not args.no_audit:
            bad += audit_scene(img, sc, [base_by_qid[r["base_qid"]]], background=bg)
    # the shared untinted examples are drawn from the whole pool_r95, but build_dev renders only the scenes earlier stages selected (run 1 crashed on
    # 115 missing images): render the missing ones here, plain background, same file names as build_dev. Images only: no manifest hash involved.
    pool95_by_qid = {r["qid"]: r for r in pool95}
    pool_sc = {sc["scene_id"]: sc for sc in pool_scenes}
    need = sorted({pool95_by_qid[q]["scene_id"] for q in shared_ids} - {p.stem for p in (bd.DEV / "images").glob("*.png")}) if (bd.DEV / "images").exists() \
        else sorted({pool95_by_qid[q]["scene_id"] for q in shared_ids})
    q_by_scene = {}
    for q in shared_ids:
        q_by_scene.setdefault(pool95_by_qid[q]["scene_id"], []).append(pool95_by_qid[q])
    bad += bd.render_images([pool_sc[i] for i in need], q_by_scene, audit=not args.no_audit)
    if bad:
        sys.exit(f"label audit failed on {len(bad)} items, e.g. {bad[:3]}")

    manifest = {"stage": "10b-tint", "BANNER": BANNER, "stage6_manifest_sha256": sha256_file(bd.MANIFEST),
                "config_sha256": {n: sha256_file(ROOT / "configs" / f"{n}.yaml") for n in ("stage10b", "dev", "generator", "selection")},
                "files_sha256": {n: sha256_file(p) for n, p in sorted(files.items())},
                "counts": {"pool_questions": len(pool), "pool_d1": sum(r["d"] for r in pool), "d1_supply": supply, "tinted_eval_items": len(ev_t),
                           "selected_pool_images": len(wanted), "label_audit_mismatches": None if args.no_audit else 0}}
    if args.check:
        want = json.loads(MANIFEST.read_text())["files_sha256"]
        differ = [n for n, h in want.items() if manifest["files_sha256"].get(n) != h]
        print("hash match with committed Stage 10b manifest:", not differ)
        if differ:
            sys.exit(f"tinted data differs from the committed manifest: {differ}")
    else:
        write_json_atomic(MANIFEST, manifest)
    print(json.dumps({**manifest["counts"], "images_rendered_this_run": n_rendered, "shared_images_rendered": len(need), "selected": sel_report}), flush=True)


if __name__ == "__main__":
    main()
