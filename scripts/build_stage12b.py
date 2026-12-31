"""Stage 12B (PROTOCOL.md "Stage 12", amendment 2), CPU: the stage12b_eval scenes and, per seed, the training examples of the four arms from
stage12_pool. Every scene, original and edited, is distinct by hash from every earlier scene, including Stage 12 dev and test (only their
HASHES are re-derived from seeds; no test file is opened or written). Labels are audited from the pixels.

Writes data/stage12b/ (git-ignored) and data/manifests/stage12b_manifest.json. As in Stage 12A, a plain `--check` rebuilds from the hashes that
forced a redraw, so it re-derives nothing earlier and no test scene. A build (or `--check --full`) re-derives everything (about an hour).
Usage: python scripts/build_stage12b.py [--check [--full]] [--no-audit]"""
import argparse
import hashlib
import importlib.util
import json
import sys
import time
from collections import Counter

from PIL import Image

from siftvqa import stage12bdata as b12
from siftvqa import stage12data as s12
from siftvqa.audit import audit_scene, objects_from_pixels
from siftvqa.config import ROOT, load_config, sha256_file
from siftvqa.eval_shortcuts import load_eval_shortcuts
from siftvqa.formats import write_json_atomic
from siftvqa.scene import render
from siftvqa.shortcuts import load_shortcuts

OUT = ROOT / "data" / "stage12b"
IMG = OUT / "images"
MANIFEST = ROOT / "data" / "manifests" / "stage12b_manifest.json"
MANIFEST_12A = ROOT / "data" / "manifests" / "stage12a_manifest.json"


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def stage12a_hashes(gcfg, what_if, earlier):
    """The content hashes of every original and edited scene of stage12_dev and stage12_test. The scenes are rebuilt in memory, checked against
    the committed manifest's file hashes, reduced to their scene hashes and dropped."""
    a = _script("build_stage12a")
    cfg = load_config(ROOT / "configs" / "stage12a.yaml")
    want = json.loads(MANIFEST_12A.read_text())["files_sha256"]
    forbidden, out = set(earlier), {}
    for split in ("dev", "test"):
        scenes, _rows, _edits, edited = s12.build_split(split, cfg, gcfg, what_if, forbidden)
        text = "".join(json.dumps(r) + "\n" for r in [*scenes, *edited])
        if hashlib.sha256(text.encode()).hexdigest() != want[f"scenes_{split}"]:
            sys.exit(f"STOP: the re-derived stage12_{split} scenes differ from the Stage 12A manifest")
        out[f"stage12_{split}"] = a.hashes_of([*scenes, *edited])
    return out


def audit_examples(rows, images, scenes):
    """Every label re-derived from the pixels. w_fewer is recomputed here from the two pixel counts."""
    by_scene = {}
    for r in rows:
        by_scene.setdefault(r["scene_id"], []).append(r)
    bad = []
    for sid, mine in by_scene.items():
        bad += audit_scene(images[sid], scenes[sid], [r for r in mine if r.get("kind") != "w_fewer"])
        fewer = [r for r in mine if r.get("kind") == "w_fewer"]
        if fewer:
            objs = objects_from_pixels(images[sid])[0]
            p = fewer[0]["params"]
            if "color_a" in p:
                a, b = (sum(o["color"] == p[k] for o in objs) for k in ("color_a", "color_b"))
            else:
                a = sum(o["color"] == p["color"] and o["shape"] == p["shape_a"] for o in objs)
                b = sum(o["shape"] == p["shape_b"] for o in objs)
            bad += [f"{r['qid']}: stored {r['answer']!r} vs pixel counts {a}, {b}" for r in fewer if r["answer"] != ("yes" if a < b else "no")]
    return bad


def composition(rows):
    """One arm's 400 rows: the comparison examples by case, sub, answer, flags and pairs; the shared base by template and answer."""
    cmp_rows = [r for r in rows if r["template"] == "compare_cs"]
    tally = lambda rs, key: dict(sorted(Counter(key(r) for r in rs).items()))
    return {"n": len(rows), "compare": len(cmp_rows), "answers": tally(cmp_rows, lambda r: r["answer"]),
            "case_sub": tally(cmp_rows, lambda r: f"{r['case']}:{r['sub']}"),
            "c2_by_case": tally(cmp_rows, lambda r: f"{r['case']}:c2={r['c2']}"),
            "flags": tally(cmp_rows, lambda r: f"{r['case']}:drop_color={int(r['flag_drop_color'])},drop_shape={int(r['flag_drop_shape'])}"),
            "n_objects": tally(cmp_rows, lambda r: r["n_objects"]),
            "pairs": tally([r for r in cmp_rows if "pair" in r], lambda r: f"{r['pair_kind']}:{r['case']}"),
            "shared": tally([r for r in rows if r["template"] != "compare_cs"], lambda r: f"{r['template']}:{r['answer']}")}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--no-audit", action="store_true")
    ap.add_argument("--full", action="store_true", help="with --check: re-derive every earlier scene too")
    args = ap.parse_args()
    if args.no_audit and not args.check:
        sys.exit("--no-audit is only allowed with --check")
    t0 = time.time()
    log = lambda s: print(f"{s} ({time.time() - t0:.0f} s)", flush=True)
    cfg, gcfg = (load_config(ROOT / "configs" / n) for n in ("stage12b.yaml", "generator.yaml"))
    what_if = load_eval_shortcuts(ROOT / "configs" / "eval_shortcuts.yaml")
    shortcuts = load_shortcuts(ROOT / "configs" / "shortcuts.yaml")
    want = json.loads(MANIFEST.read_text()) if args.check else None
    sources = None
    if args.check and not args.full:
        hashes = b12.Hashes(want["redrawn_against_earlier"], want["redrawn_against_earlier"])
    else:
        sources = _script("build_stage12a").earlier_scenes(gcfg)
        earlier = set().union(*sources.values())
        log(f"earlier scenes: {len(earlier)} hashes")
        sources.update(stage12a_hashes(gcfg, what_if, json.loads(MANIFEST_12A.read_text())["redrawn_against_earlier"]))
        earlier = set().union(*sources.values())
        log(f"with stage12 dev and test: {len(earlier)} hashes")
        hashes = b12.Hashes(earlier, earlier)

    IMG.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (gcfg["image_size"], gcfg["image_size"]), tuple(cfg["blank_rgb"])).save(IMG / "blank.png")
    files, comps, bad = {}, {}, []

    def dump(name, rows):
        files[name] = OUT / f"{name}.jsonl"
        files[name].write_text("".join(json.dumps(r) + "\n" for r in rows))

    def draw(scenes, rows):
        images = {sid: render(sc) for sid, sc in scenes.items()}
        for sid, img in images.items():
            img.save(IMG / f"{sid}.png")
        if not args.no_audit:
            bad.extend(audit_examples(rows, images, scenes))

    scenes, rows, edits = b12.build_eval(cfg, gcfg, what_if, hashes, log)
    params = {r["scene_id"]: r["params"] for r in rows if r["kind"] == "w_more"}
    edited_rows = [{"qid": e[n]["scene_id"], "scene_id": e[n]["scene_id"], "template": e["set"], "params": params[e["scene_id"]],
                    "answer": e[n]["answer"]} for e in edits for n in ("relevant", "irrelevant")]
    draw(scenes, rows + edited_rows)
    dump("eval_questions", rows)
    dump("eval_edits", edits)
    dump("eval_scenes", list(scenes.values()))
    for seed in cfg["seeds"]:
        arms, scenes = b12.build_seed(seed, cfg, gcfg, what_if, shortcuts, hashes, log)
        draw(scenes, list({r["qid"]: r for rs in arms.values() for r in rs}.values()))
        dump(f"scenes_seed{seed}", list(scenes.values()))
        for arm, rs in arms.items():
            dump(f"train_seed{seed}_{arm}", rs)
        comps[str(seed)] = {arm: composition(rs) for arm, rs in arms.items()}
        log(f"seed {seed} done")
    if bad:
        sys.exit(f"label audit failed on {len(bad)} items, e.g. {bad[:3]}")

    ev = [r for r in rows if r["kind"] == "w_more"]
    eval_counts = {f"{t}:{c}:{s}": n for (t, c, s), n in sorted(Counter((r["set"], r["case"], str(r["sub"])) for r in ev).items())}
    eval_flags = {f"{c}:drop_color={int(a)},drop_shape={int(b)}": n for (c, a, b), n in
                  sorted(Counter((r["case"], r["flag_drop_color"], r["flag_drop_shape"]) for r in ev if r["set"] == "compare_cs").items())}
    manifest = {"stage": "12b", "BANNER": b12.BANNER,
                "earlier_scene_hashes_by_source": {k: len(v) for k, v in sorted((sources or {}).items())},
                "redrawn_against_earlier": sorted(hashes.redrawn),
                "config_sha256": {n: sha256_file(ROOT / "configs" / f"{n}.yaml") for n in ("generator", "eval_shortcuts", "shortcuts")},
                "files_sha256": {n: sha256_file(p) for n, p in sorted(files.items())},
                "eval_counts": eval_counts, "eval_flags": eval_flags, "compositions": comps,
                "label_audit_mismatches": None if args.no_audit else 0}
    if args.check:
        differ = [n for n, h in want["files_sha256"].items() if manifest["files_sha256"].get(n) != h]
        print("hash match with committed Stage 12B manifest:", not differ)
        if differ:
            sys.exit(f"Stage 12B data differs from the committed manifest: {differ}")
    else:
        write_json_atomic(MANIFEST, manifest)
    log("done")


if __name__ == "__main__":
    main()
