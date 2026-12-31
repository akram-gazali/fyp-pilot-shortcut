"""Stage 12A (PROTOCOL.md "Stage 12"), CPU: the case-targeted compare_cs scenes of stage12_dev and stage12_test (seed namespace stage12),
five wordings and two count questions per scene, one relevant and one irrelevant edit per test scene, the mid-grey blank image and the
200-scene count_then_answer subset. Every original and edited scene is distinct by hash from every earlier scene and from the other split;
labels are audited from the pixels.

Writes data/stage12a/ (git-ignored) and data/manifests/stage12a_manifest.json.

A build (and `--check --full`) re-derives every earlier scene, originals and edits (about 40 CPU minutes; needs data/test_edits/ from
scripts/build_edits.py). Earlier scenes only matter to the bytes when one of them forces a redraw, and the manifest records the hashes that did,
so a plain `--check` rebuilds the same files from those alone, in about 5 minutes and on a clean machine.
Usage: python scripts/build_stage12a.py [--check [--full]] [--no-audit]"""
import argparse
import importlib.util
import json
import sys
import time
from collections import Counter

from PIL import Image

from siftvqa import compsplit as cs
from siftvqa import dsl
from siftvqa import stage12data as s12
from siftvqa.audit import audit_scene, objects_from_pixels
from siftvqa.config import ROOT, load_config, sha256_file
from siftvqa.devdata import dev_scenes, eval_set, held_out_eval, main_scene_hashes
from siftvqa.edits import make_paired_edits
from siftvqa.eval_shortcuts import load_eval_shortcuts
from siftvqa.formats import write_json_atomic
from siftvqa.leakage import scene_hash
from siftvqa.planted import tint_scenes
from siftvqa.scene import render, sample_scene
from siftvqa.seeding import make_rng
from siftvqa.shortcuts import load_shortcuts

OUT = ROOT / "data" / "stage12a"
IMG = OUT / "images"
MANIFEST = ROOT / "data" / "manifests" / "stage12a_manifest.json"
TEST_EDITS = ROOT / "data" / "test_edits"
TUNING_SEEDS, TUNING_SCENES = (1000, 2000), 1500          # scripts/tune_generator.py: its defaults and the seeds named in generator.yaml


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def existing_test_edits():
    """The edited scenes of the 500 existing test scenes, as build_edits.py wrote them (checked against its committed manifest)."""
    listing = ROOT / "data" / "splits" / "test_edits.jsonl"
    want = json.loads((ROOT / "data" / "manifests" / "stage3_edits_manifest.json").read_text())["test_edits_sha256"]
    if not listing.exists() or sha256_file(listing) != want:
        sys.exit(f"STOP: {listing} is missing or differs from the Stage 3 manifest; run the Stage 1-3 builders (or the job's `prepare`)")
    out = []
    for line in open(listing):
        r = json.loads(line)
        for name in ("relevant", "irrelevant"):
            sc = json.loads((TEST_EDITS / f"{r[f'{name}_scene']}.json").read_text())
            if sc["edit"] != r[f"{name}_edit"]:
                sys.exit(f"STOP: {sc['scene_id']} on disk is not the edit listed in test_edits.jsonl")
            out.append(sc)
    return out


def earlier_scenes(gcfg):
    """{namespace: set of content hashes} of every original and edited scene any earlier stage made. Each namespace is rebuilt the way its
    builder built it (the same `forbidden` set at that point), from seeds."""
    dcfg, x1, x2, c11, c10, c6c = (load_config(ROOT / "configs" / f"{n}.yaml")
                                   for n in ("dev", "test_ext", "test_ext2", "stage11a", "stage10b", "stage6c"))
    shortcuts = load_shortcuts(ROOT / "configs" / "shortcuts.yaml")
    what_if = load_eval_shortcuts(ROOT / "configs" / "eval_shortcuts.yaml")
    ext1, ext2 = _script("build_test_ext"), _script("build_test_ext2")
    hashes = lambda scenes: {scene_hash(s) for s in scenes}
    out = {"main": main_scene_hashes(gcfg)}
    out["tuning"] = {scene_hash(sample_scene(gcfg, make_rng(seed, "scene", i), f"s{i}")) for seed in TUNING_SEEDS for i in range(TUNING_SCENES)}

    base = set(out["main"])
    pool_scenes, _ = dev_scenes(gcfg, dcfg["seed_namespace"], "pool", dcfg["n_pool_scenes"], base)
    eval_scenes, _ = dev_scenes(gcfg, dcfg["seed_namespace"], "eval", dcfg["n_eval_scenes"], base)
    out["dev_pool"], out["dev_eval"] = hashes(pool_scenes), hashes(eval_scenes)
    out["dev_eval_edits"] = hashes(eval_set(eval_scenes, dcfg, gcfg, shortcuts)[2])
    cx_shortcuts = load_eval_shortcuts(ROOT / "configs" / "eval_shortcuts.yaml")
    out["dev_cx_edits"] = hashes(held_out_eval(eval_scenes, c6c["held_out_template"], c6c["cx_questions_per_scene"], dcfg, gcfg, cx_shortcuts)[2])

    ext_scenes, _ = ext1.new_scenes(gcfg, x1, set(base))
    out["test_ext"] = hashes(ext_scenes)
    by_id = {s["scene_id"]: s for s in ext_scenes}
    edited = []
    for q in ext1.build_questions(ext_scenes, x1, gcfg, shortcuts, what_if):
        pair = make_paired_edits({**by_id[q["scene_id"]], "scene_id": q["qid"]}, dsl.from_dict(q["program"]), gcfg,
                                 make_rng(x1["seed_namespace"], "edit", q["qid"]))
        if pair:
            edited += [pair["relevant"], pair["irrelevant"]]
    out["test_ext_edits"] = hashes(edited)

    ext2_scenes, _ = ext1.new_scenes(gcfg, x2, ext2.forbidden_hashes(gcfg, dcfg, x1))
    out["test_ext2"] = hashes(ext2_scenes)
    cov = set(base)
    out["stage11a"] = hashes([*cs.cov_scenes(gcfg, c11["seed_namespace"], "pool", c11["n_pool_scenes"], cov),
                              *cs.cov_scenes(gcfg, c11["seed_namespace"], "eval", c11["n_eval_scenes"], cov)])
    out["stage10b"] = hashes(tint_scenes(gcfg, c10["seed_namespace"], c10["n_pool_questions"], set(base)))
    out["test_edits"] = hashes(existing_test_edits())
    return out


def hashes_of(scenes):
    """Content hashes of scenes; Stage 12B uses it to keep only the hashes of the re-derived Stage 12 splits."""
    return {scene_hash(s) for s in scenes}


def audit_split(images, scenes, rows, edits):
    """Every label re-derived from the pixels. count_cs, count_s and w_more go through siftvqa.audit; the other wordings are recomputed here
    from the two pixel counts. -> list of problems."""
    truth = {"w_fewer": lambda a, b: a < b, "w_scope": lambda a, b: a > b, "w_same": lambda a, b: a == b, "w_order": lambda a, b: b < a}
    by_scene = {}
    for r in rows:
        by_scene.setdefault(r["scene_id"], []).append(r)
    bad = []
    for sc in scenes:
        mine = by_scene[sc["scene_id"]]
        bad += audit_scene(images[sc["scene_id"]], sc, [r for r in mine if r["kind"] in ("w_more", "count_c1", "count_c2")])
        objs = objects_from_pixels(images[sc["scene_id"]])[0]
        p = mine[0]["params"]
        a = sum(o["color"] == p["color"] and o["shape"] == p["shape_a"] for o in objs)
        b = sum(o["shape"] == p["shape_b"] for o in objs)
        for r in mine:
            if r["kind"] in truth and ("yes" if truth[r["kind"]](a, b) else "no") != r["answer"]:
                bad.append(f"{r['qid']}: stored {r['answer']!r} disagrees with the pixel counts {a}, {b}")
    return bad


def audit_edit(img, scene, params, rec):
    q = {"qid": rec["scene_id"], "template": "compare_cs", "params": params, "answer": rec["answer"]}
    counts = [{"qid": rec["scene_id"], "template": "count_cs", "params": {"color": params["color"], "shape": params["shape_a"]}, "answer": str(rec["c1"])},
              {"qid": rec["scene_id"], "template": "count_s", "params": {"shape": params["shape_b"]}, "answer": str(rec["c2"])}]
    return audit_scene(img, scene, [q, *counts])


def counts_report(rows, edits):
    base = [r for r in rows if r["kind"] == "w_more"]
    tally = lambda key: dict(sorted(Counter(key(r) for r in base).items()))
    rep = {"scenes": len(base), "questions": len(rows),
           "case": tally(lambda r: r["case"]), "case_sub": tally(lambda r: f"{r['case']}:{r['sub']}"),
           "case_total_objects": tally(lambda r: f"{r['case']}:{r['n_objects']}"),
           "case_c1_c2": tally(lambda r: f"{r['case']}:{r['c1']},{r['c2']}"),
           "case_distractors": tally(lambda r: f"{r['case']}:shape_only={int(r['shape_only'])},colour_only={int(r['colour_only'])}"),
           "flagged": {f"{case}:{rule}": sum(r[f"flag_{rule}"] for r in base if r["case"] == case) for case in s12.CASES for rule in s12.FLAG_RULES},
           "distinct_question_texts": len({r["question"] for r in rows})}
    if edits:
        rep["edits"] = dict(sorted(Counter(f"{name}:{e[name]['case']}:{'multi' if e[name]['kind'] == 'multi' else 'single'}"
                                           for e in edits for name in ("relevant", "irrelevant")).items()))
    return rep


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--no-audit", action="store_true")
    ap.add_argument("--full", action="store_true", help="with --check: re-derive every earlier scene too")
    args = ap.parse_args()
    if args.no_audit and not args.check:
        sys.exit("--no-audit is only allowed with --check")
    t0 = time.time()
    cfg, gcfg = (load_config(ROOT / "configs" / n) for n in ("stage12a.yaml", "generator.yaml"))
    what_if = load_eval_shortcuts(ROOT / "configs" / "eval_shortcuts.yaml")
    want = json.loads(MANIFEST.read_text()) if args.check else None
    if args.check and not args.full:
        earlier, forbidden = None, set(want["redrawn_against_earlier"])
    else:
        earlier = earlier_scenes(gcfg)
        forbidden = set().union(*earlier.values())
        print(f"earlier scenes: {len(forbidden)} distinct hashes ({time.time() - t0:.0f} s)", flush=True)
    seen_earlier, redrawn = set(forbidden), set()

    IMG.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (gcfg["image_size"], gcfg["image_size"]), tuple(cfg["blank_rgb"])).save(IMG / "blank.png")
    files, counts, bad = {}, {}, []

    def dump(name, rows):
        files[name] = OUT / f"{name}.jsonl"
        files[name].write_text("".join(json.dumps(r) + "\n" for r in rows))

    for split in ("dev", "test"):
        scenes, rows, edits, edited = s12.build_split(split, cfg, gcfg, what_if, forbidden, redrawn)
        images = {}
        for sc in [*scenes, *edited]:
            images[sc["scene_id"]] = render(sc)
            images[sc["scene_id"]].save(IMG / f"{sc['scene_id']}.png")
        if not args.no_audit:
            bad += audit_split(images, scenes, rows, edits)
            params = {r["scene_id"]: r["params"] for r in rows if r["kind"] == "w_more"}
            by_id = {s["scene_id"]: s for s in edited}
            for e in edits:
                for name in ("relevant", "irrelevant"):
                    sid = e[name]["scene_id"]
                    bad += audit_edit(images[sid], by_id[sid], params[e["scene_id"]], e[name])
        dump(f"scenes_{split}", [*scenes, *edited])
        dump(f"questions_{split}", rows)
        counts[split] = counts_report(rows, edits)
        if split == "test":
            dump("edits_test", edits)
            dump("cta_test", [{"scene_id": s} for s in s12.cta_subset(rows, cfg)])
    if bad:
        sys.exit(f"label audit failed on {len(bad)} items, e.g. {bad[:3]}")

    manifest = {"stage": "12a", "BANNER": s12.BANNER, "namespace": cfg["seed_namespace"],
                "n_earlier_scene_hashes": len(seen_earlier) if earlier else None,
                "earlier_scene_hashes_by_source": {k: len(v) for k, v in sorted((earlier or {}).items())},
                "redrawn_against_earlier": sorted(redrawn & seen_earlier),
                "config_sha256": {n: sha256_file(ROOT / "configs" / f"{n}.yaml") for n in ("generator", "eval_shortcuts")},
                "files_sha256": {n: sha256_file(p) for n, p in sorted(files.items())},
                "counts": counts, "label_audit_mismatches": None if args.no_audit else 0}
    if args.check:
        differ = [n for n, h in want["files_sha256"].items() if manifest["files_sha256"].get(n) != h]
        print("hash match with committed Stage 12A manifest:", not differ)
        if differ:
            sys.exit(f"Stage 12A data differs from the committed manifest: {differ}")
    else:
        write_json_atomic(MANIFEST, manifest)
    print(json.dumps({"counts": counts, "seconds": round(time.time() - t0, 1)}), flush=True)


if __name__ == "__main__":
    main()
