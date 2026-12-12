"""PROTOCOL v6: the fresh test scenes (CPU, nothing scored). 2000 scenes from the frozen generator under the seed namespace `test_ext2`,
content-distinct by hash from every main (train/pool/test), dev and `test_ext` scene (all rebuilt from seeds; no test file is read).
Originals only: count_cs, exists_cs, compare_shape once per scene (frozen shortcut programs), compare_cx twice (evaluator-only what-if).
Writes data/test_ext2/ (git-ignored) and data/manifests/test_ext2_manifest.json. Usage: python scripts/build_test_ext2.py [--check] [--no-audit]"""
import argparse
import importlib.util
import json
import sys
from collections import Counter

from siftvqa.audit import audit_scene
from siftvqa.config import ROOT, load_config, sha256_file
from siftvqa.devdata import dev_scenes, held_out_eval, main_scene_hashes, make_question
from siftvqa.eval_shortcuts import load_eval_shortcuts
from siftvqa.formats import write_json_atomic
from siftvqa.leakage import scene_hash
from siftvqa.scene import render
from siftvqa.seeding import make_rng
from siftvqa.shortcuts import load_shortcuts

_spec = importlib.util.spec_from_file_location("build_test_ext", ROOT / "scripts" / "build_test_ext.py")
ext1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ext1)

OUT = ROOT / "data" / "test_ext2"
MANIFEST = ROOT / "data" / "manifests" / "test_ext2_manifest.json"
BANNER = "TEST SCENES test_ext2 - scenes only, no model scored (PROTOCOL v6)"


def forbidden_hashes(gcfg, dcfg, x1cfg):
    """Every scene that any earlier stage could have used: main (incl. the 500 test scenes), dev pool, dev eval, test_ext."""
    forbidden = main_scene_hashes(gcfg)
    dev_scenes(gcfg, dcfg["seed_namespace"], "pool", dcfg["n_pool_scenes"], forbidden)
    dev_scenes(gcfg, dcfg["seed_namespace"], "eval", dcfg["n_eval_scenes"], forbidden)
    ext1.new_scenes(gcfg, x1cfg, forbidden)                    # adds the test_ext hashes in place
    return forbidden


def build_questions(scenes, ecfg, gcfg, shortcuts, what_if):
    rows = []
    for sc in scenes:
        for t in ecfg["seen_templates"]:
            rows.append(make_question(sc, t, gcfg, make_rng(ecfg["seed_namespace"], "q", sc["scene_id"], t, 0), f"{sc['scene_id']}_{t}", shortcuts))
    held, _edits, _edited = held_out_eval(scenes, ecfg["held_out_template"], ecfg["held_out_questions_per_scene"],
                                          {"seed_namespace": ecfg["seed_namespace"]}, gcfg, what_if, with_edits=False)
    return rows + held


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--no-audit", action="store_true")
    args = ap.parse_args()
    if args.no_audit and not args.check:
        sys.exit("--no-audit is only allowed with --check")
    gcfg, ecfg, dcfg, x1cfg = (load_config(ROOT / "configs" / n) for n in ("generator.yaml", "test_ext2.yaml", "dev.yaml", "test_ext.yaml"))
    shortcuts = load_shortcuts(ROOT / "configs" / "shortcuts.yaml")
    what_if = load_eval_shortcuts(ROOT / "configs" / f"{ecfg['eval_shortcuts']}.yaml")
    forbidden = forbidden_hashes(gcfg, dcfg, x1cfg)
    n_excluded = len(forbidden)
    scenes, skipped = ext1.new_scenes(gcfg, ecfg, forbidden)
    scenes = [{**s, "scene_id": "y" + s["scene_id"][1:]} for s in scenes]          # ids y##### (test_ext used x#####)
    assert len({scene_hash(s) for s in scenes}) == ecfg["n_scenes"] and len(forbidden) == n_excluded + ecfg["n_scenes"], "scenes are not all distinct"
    rows = build_questions(scenes, ecfg, gcfg, shortcuts, what_if)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "images").mkdir(exist_ok=True)
    by_scene = {}
    for r in rows:
        by_scene.setdefault(r["scene_id"], []).append(r)
    bad = []
    for sc in scenes:
        img = render(sc)
        img.save(OUT / "images" / f"{sc['scene_id']}.png")
        if not args.no_audit:
            bad += audit_scene(img, sc, by_scene[sc["scene_id"]])
    if bad:
        raise SystemExit(f"label audit failed on {len(bad)} items, e.g. {bad[:3]}")
    path = OUT / "questions.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    held = [r for r in rows if r["template"] == ecfg["held_out_template"]]
    trained = [r for r in rows if r.get("shortcuts")]
    manifest = {"stage": "test-ext2", "BANNER": BANNER, "namespace": ecfg["seed_namespace"], "n_scene_hashes_excluded": n_excluded,
                "duplicate_scenes_skipped": skipped,
                "config_sha256": {n: sha256_file(ROOT / "configs" / f"{n}.yaml") for n in ("test_ext2", "generator", "shortcuts", ecfg["eval_shortcuts"])},
                "files_sha256": {"questions": sha256_file(path)},
                "counts": {"scenes": len(scenes), "questions": len(rows), "per_template": dict(sorted(Counter(r["template"] for r in rows).items())),
                           "trained_conflict_items": sum(r["d"] for r in trained), "trained_consistent_items": sum(not r["d"] for r in trained),
                           "trained_conflict_by_template": dict(sorted(Counter(r["template"] for r in trained if r["d"]).items())),
                           "heldout_conflict_items": sum(r["what_if_d"] for r in held),
                           "heldout_conflict_intended_answers": dict(Counter(r["answer"] for r in held if r["what_if_d"])),
                           "label_audit_mismatches": None if args.no_audit else 0}}
    if args.check:
        want = json.loads(MANIFEST.read_text())["files_sha256"]
        same = all(manifest["files_sha256"].get(n) == h for n, h in want.items())
        print("hash match with committed test_ext2 manifest:", same)
        if not same:
            sys.exit("test_ext2 differs from the committed manifest")
    else:
        write_json_atomic(MANIFEST, manifest)
    print(json.dumps(manifest["counts"]), flush=True)


if __name__ == "__main__":
    main()
