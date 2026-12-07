"""PROTOCOL v4 ACTIVE: build the test extension (CPU). 500 new scenes (ids x#####) from the frozen generator under the seed
namespace `test_ext`, content-distinct from every main (train/pool/test) and dev scene (rebuilt from seeds; no test file is
read), one question per template per scene with the evaluator-only what-if score on compare_cs, paired edits, rendered and
audited from the pixels. Writes data/test_ext/ (git-ignored) and data/manifests/test_ext_manifest.json.
The new scenes are not scored by any model here. Usage: python scripts/build_test_ext.py [--check] [--no-audit]"""
import argparse
import json
import sys
from collections import Counter

from siftvqa import dsl
from siftvqa.audit import audit_scene
from siftvqa.config import ROOT, load_config, sha256_file
from siftvqa.devdata import dev_scenes, main_scene_hashes, make_question
from siftvqa.edits import make_paired_edits
from siftvqa.eval_shortcuts import load_eval_shortcuts, score_what_if
from siftvqa.formats import write_json_atomic
from siftvqa.leakage import scene_hash
from siftvqa.scene import render, sample_scene
from siftvqa.seeding import make_rng
from siftvqa.shortcuts import load_shortcuts
from siftvqa.templates import TEMPLATES

OUT = ROOT / "data" / "test_ext"
MANIFEST = ROOT / "data" / "manifests" / "test_ext_manifest.json"
BANNER = "TEST EXTENSION - scenes only, no model scored (PROTOCOL v4 ACTIVE)"


def new_scenes(gcfg, ecfg, forbidden):
    """n scenes of the namespace, content-distinct from `forbidden` (updated in place). -> (scenes, skipped)."""
    out, skipped, i = [], 0, 0
    while len(out) < ecfg["n_scenes"]:
        sc = sample_scene(gcfg, make_rng(ecfg["seed_namespace"], gcfg["seed"], "scene", i), f"x{len(out):05d}")
        i += 1
        h = scene_hash(sc)
        if h in forbidden:
            skipped += 1
            continue
        forbidden.add(h)
        out.append(sc)
    return out, skipped


def build_questions(scenes, ecfg, gcfg, shortcuts, what_if):
    rows = []
    for sc in scenes:
        for t in TEMPLATES:
            for k in range(ecfg["questions_per_template_per_scene"]):
                q = make_question(sc, t, gcfg, make_rng(ecfg["seed_namespace"], "q", sc["scene_id"], t, k),
                                  f"{sc['scene_id']}_t_{t}_{k}", shortcuts)
                if t == ecfg["held_out_template"]:
                    q.update(score_what_if(q, sc, what_if))
                rows.append(q)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--no-audit", action="store_true")
    args = ap.parse_args()
    if args.no_audit and not args.check:
        sys.exit("--no-audit is only allowed with --check")
    gcfg, ecfg, dcfg = (load_config(ROOT / "configs" / n) for n in ("generator.yaml", "test_ext.yaml", "dev.yaml"))
    shortcuts, what_if = load_shortcuts(ROOT / "configs" / "shortcuts.yaml"), load_eval_shortcuts(ROOT / "configs" / "eval_shortcuts.yaml")
    forbidden = main_scene_hashes(gcfg)
    n_main = len(forbidden)
    dev_scenes(gcfg, dcfg["seed_namespace"], "pool", dcfg["n_pool_scenes"], forbidden)
    dev_scenes(gcfg, dcfg["seed_namespace"], "eval", dcfg["n_eval_scenes"], forbidden)
    n_main_dev = len(forbidden)
    scenes, skipped = new_scenes(gcfg, ecfg, forbidden)
    rows = build_questions(scenes, ecfg, gcfg, shortcuts, what_if)
    sc_by_id = {s["scene_id"]: s for s in scenes}
    edits, edited, no_pair = [], [], Counter()
    for q in rows:
        base = {**sc_by_id[q["scene_id"]], "scene_id": q["qid"]}
        pair = make_paired_edits(base, dsl.from_dict(q["program"]), gcfg, make_rng(ecfg["seed_namespace"], "edit", q["qid"]))
        if pair is None:
            no_pair[q["template"]] += 1
            continue
        edited += [pair["relevant"], pair["irrelevant"]]
        edits.append({"qid": q["qid"], "scene_id": q["scene_id"], "template": q["template"], "question": q["question"],
                      "params": q["params"], "answers": pair["answers"],
                      "relevant_scene": pair["relevant"]["scene_id"], "irrelevant_scene": pair["irrelevant"]["scene_id"]})
    held = [r for r in rows if r["template"] == ecfg["held_out_template"]]
    conflict = [r for r in held if r["what_if_d"]]
    paired = {e["qid"] for e in edits}
    imgs = [*scenes, *edited]
    bad = []
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "images").mkdir(exist_ok=True)
    qs = {}
    for r in rows:
        qs.setdefault(r["scene_id"], []).append(r)
    for e in edits:
        for w, key in (("relevant", "relevant_scene"), ("irrelevant", "irrelevant_scene")):
            qs[e[key]] = [{"qid": e[key], "template": e["template"], "params": e["params"], "answer": e["answers"][w]}]
    for sc in imgs:
        img = render(sc)
        img.save(OUT / "images" / f"{sc['scene_id']}.png")
        if not args.no_audit:
            bad += audit_scene(img, sc, qs.get(sc["scene_id"], []))
    if bad:
        raise SystemExit(f"label audit failed on {len(bad)} items, e.g. {bad[:3]}")
    files = {"questions": OUT / "questions.jsonl", "edits": OUT / "edits.jsonl"}
    files["questions"].write_text("".join(json.dumps(r) + "\n" for r in rows))
    files["edits"].write_text("".join(json.dumps(r) + "\n" for r in edits))
    manifest = {"stage": "test-ext", "BANNER": BANNER, "namespace": ecfg["seed_namespace"],
                "n_scene_hashes_excluded": n_main_dev, "n_main_hashes": n_main, "duplicate_scenes_skipped": skipped,
                "config_sha256": {n: sha256_file(ROOT / "configs" / f"{n}.yaml") for n in ("test_ext", "generator", "shortcuts", "eval_shortcuts")},
                "files_sha256": {n: sha256_file(p) for n, p in sorted(files.items())},
                "counts": {"scenes": len(scenes), "questions": len(rows), "paired": len(edits), "images": len(imgs),
                           "heldout_questions": len(held), "heldout_conflict_items": len(conflict),
                           "heldout_conflict_items_with_pair": sum(r["qid"] in paired for r in conflict),
                           "conflict_intended_answers": dict(Counter(r["answer"] for r in conflict)),
                           "no_valid_pair": dict(no_pair), "label_audit_mismatches": None if args.no_audit else 0}}
    if args.check:
        want = json.loads(MANIFEST.read_text())
        same = {n: manifest["files_sha256"].get(n) == h for n, h in want["files_sha256"].items()}
        print("hash match with committed test_ext manifest:", all(same.values()))
        if not all(same.values()):
            sys.exit("test extension differs from the committed manifest")
    else:
        write_json_atomic(MANIFEST, manifest)
    print(json.dumps(manifest["counts"]), flush=True)


if __name__ == "__main__":
    main()
