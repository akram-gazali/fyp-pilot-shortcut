"""Stage 8a (DEV / PILOT ONLY), CPU: the candidate held-out templates on the dev eval scenes (originals only, with their evaluator-only
what-if labels) and the images of every selectable pool question (for the frozen-model scoring). Reads no test file: dev scenes and the
dev seed namespace only. Needs the Stage 6 dev data (scripts/build_dev.py).

Writes data/dev/stage8/ (git-ignored), data/manifests/stage8a_manifest.json and reports/stage8/candidate_items.{json,md}.
--check: compare with the committed manifest and change nothing tracked (--no-audit allowed only with --check).
"""
import argparse
import importlib.util
import json
import sys

from siftvqa.audit import audit_scene
from siftvqa.config import ROOT, load_config, sha256_file
from siftvqa.devdata import dev_scenes, held_out_eval, main_scene_hashes
from siftvqa.eval_shortcuts import load_eval_shortcuts
from siftvqa.formats import write_json_atomic
from siftvqa.scene import render
from siftvqa.splits import template_signature

_spec = importlib.util.spec_from_file_location("build_dev", ROOT / "scripts" / "build_dev.py")
bd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bd)

OUT = bd.DEV / "stage8"
MANIFEST = ROOT / "data" / "manifests" / "stage8a_manifest.json"
REPORT = ROOT / "reports" / "stage8"
SELECTABLE = ("count_cs", "exists_cs")


def read_jsonl(p):
    return [json.loads(line) for line in open(p)]


def items_touched(rows):
    """How many questions of each candidate carry a conflict label, by rule and intended answer (before any model is run)."""
    out = {}
    for t in sorted({r["template"] for r in rows}):
        rs = [r for r in rows if r["template"] == t]
        names = sorted({n for r in rs for n in r["what_if_d_per_shortcut"]})
        conflict = [r for r in rs if r["what_if_d"]]
        out[t] = {"n_questions": len(rs), "n_conflict": len(conflict), "conflict_pct": round(100 * len(conflict) / len(rs), 2),
                  "by_rule": {n: sum(r["what_if_d_per_shortcut"][n] for r in rs) for n in names},
                  "conflict_by_intended_answer": {a: sum(r["answer"] == a for r in conflict) for a in ("yes", "no")},
                  "intended_answer_counts": {a: sum(r["answer"] == a for r in rs) for a in ("yes", "no")}}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--no-audit", action="store_true")
    args = ap.parse_args()
    if args.no_audit and not args.check:
        sys.exit("--no-audit is only allowed with --check")
    cfg, dcfg = load_config(ROOT / "configs" / "stage8.yaml"), load_config(ROOT / "configs" / "dev.yaml")
    gcfg = load_config(ROOT / "configs" / "generator.yaml")
    shortcuts = load_eval_shortcuts(ROOT / "configs" / f"{cfg['eval_shortcuts']}.yaml")
    s6 = json.loads(bd.MANIFEST.read_text())["files_sha256"]
    for name in ("pool_r95", "eval"):
        p = bd.DEV / f"{name}.jsonl"
        if not p.exists() or sha256_file(p) != s6[name]:
            sys.exit(f"{p} is missing or differs from the Stage 6 manifest: run scripts/build_dev.py --check first")
    pool = read_jsonl(bd.DEV / "pool_r95.jsonl")
    pool_templates = {r["template"] for r in pool}
    sigs = {r["signature"] for r in pool}
    for t in cfg["candidates"]:
        assert t not in pool_templates and template_signature(t) not in sigs, f"candidate {t} is present in the dev pool"

    forbidden = main_scene_hashes(gcfg)
    pool_scenes, _ = dev_scenes(gcfg, dcfg["seed_namespace"], "pool", dcfg["n_pool_scenes"], forbidden)
    eval_scenes, _ = dev_scenes(gcfg, dcfg["seed_namespace"], "eval", dcfg["n_eval_scenes"], forbidden)

    rows = []
    for t in cfg["candidates"]:
        r, _edits, _edited = held_out_eval(eval_scenes, t, cfg["questions_per_scene"], dcfg, gcfg, shortcuts, with_edits=False)
        rows += r
    stats = items_touched(rows)
    # compare_cx must be identical to the Stage 6c evaluation set (same scenes, same keys, same what-if rules)
    p6c = bd.DEV / "stage6c" / "eval_cx.jsonl"
    cx_same = None
    if p6c.exists():
        cx_same = [r for r in rows if r["template"] == "compare_cx"] == read_jsonl(p6c)
        assert cx_same, "compare_cx rows differ from the Stage 6c evaluation set"

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "eval_candidates.jsonl"
    bd.write_jsonl(path, rows)

    bad = []
    img_dir = bd.DEV / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    by_scene = {}
    for r in rows:
        by_scene.setdefault(r["scene_id"], []).append(r)
    pool_sel = [r for r in pool if r["template"] in SELECTABLE]
    pool_by_scene = {}
    for r in pool_sel:
        pool_by_scene.setdefault(r["scene_id"], []).append(r)
    n_rendered = 0
    for sc in eval_scenes:                                                  # eval images exist from build_dev; only audit the new labels
        if not args.no_audit:
            bad += audit_scene(render(sc), sc, by_scene.get(sc["scene_id"], []))
        elif not (img_dir / f"{sc['scene_id']}.png").exists():
            render(sc).save(img_dir / f"{sc['scene_id']}.png")
            n_rendered += 1
    for sc in pool_scenes:                                                  # every selectable pool question needs its image
        if sc["scene_id"] not in pool_by_scene:
            continue
        img = render(sc)
        if not (img_dir / f"{sc['scene_id']}.png").exists():
            img.save(img_dir / f"{sc['scene_id']}.png")
            n_rendered += 1
        if not args.no_audit:
            bad += audit_scene(img, sc, pool_by_scene[sc["scene_id"]])
    if bad:
        sys.exit(f"label audit failed on {len(bad)} items, e.g. {bad[:3]}")
    assert all((img_dir / f"{r['scene_id']}.png").exists() for r in pool_sel + rows)

    manifest = {"stage": "8a-dev", "BANNER": "DEV / PILOT ONLY - NOT RESULTS (Stage 8a)", "stage6_manifest_sha256": sha256_file(bd.MANIFEST),
                "config_sha256": {n: sha256_file(ROOT / "configs" / f"{n}.yaml") for n in ("stage8", "eval_shortcuts_s8", "dev")},
                "files_sha256": {"eval_candidates": sha256_file(path)},
                "counts": {"candidate_questions": len(rows), "per_template": {t: s["n_questions"] for t, s in stats.items()},
                           "conflict_items": {t: s["n_conflict"] for t, s in stats.items()},
                           "pool_questions_to_score": len(pool_sel), "pool_scenes_to_score": len(pool_by_scene),
                           "label_audit_mismatches": None if args.no_audit else 0}}
    if args.check:
        want = json.loads(MANIFEST.read_text())["files_sha256"]
        differ = [n for n, h in want.items() if manifest["files_sha256"].get(n) != h]
        print("hash match with committed Stage 8a manifest:", not differ)
        if differ:
            sys.exit(f"candidate eval set differs from the committed manifest: {differ}")
    else:
        rep = {"BANNER": manifest["BANNER"], "candidates": cfg["candidates"], "questions_per_scene": cfg["questions_per_scene"],
               "eval_scenes": len(eval_scenes), "signatures": {t: template_signature(t) for t in cfg["candidates"]},
               "compare_cx_identical_to_stage6c": cx_same, "items_touched_before_any_model": stats,
               "example_questions": {t: next(r["question"] for r in rows if r["template"] == t) for t in cfg["candidates"]},
               "images_rendered_this_run": n_rendered}
        REPORT.mkdir(parents=True, exist_ok=True)
        write_json_atomic(REPORT / "candidate_items.json", rep)
        write_json_atomic(MANIFEST, manifest)
        L = ["# Stage 8a: candidate held-out templates (items before any model is run)", "", f"**{rep['BANNER']}**", "",
             "| template | question example | questions | conflict items | % | by rule | intended answers of conflict items |", "|---|---|---|---|---|---|---|"]
        L += [f"| {t} | {rep['example_questions'][t]} | {s['n_questions']} | {s['n_conflict']} | {s['conflict_pct']} | {s['by_rule']} | "
              f"{s['conflict_by_intended_answer']} |" for t, s in stats.items()]
        L += ["", f"compare_cx identical to the Stage 6c evaluation set: {cx_same}."]
        (REPORT / "candidate_items.md").write_text("\n".join(L) + "\n")
    print(json.dumps(manifest["counts"]), flush=True)


if __name__ == "__main__":
    main()
