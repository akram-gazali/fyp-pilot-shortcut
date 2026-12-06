"""Stage 6c (DEV / PILOT ONLY), CPU: the dev held-out template compare_cx on the dev eval scenes, its what-if shortcut scores,
paired edits and images, and the report of how many dev items each what-if rule touches (before any training).
Needs the Stage 6 and 6b dev data. Reads no test file; uses dev scenes and the dev seed namespace only.

Writes data/dev/stage6c/ (git-ignored), data/manifests/stage6c_manifest.json, reports/stage6c/held_out_items.{json,md} and
gpu_estimate.json. --check: compare with the committed manifest and change nothing tracked (--no-audit allowed only with --check).
"""
import argparse
import importlib.util
import json
import sys

from siftvqa.audit import audit_scene
from siftvqa.config import ROOT, load_config, sha256_file
from siftvqa.devdata import dev_scenes, held_out_eval, main_scene_hashes
from siftvqa.eval_shortcuts import load_eval_shortcuts
from siftvqa.followup import measured_timing, run_hours, SETUP_HOURS_ASSUMED
from siftvqa.formats import write_json_atomic
from siftvqa.scene import render
from siftvqa.splits import template_signature

_spec = importlib.util.spec_from_file_location("build_dev", ROOT / "scripts" / "build_dev.py")
bd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bd)

OUT = bd.DEV / "stage6c"
MANIFEST = ROOT / "data" / "manifests" / "stage6c_manifest.json"
MANIFEST_6B = ROOT / "data" / "manifests" / "stage6b_manifest.json"
REPORT = ROOT / "reports" / "stage6c"
SEEN = ("count_cs", "exists_cs", "compare_shape")


def read_jsonl(p):
    return [json.loads(line) for line in open(p)]


def touched(rows, edits):
    """How many held-out dev items each what-if rule changes: overall, by intended answer, and with a valid paired edit."""
    paired = {e["qid"] for e in edits}
    names = sorted({n for r in rows for n in r["what_if_d_per_shortcut"]})
    both = [r for r in rows if len(names) == 2 and all(r["what_if_d_per_shortcut"][n] for n in names)]
    conflict = [r for r in rows if r["what_if_d"]]
    return {"n_questions": len(rows), "n_with_paired_edit": len(paired), "by_rule": {n: sum(r["what_if_d_per_shortcut"][n] for r in rows) for n in names},
            "n_conflict_either_rule": len(conflict), "n_conflict_both_rules": len(both),
            "conflict_pct_of_questions": round(100 * len(conflict) / len(rows), 2),
            "conflict_by_intended_answer": {a: sum(r["answer"] == a for r in conflict) for a in ("yes", "no")},
            "non_conflict_by_intended_answer": {a: sum(r["answer"] == a and not r["what_if_d"] for r in rows) for a in ("yes", "no")},
            "conflict_with_paired_edit": sum(r["qid"] in paired for r in conflict),
            "intended_answer_by_template": {"yes": sum(r["answer"] == "yes" for r in rows), "no": sum(r["answer"] == "no" for r in rows)}}


def gpu_estimate(cfg, n_cx, n_pairs):
    timing = measured_timing(r for r in (json.loads(p.read_text()) for p in sorted((ROOT / "reports" / "stage6b").glob("run_*_seed*.json"))))
    items = 1500 + n_cx + 2 * n_pairs
    steps = round(400 / cfg["batch_size"]) * cfg["epochs"]
    runs = len(cfg["arms"]) * len(cfg["seeds"])
    per = run_hours(timing, steps, items)
    frozen = (items * 0.069 + 60) / 3600                 # frozen model: 0.069 s/item measured in Stage 6, load 60 s ASSUMED
    return {"timing_from_stage6b": {k: round(v, 4) for k, v in timing.items()}, "eval_items_per_run": items, "steps": steps,
            "hours_per_run": round(per, 3), "runs": runs, "runs_hours": round(runs * per, 2), "frozen_hours": round(frozen, 2),
            "setup_hours_assumed": SETUP_HOURS_ASSUMED, "total_hours": round(runs * per + frozen + SETUP_HOURS_ASSUMED, 2),
            "note": "extrapolated from Stage 6b timings; setup and frozen load ASSUMED"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--no-audit", action="store_true")
    args = ap.parse_args()
    if args.no_audit and not args.check:
        sys.exit("--no-audit is only allowed with --check")
    cfg, dcfg = load_config(ROOT / "configs" / "stage6c.yaml"), load_config(ROOT / "configs" / "dev.yaml")
    gcfg, shortcuts = load_config(ROOT / "configs" / "generator.yaml"), load_eval_shortcuts(ROOT / "configs" / "eval_shortcuts.yaml")
    s6 = json.loads(bd.MANIFEST.read_text())["files_sha256"]
    for name in ("pool_r95", "eval", "eval_edits"):
        p = bd.DEV / f"{name}.jsonl"
        if not p.exists() or sha256_file(p) != s6[name]:
            sys.exit(f"{p} is missing or differs from the Stage 6 manifest: run scripts/build_dev.py --check first")
    held = cfg["held_out_template"]
    pool = read_jsonl(bd.DEV / "pool_r95.jsonl")
    sig = template_signature(held)
    assert not any(r["signature"] == sig for r in pool), "held-out combination present in the dev pool"
    assert sig != template_signature("compare_cs") and held not in {r["template"] for r in pool}

    forbidden = main_scene_hashes(gcfg)
    dev_scenes(gcfg, dcfg["seed_namespace"], "pool", dcfg["n_pool_scenes"], forbidden)       # same call order as build_dev
    eval_scenes, _ = dev_scenes(gcfg, dcfg["seed_namespace"], "eval", dcfg["n_eval_scenes"], forbidden)
    rows, edits, edited = held_out_eval(eval_scenes, held, cfg["cx_questions_per_scene"], dcfg, gcfg, shortcuts)
    stats = touched(rows, edits)
    if stats["n_conflict_either_rule"] < cfg["min_conflict_items"]:
        sys.exit(f"only {stats['n_conflict_either_rule']} conflict items (< {cfg['min_conflict_items']}): raise cx_questions_per_scene (max 4) "
                 "before any run, as fixed in PROTOCOL.md version 4")

    OUT.mkdir(parents=True, exist_ok=True)
    files = {"eval_cx": OUT / "eval_cx.jsonl", "eval_cx_edits": OUT / "eval_cx_edits.jsonl"}
    bd.write_jsonl(files["eval_cx"], rows)
    bd.write_jsonl(files["eval_cx_edits"], edits)

    bad = []                                                                      # audit the held-out labels from pixels
    by_scene = {}
    for r in rows:
        by_scene.setdefault(r["scene_id"], []).append(r)
    if not args.no_audit:
        for sc in eval_scenes:
            bad += audit_scene(render(sc), sc, by_scene.get(sc["scene_id"], []))
    q_by = {}
    for e in edits:
        for which, key in (("relevant", "relevant_scene"), ("irrelevant", "irrelevant_scene")):
            q_by[e[key]] = [{"qid": e[key], "template": held, "params": e["params"], "answer": e["answers"][which]}]
    bad += bd.render_images(edited, q_by, audit=not args.no_audit)
    if bad:
        sys.exit(f"label audit failed on {len(bad)} items, e.g. {bad[:3]}")

    manifest = {"stage": "6c-dev", "BANNER": bd.BANNER, "stage6_manifest_sha256": sha256_file(bd.MANIFEST),
                "stage6b_manifest_sha256": sha256_file(MANIFEST_6B),
                "config_sha256": {n: sha256_file(ROOT / "configs" / f"{n}.yaml") for n in ("stage6c", "eval_shortcuts", "dev")},
                "files_sha256": {n: sha256_file(p) for n, p in sorted(files.items())},
                "counts": {"questions": len(rows), "paired": len(edits), "images_rendered": len(edited),
                           "conflict_items": stats["n_conflict_either_rule"], "label_audit_mismatches": None if args.no_audit else 0}}
    if args.check:
        want = json.loads(MANIFEST.read_text())["files_sha256"]
        differ = [n for n, h in want.items() if manifest["files_sha256"].get(n) != h]
        print("hash match with committed Stage 6c manifest:", not differ)
        if differ:
            sys.exit(f"held-out eval differs from the committed manifest: {differ}")
    else:
        f6b = json.loads((ROOT / "reports" / "stage6b" / "followup.json").read_text())["applicability"]["compare_cs_what_if"]
        rep = {"BANNER": bd.BANNER, "held_out_template": held, "signature": sig, "compare_cs_signature": template_signature("compare_cs"),
               "question_example": rows[0]["question"], "eval_scenes": len(eval_scenes), "questions_per_scene": cfg["cx_questions_per_scene"],
               "dev_items_touched_before_training": stats,
               "compare_cs_what_if_on_dev_scenes_for_reference": {k: f6b[k] for k in ("n", "drop_color_differs_pct", "drop_shape_differs_pct", "either_differs_pct")},
               "gpu_estimate": gpu_estimate(cfg, len(rows), len(edits))}
        write_json_atomic(REPORT / "held_out_items.json", rep)
        write_json_atomic(MANIFEST, manifest)
        (REPORT / "held_out_items.md").write_text(render_md(rep))
    print(json.dumps(manifest["counts"]), flush=True)


def render_md(rep):
    t, g = rep["dev_items_touched_before_training"], rep["gpu_estimate"]
    ref = rep["compare_cs_what_if_on_dev_scenes_for_reference"]
    return "\n".join([
        "# Stage 6c: dev held-out items touched by the what-if shortcuts (before any training)", "", f"**{rep['BANNER']}**", "",
        f"Template `{rep['held_out_template']}` (`{rep['signature']}`), e.g. \"{rep['question_example']}\"; {rep['eval_scenes']} dev eval scenes, "
        f"{rep['questions_per_scene']} questions per scene. compare_cs signature: `{rep['compare_cs_signature']}`.", "",
        "| item | count |", "|---|---|", f"| held-out questions | {t['n_questions']} |", f"| with a valid paired edit | {t['n_with_paired_edit']} |",
        f"| changed by ignore-colour | {t['by_rule']['cmp_left_ignore_color']} |", f"| changed by ignore-shape | {t['by_rule']['cmp_left_ignore_shape']} |",
        f"| changed by either rule (**conflict items**) | {t['n_conflict_either_rule']} ({t['conflict_pct_of_questions']}%) |",
        f"| changed by both rules | {t['n_conflict_both_rules']} |", f"| conflict items, intended answer | {t['conflict_by_intended_answer']} |",
        f"| non-conflict items, intended answer | {t['non_conflict_by_intended_answer']} |",
        f"| conflict items with a paired edit | {t['conflict_with_paired_edit']} |", "",
        f"For reference, compare_cs on {ref['n']} dev-scene questions: ignore colour {ref['drop_color_differs_pct']}%, ignore shape "
        f"{ref['drop_shape_differs_pct']}%, either {ref['either_differs_pct']}%.", "", "## GPU estimate (extrapolated)", "", "```", json.dumps(g, indent=1), "```", ""])


if __name__ == "__main__":
    main()
