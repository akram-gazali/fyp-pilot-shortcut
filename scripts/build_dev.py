"""Stage 6: build the DEV split (CPU): biased pools, selections, dev eval set with paired edits, images.
Reads no test file. Writes data/dev/ (git-ignored), data/manifests/stage6_dev_manifest.json and
reports/stage6/pools.json (actual d=1 rate of every pool and every selected set).

Usage: python scripts/build_dev.py [--check]     --check: compare with the committed manifest, change nothing tracked
"""
import argparse
import json
import sys

from siftvqa.audit import audit_scene
from siftvqa.config import ROOT, load_config, sha256_file
from siftvqa.devdata import (biased_pool, d1_report, dev_scenes, eval_set, main_scene_hashes, pool_candidates)
from siftvqa.formats import write_json_atomic
from siftvqa.scene import render
from siftvqa.selectors import make_plan, run_all_arms
from siftvqa.shortcuts import load_shortcuts

DEV = ROOT / "data" / "dev"
MANIFEST = ROOT / "data" / "manifests" / "stage6_dev_manifest.json"
BANNER = "DEV / PILOT ONLY - NOT RESULTS"


def tag(rate):
    return f"r{round(rate * 100):02d}"


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def check_supply(pool, plan, dcfg, rate):
    """d=1 examples available per example the shortcut-aware arm takes; fail loudly if too thin."""
    need = {"count_cs": plan["count_cs"], "exists_cs": plan["exists_cs"] - plan["exists_yes"]}
    out = {}
    for t, k in need.items():
        have = sum(r["d"] for r in pool if r["template"] == t)
        out[t] = {"d1_available": have, "d1_taken": k, "multiple": round(have / k, 2)}
    if rate == dcfg["study_rate"]:
        thin = {t: v for t, v in out.items() if v["multiple"] < dcfg["min_d1_supply_multiple"]}
        if thin:
            raise SystemExit(f"d=1 supply too thin at the study rate: {thin}")
    return out


def render_images(scenes, questions_by_scene, audit=True):
    """Render each scene once and audit the labels from the pixels. -> list of mismatches."""
    bad = []
    (DEV / "images").mkdir(parents=True, exist_ok=True)
    for sc in scenes:
        img = render(sc)
        img.save(DEV / "images" / f"{sc['scene_id']}.png")
        if audit:
            bad += audit_scene(img, sc, questions_by_scene.get(sc["scene_id"], []))
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--no-audit", action="store_true", help="skip the slow pixel audit (use with --check on the GPU machine: "
                                                          "the data is hash-identical to the locally audited build)")
    args = ap.parse_args()
    dcfg, gcfg = load_config(ROOT / "configs" / "dev.yaml"), load_config(ROOT / "configs" / "generator.yaml")
    scfg = load_config(ROOT / "configs" / "selection.yaml")
    shortcuts = load_shortcuts(ROOT / "configs" / "shortcuts.yaml")

    forbidden = main_scene_hashes(gcfg)
    n_main = len(forbidden)
    pool_scenes, skip_p = dev_scenes(gcfg, dcfg["seed_namespace"], "pool", dcfg["n_pool_scenes"], forbidden)
    ev_scenes, skip_e = dev_scenes(gcfg, dcfg["seed_namespace"], "eval", dcfg["n_eval_scenes"], forbidden)
    cands = pool_candidates(pool_scenes, dcfg, gcfg, shortcuts)
    print("candidates:", len(cands), flush=True)

    files, report, wanted = {}, {"BANNER": BANNER, "candidates": d1_report(cands), "pools": {}, "selections": {}}, {}
    plan = make_plan(scfg["budget"], scfg["template_shares"], scfg["exists_yes_share"])
    for rate in dcfg["consistency_rates"]:
        k = tag(rate)
        pool = biased_pool(cands, rate, dcfg)
        files[f"pool_{k}"] = DEV / f"pool_{k}.jsonl"
        write_jsonl(files[f"pool_{k}"], pool)
        report["pools"][k] = {"consistency_rate_config": rate, **d1_report(pool), "d1_supply": check_supply(pool, plan, dcfg, rate)}
        by_id = {r["qid"]: r for r in pool}
        report["selections"][k] = {}
        for seed in dcfg["seeds"]:
            arms, _quota, _plan = run_all_arms(pool, scfg, seed)
            if arms["shortcut_aware"][1]["shortfalls"]:
                raise SystemExit(f"shortcut-aware shortfall at {k} seed {seed}: {arms['shortcut_aware'][1]}")
            sel = {a: ids for a, (ids, _info) in arms.items()}
            files[f"selection_{k}_seed{seed}"] = DEV / f"selection_{k}_seed{seed}.json"
            files[f"selection_{k}_seed{seed}"].write_text(json.dumps(sel))
            report["selections"][k][f"seed{seed}"] = {a: {**d1_report([by_id[i] for i in ids]), "info": arms[a][1]} for a, ids in sel.items()}
            for ids in sel.values():
                wanted.update({i: by_id[i] for i in ids})
        print(k, "pool built", flush=True)

    ev_rows, edits, edited = eval_set(ev_scenes, dcfg, gcfg, shortcuts)
    files["eval"], files["eval_edits"] = DEV / "eval.jsonl", DEV / "eval_edits.jsonl"
    write_jsonl(files["eval"], ev_rows)
    write_jsonl(files["eval_edits"], edits)
    report["eval"] = {**d1_report(ev_rows), "n_paired_by_template": {
        t: sum(e["template"] == t for e in edits) for t in sorted({r["template"] for r in ev_rows})}}

    # images: only the selected training scenes, the eval scenes and the edited eval scenes
    sc_by_id = {s["scene_id"]: s for s in pool_scenes + ev_scenes}
    q_by_scene = {}
    for r in list(wanted.values()) + ev_rows:
        q_by_scene.setdefault(r["scene_id"], []).append(r)
    for e in edits:
        for which, key in (("relevant", "relevant_scene"), ("irrelevant", "irrelevant_scene")):
            q_by_scene[e[key]] = [{"qid": e[key], "template": e["template"], "params": e["params"], "answer": e["answers"][which]}]
    to_render = [sc_by_id[i] for i in sorted(q_by_scene) if i in sc_by_id] + edited
    bad = render_images(to_render, q_by_scene, audit=not args.no_audit)
    if bad:
        raise SystemExit(f"label audit failed on {len(bad)} items, e.g. {bad[:3]}")

    manifest = {"stage": "6-dev", "BANNER": BANNER, "n_main_scene_hashes_excluded": n_main,
                "duplicate_dev_scenes_skipped": {"pool": skip_p, "eval": skip_e},
                "config_sha256": {n: sha256_file(ROOT / "configs" / f"{n}.yaml") for n in ("dev", "generator", "selection", "shortcuts")},
                "files_sha256": {n: sha256_file(p) for n, p in sorted(files.items())},
                "counts": {"candidates": len(cands), "eval_questions": len(ev_rows), "eval_paired": len(edits),
                           "images_rendered": len(to_render), "label_audit_mismatches": 0}}
    if args.no_audit:
        manifest["counts"]["label_audit_mismatches"] = None
        if not args.check:
            sys.exit("--no-audit is only allowed with --check")
    if args.check:
        want = json.loads(MANIFEST.read_text())
        same = {n: manifest["files_sha256"].get(n) == h for n, h in want["files_sha256"].items()}
        print("hash match with committed dev manifest:", all(same.values()))
        if not all(same.values()):
            sys.exit(f"dev data differs from the committed manifest: {[n for n, ok in same.items() if not ok]}")
    else:
        write_json_atomic(MANIFEST, manifest)
        write_json_atomic(ROOT / "reports" / "stage6" / "pools.json", report)
    print(json.dumps(manifest["counts"]), flush=True)


if __name__ == "__main__":
    main()
