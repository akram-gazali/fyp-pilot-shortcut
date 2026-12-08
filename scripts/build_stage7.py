"""TEST STUDY (PROTOCOL.md versions 4.1 and 4.2), CPU: the training selections for the study seeds (5-20) (matched_random and sa_d030) from the
biased dev pool, the d=1 supply check, and the images of the selected training scenes. Needs the Stage 6 dev data
(scripts/build_dev.py). Reads no test file and scores nothing.

Writes data/dev/stage7/ (git-ignored) and data/manifests/stage7_manifest.json. --check compares with the committed manifest.
A supply shortfall or a d=1 supply below the required multiple stops with an error (nothing is relaxed).
"""
import argparse
import importlib.util
import json
import sys

from siftvqa.config import ROOT, load_config, sha256_file
from siftvqa.devdata import dev_scenes, main_scene_hashes
from siftvqa.formats import write_json_atomic
from siftvqa.selectors import make_plan


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


bd = _load("build_dev", "scripts/build_dev.py")
b6b = _load("build_stage6b", "scripts/build_stage6b.py")
OUT = bd.DEV / "stage7"
MANIFEST = ROOT / "data" / "manifests" / "stage7_manifest.json"
BANNER = "TEST STUDY - PROTOCOL v4.1 - training selections only, nothing scored"


def supply_report(pool, scfg, dcfg, rate):
    """d=1 available vs taken by shortcut_aware, per template; SystemExit if below dcfg['min_d1_supply_multiple']."""
    plan = make_plan(scfg["budget"], scfg["template_shares"], scfg["exists_yes_share"])
    need = {"count_cs": plan["count_cs"], "exists_cs": plan["exists_cs"] - plan["exists_yes"]}
    out = {}
    for t, k in need.items():
        have = sum(r["d"] for r in pool if r["template"] == t)
        out[t] = {"d1_available": have, "d1_needed_by_shortcut_aware": k, "multiple": round(have / k, 2)}
    thin = {t: v for t, v in out.items() if v["multiple"] < dcfg["min_d1_supply_multiple"]}
    if thin:
        raise SystemExit(f"STOP: d=1 supply too thin for the test study: {thin} (required multiple {dcfg['min_d1_supply_multiple']})")
    return out


def overlap_report(sel_by_seed, by_id):
    """How much the training sets of different seeds share: per arm, the mean pairwise share of d=1 examples and of all examples."""
    out = {}
    for arm in next(iter(sel_by_seed.values())):
        d1 = {s: {i for i in sel[arm] if by_id[i]["d"]} for s, sel in sel_by_seed.items()}
        allx = {s: set(sel[arm]) for s, sel in sel_by_seed.items()}
        pairs = [(a, b) for a in d1 for b in d1 if a < b]
        share = lambda sets: round(sum(len(sets[a] & sets[b]) / len(sets[a]) for a, b in pairs) / len(pairs), 3) if pairs else None
        out[arm] = {"mean_pairwise_share_of_d1_examples": share(d1), "mean_pairwise_share_of_all_examples": share(allx),
                    "n_distinct_d1_examples_used": len(set().union(*d1.values())), "d1_per_set": sorted({len(v) for v in d1.values()})}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--no-audit", action="store_true")
    args = ap.parse_args()
    if args.no_audit and not args.check:
        sys.exit("--no-audit is only allowed with --check")
    cfg, dcfg = load_config(ROOT / "configs" / "stage7.yaml"), load_config(ROOT / "configs" / "dev.yaml")
    gcfg, scfg = load_config(ROOT / "configs" / "generator.yaml"), load_config(ROOT / "configs" / "selection.yaml")
    s6 = json.loads(bd.MANIFEST.read_text())["files_sha256"]
    tag = bd.tag(cfg["study_rate"])
    p = bd.DEV / f"pool_{tag}.jsonl"
    if not p.exists() or sha256_file(p) != s6[f"pool_{tag}"]:
        sys.exit(f"{p} is missing or differs from the Stage 6 manifest: run scripts/build_dev.py --check first")
    pool = [json.loads(line) for line in open(p)]
    by_id = {r["qid"]: r for r in pool}
    supply = supply_report(pool, scfg, dcfg, cfg["study_rate"])

    OUT.mkdir(parents=True, exist_ok=True)
    files, wanted, sel_by_seed = {}, {}, {}
    for seed in cfg["seeds"]:
        sel, _info = b6b.dose_selections(pool, scfg, cfg, seed)       # SystemExit on any shortfall of shortcut_aware
        old = bd.DEV / "stage6b" / f"selection_seed{seed}.json"
        if old.exists():                                                # seeds 0-4: identical to the Stage 6b/6c training sets
            prev = json.loads(old.read_text())
            for arm in cfg["arms"]:
                assert prev[arm] == sel[arm], f"{arm} seed {seed} differs from Stage 6b"
        path = OUT / f"selection_seed{seed}.json"
        path.write_text(json.dumps(sel))
        files[f"selection_seed{seed}"] = path
        sel_by_seed[seed] = sel
        wanted.update({i: by_id[i] for ids in sel.values() for i in ids})

    forbidden = main_scene_hashes(gcfg)
    scenes, _ = dev_scenes(gcfg, dcfg["seed_namespace"], "pool", dcfg["n_pool_scenes"], forbidden)
    q_by_scene = {}
    for r in wanted.values():
        q_by_scene.setdefault(r["scene_id"], []).append(r)
    bad = bd.render_images([s for s in scenes if s["scene_id"] in q_by_scene], q_by_scene, audit=not args.no_audit)
    if bad:
        raise SystemExit(f"label audit failed on {len(bad)} items, e.g. {bad[:3]}")
    manifest = {"stage": "7-test-study", "BANNER": BANNER, "stage6_manifest_sha256": sha256_file(bd.MANIFEST),
                "config_sha256": {n: sha256_file(ROOT / "configs" / f"{n}.yaml") for n in ("stage7", "selection")},
                "files_sha256": {n: sha256_file(f) for n, f in sorted(files.items())}, "d1_supply": supply,
                "d1_overlap_between_seeds": overlap_report(sel_by_seed, by_id),
                "counts": {"selected_questions": len(wanted), "training_scenes": len(q_by_scene),
                           "label_audit_mismatches": None if args.no_audit else 0}}
    if args.check:
        want = json.loads(MANIFEST.read_text())["files_sha256"]
        differ = [n for n, h in want.items() if manifest["files_sha256"].get(n) != h]
        print("hash match with committed Stage 7 manifest:", not differ)
        if differ:
            sys.exit(f"selections differ from the committed manifest: {differ}")
    else:
        write_json_atomic(MANIFEST, manifest)
    print(json.dumps({**manifest["counts"], "d1_supply": supply, "overlap": manifest["d1_overlap_between_seeds"]}), flush=True)


if __name__ == "__main__":
    main()
