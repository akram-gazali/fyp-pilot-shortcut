"""TEST STUDY GPU job (PROTOCOL.md versions 6, 6.1, 6.2). sift_d030, loss_hard_mining, matched_random x seeds 21-44, trained on the biased dev pool
(1 epoch, lr 5e-5, batch 4, 400 examples) and scored on the 2000 fresh test_ext2 scenes (originals only); the frozen model is scored once.
The 500 existing test scenes and the test_ext scenes are never read.

  python colab/stage9_test.py all --seeds 21-26 --out /kaggle/working/stage9_results_s1     # session 1 (with the frozen model)
  python colab/stage9_test.py all --seeds 27-32 --out /kaggle/working/stage9_results_s2     # sessions 3 and 4: 33-38 and 39-44
  python colab/stage9_test.py run --dry-run --seeds 21-21 --out /tmp/s9                     # CPU: stand-in predictions = truth
  python colab/stage9_test.py merge --from s1 s2 s3 s4 --out merged                         # refuses unless all 72 + frozen are there
  python colab/stage9_test.py analyse --out merged                                          # same checks again, then the report

Every run writes its own file when it finishes; a rerun skips completed runs with the same fingerprint; no run is dropped or re-seeded.
"""
import argparse
import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


s8 = _load("stage8_selectors", "colab/stage8_selectors.py")      # loads Stage 4/6 first (CUDA / HF_HOME before torch)
s6, s4 = s8.s6, s8.s4

from siftvqa import confirm  # noqa: E402
from siftvqa.config import load_config, sha256_file  # noqa: E402
from siftvqa.devdata import d1_report  # noqa: E402
from siftvqa.formats import write_json_atomic  # noqa: E402
from siftvqa.runmeta import git_info, write_run_meta  # noqa: E402
from siftvqa.splits import template_signature  # noqa: E402

MANIFESTS = ROOT / "data" / "manifests"
MANIFEST = MANIFESTS / "stage9_manifest.json"
EXT2 = ROOT / "data" / "test_ext2"
S9 = s6.DEV / "stage9"
BANNER = "TEST STUDY - PROTOCOL v6"
DEFAULT_OUT = "/kaggle/working/stage9_results" if s4.ON_KAGGLE else str(ROOT / "runs" / "stage9")


def configs():
    return load_config(ROOT / "configs" / "stage9.yaml"), load_config(ROOT / "configs" / "dev.yaml")


def require_active():
    """A real run needs the protocol to say version 6 is active."""
    if "# Version 6 (ACTIVE" not in (ROOT / "PROTOCOL.md").read_text():
        sys.exit("STOP: PROTOCOL.md version 6 is not ACTIVE")


def load_eval(cfg):
    """-> (rows, {held template: rows}, items): the test_ext2 originals only."""
    rows = s6.read_jsonl(EXT2 / "questions.jsonl")
    want = json.loads((MANIFESTS / "test_ext2_manifest.json").read_text())["files_sha256"]["questions"]
    assert sha256_file(EXT2 / "questions.jsonl") == want, "test_ext2 differs from the committed manifest; run `prepare`"
    t = cfg["held_out_template"]
    held = {t: [r for r in rows if r["template"] == t]}
    assert held[t] and all("what_if_d" in r for r in held[t]), "held-out rows need their what-if score"
    return rows, held, [s4.eval_item(r["qid"], EXT2 / "images" / f"{r['scene_id']}.png", r, r["answer"]) for r in rows]


def training_rows(cfg, arm, seed):
    tag = f"r{round(cfg['study_rate'] * 100):02d}"
    pool = {r["qid"]: r for r in s6.read_jsonl(s6.DEV / f"pool_{tag}.jsonl")}
    path = S9 / f"selection_seed{seed}.json"
    want = json.loads(MANIFEST.read_text())["files_sha256"][f"selection_seed{seed}"]
    assert sha256_file(path) == want, f"{path} differs from the committed manifest; run `prepare`"
    rows = [{**pool[q], "image_path": s6.image(pool[q]["scene_id"])} for q in json.loads(path.read_text())[arm]]
    assert not any(r["signature"] == template_signature(cfg["held_out_template"]) for r in rows), "held-out combination in the training set"
    missing = [r["qid"] for r in rows if not r["image_path"].exists()]
    assert not missing, f"{len(missing)} training images missing, e.g. {missing[:3]}"
    return rows, want


def fingerprint(cfg, dcfg, args):
    paths = [s6.MANIFEST, MANIFEST, MANIFESTS / "test_ext2_manifest.json"]
    blob = json.dumps({"manifests": [json.loads(p.read_text())["files_sha256"] for p in paths], "pool_scores": json.loads(MANIFEST.read_text())["pool_scores_sha256"],
                       "cfg": cfg, "dev": dcfg, "dry": args.dry_run, "lora_r": args.lora_r}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def parse_seeds(text, cfg):
    if text is None:
        return list(cfg["seeds"])
    lo, _, hi = text.partition("-")
    seeds = list(range(int(lo), int(hi or lo) + 1))
    bad = [s for s in seeds if s not in cfg["seeds"]]
    if bad:
        raise SystemExit(f"seeds {bad} are not in the protocol seeds {cfg['seeds']}")
    return seeds


def trained_items(rows, preds):
    """Per-item correctness of the trained-template conflict items (the primary metric), for the item-level paired report."""
    return {r["qid"]: int(preds.get(r["qid"]) == r["answer"]) for r in rows if r.get("shortcuts") and r["d"]}


def add_trained_items(out, name, rows):
    path = out / f"{name}.json"
    rec = json.loads(path.read_text())
    if "trained_conflict_items" not in rec:
        rec["trained_conflict_items"] = trained_items(rows, json.loads((out / f"preds_{name}.json").read_text())["predictions"])
        write_json_atomic(path, rec)


def cmd_prepare(args):
    for cmd in (["scripts/build_dev.py", "--check", "--no-audit"], ["scripts/build_stage9.py", "--check", "--no-audit"],
                ["scripts/build_test_ext2.py", "--check", "--no-audit"]):
        t0 = time.time()
        subprocess.run([sys.executable, *cmd], cwd=ROOT, check=True)
        print(f"{cmd[0]}: {time.time() - t0:.0f} s", flush=True)


def cmd_run(args):
    cfg, dcfg = configs()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    seeds = parse_seeds(args.seeds, cfg)
    ev = load_eval(cfg)
    rows, held, items = ev
    missing = [i["key"] for i in items if not Path(i["path"]).exists()]
    assert not missing, f"{len(missing)} eval images missing, e.g. {missing[:3]}; run `prepare` first"
    fp = fingerprint(cfg, dcfg, args)
    plan = [(arm, seed) for seed in seeds for arm in cfg["arms"]]
    print(f"{BANNER}\neval items per run: {len(items)} (trained-template conflict items {len(trained_items(rows, {}))}, "
          f"compare_cx conflict items {sum(r['what_if_d'] for r in held[cfg['held_out_template']])}); seeds {seeds}; {len(plan)} runs", flush=True)
    if not args.dry_run:
        s4.preflight(args)
        s4.login_hf()
    score_cfg = {**cfg, "held_out_templates": [cfg["held_out_template"]]}
    git = git_info()
    if git["dirty"] and not args.dry_run:
        sys.exit("STOP: the working tree is modified; a test run must come from a clean checkout of one commit")
    print(f"commit {git['commit']} (dirty: {git['dirty']}); fingerprint {fp}", flush=True)
    tag = {"BANNER": BANNER, "git_commit": git["commit"], "git_dirty": git["dirty"]}
    if cfg["seeds"][0] in seeds:
        if not s6.done(out / "frozen.json", fp):
            s8.one_run(args, score_cfg, dcfg, out, "frozen", "frozen", None, fp, ev, extra=tag)
        add_trained_items(out, "frozen", rows)
    for n, (arm, seed) in enumerate(plan, 1):
        name = f"run_{arm}_seed{seed}"
        if s6.done(out / f"{name}.json", fp):
            print("skip (complete):", name)
        else:
            train, sel_sha = training_rows(cfg, arm, seed)
            s8.one_run(args, score_cfg, dcfg, out, name, arm, seed, fp, ev, train=train,
                       extra={**tag, "n_train": len(train), "selection_sha256": sel_sha, "selected_d1": d1_report(train), "epochs": cfg["epochs"],
                              "train_batch": cfg["batch_size"], "lr": cfg["lr"]})
            print(f"[{n}/{len(plan)}]", flush=True)
        add_trained_items(out, name, rows)
    write_run_meta(out, {"stage9": cfg, "dev": dcfg, "args": {k: str(v) for k, v in vars(args).items()}}, stage="9-test-study",
                   extra={"BANNER": BANNER, "fingerprint": fp})


def read_runs(dirs):
    """Run records of one or more session folders. -> (runs, frozen, {name: path}). The same run in two folders is refused."""
    paths = {}
    for d in dirs:
        for p in [*sorted(Path(d).glob("run_*_seed*.json")), *Path(d).glob("frozen.json")]:
            if p.name in paths:
                raise ValueError(f"refusing to merge or report: {p.name} is in both {paths[p.name].parent} and {p.parent}")
            paths[p.name] = p
    recs = {n: json.loads(p.read_text()) for n, p in paths.items()}
    return [r for n, r in sorted(recs.items()) if n != "frozen.json"], recs.get("frozen.json"), paths


def merge(dirs, dest):
    """Check EVERYTHING first; copy only if all 72 runs and the frozen run are present, from one commit and fingerprint."""
    cfg, _ = configs()
    dest = Path(dest)
    runs, frozen, paths = read_runs(dirs)
    confirm.validate(runs, frozen, cfg)
    if dest.exists() and any(dest.glob("run_*_seed*.json")):
        raise ValueError(f"refusing to merge into {dest}: it already holds runs")
    dest.mkdir(parents=True, exist_ok=True)
    for n, p in paths.items():
        shutil.copyfile(p, dest / n)
    for i, d in enumerate(dirs, 1):
        if (Path(d) / "run_meta.json").exists():
            shutil.copyfile(Path(d) / "run_meta.json", dest / f"run_meta_s{i}.json")
    print(f"merged {len(runs)} runs and the frozen run into {dest}")


def run_analysis(runs_dir, dest=None):
    """All-or-nothing: confirm.analyse refuses (and nothing is written) unless every run and the frozen run are present and consistent."""
    cfg, _ = configs()
    runs_dir, dest = Path(runs_dir), Path(dest or runs_dir)
    runs, frozen, _paths = read_runs([runs_dir])
    an = confirm.analyse(runs, frozen, cfg)
    an["dry_run"] = any(r["dry_run"] for r in runs)
    dest.mkdir(parents=True, exist_ok=True)
    write_json_atomic(dest / "analysis.json", an)
    md = confirm.summary_md(an)
    if an["dry_run"]:
        md = "**DRY RUN: stand-in predictions equal the true answers. No model was run.**\n\n" + md
    (dest / "summary.md").write_text(md)
    print(md)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["prepare", "run", "merge", "analyse", "all"])
    ap.add_argument("--from", dest="sources", nargs="+", help="merge: the session folders")
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--seeds", default=None, help="inclusive range, e.g. 21-25 (default: all)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--skip-version-check", action="store_true")
    ap.add_argument("--dtype", default="auto", choices=["auto", "fp16", "bf16"])
    ap.add_argument("--load-4bit", action="store_true")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=16, help="inference batch size")
    args = ap.parse_args()
    args.save_logprobs = True                          # PROTOCOL v6: yes/no margins for every yes/no evaluation item are saved
    if args.cmd in ("run", "all") and not args.dry_run:
        require_active()
        s4.require_gpu(args)
    steps = ["prepare", "run"] if args.cmd == "all" else [args.cmd]
    for step in steps:
        {"prepare": cmd_prepare, "run": cmd_run, "merge": lambda a: merge(a.sources, a.out), "analyse": lambda a: run_analysis(a.out)}[step](args)


if __name__ == "__main__":
    main()
