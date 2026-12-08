"""TEST STUDY GPU job (PROTOCOL.md versions 4.1, 4.2). matched_random and sa_d030 x the study seeds 5-20, trained on the biased dev pool (Stage 6b/6c
training sets, 1 epoch, lr 5e-5) and scored on the 2000 test scenes (500 existing + 1500 in the test_ext namespace); the frozen model
is scored once on the same items. DO NOT RUN until the owner has approved the frozen protocol.

  python colab/stage7_test.py all --seeds 5-12 --out /kaggle/working/stage7_results_s1      # session 1: prepare, frozen, seeds 5-12
  python colab/stage7_test.py all --seeds 13-20 --out /kaggle/working/stage7_results_s2      # session 2: seeds 13-20
  python colab/stage7_test.py run --dry-run --out /tmp/s7                                    # CPU: stand-in predictions = truth, test_ext scenes only

Every run writes its own file when it finishes; a rerun skips completed runs with the same fingerprint; no run is dropped or re-seeded.
The dry run reads only the new (test_ext) scenes; the existing 500 test scenes are loaded only by a real run.
"""
import argparse
import hashlib
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


s6c = _load("stage6c_heldout", "colab/stage6c_heldout.py")      # loads Stage 4/6/6b first (CUDA / HF_HOME before torch)
s6, s4 = s6c.s6, s6c.s4

from siftvqa.config import load_config, sha256_file  # noqa: E402
from siftvqa.devdata import d1_report  # noqa: E402
from siftvqa.eval_shortcuts import load_eval_shortcuts, score_what_if  # noqa: E402
from siftvqa.formats import write_json_atomic  # noqa: E402
from siftvqa.runmeta import write_run_meta  # noqa: E402
from siftvqa.splits import template_signature  # noqa: E402
from siftvqa.teststudy import BANNER, analyse_test, summary_md  # noqa: E402

MANIFESTS = ROOT / "data" / "manifests"
S7_MANIFEST = MANIFESTS / "stage7_manifest.json"
EXT = ROOT / "data" / "test_ext"
SPL = ROOT / "data" / "splits"
DEFAULT_OUT = "/kaggle/working/stage7_results" if s4.ON_KAGGLE else str(ROOT / "runs" / "stage7")


def configs():
    return load_config(ROOT / "configs" / "stage7.yaml"), load_config(ROOT / "configs" / "dev.yaml")


def parse_seeds(text, cfg):
    if text is None:
        return list(cfg["seeds"])
    lo, _, hi = text.partition("-")
    seeds = list(range(int(lo), int(hi or lo) + 1))
    bad = [s for s in seeds if s not in cfg["seeds"]]
    if bad:
        raise SystemExit(f"seeds {bad} are not in the protocol seeds {cfg['seeds']}")
    return seeds


def read_ext():
    rows, edits = s6.read_jsonl(EXT / "questions.jsonl"), s6.read_jsonl(EXT / "edits.jsonl")
    img = lambda sid: EXT / "images" / f"{sid}.png"
    edits = [{**e, "relevant_image": img(e["relevant_scene"]), "irrelevant_image": img(e["irrelevant_scene"])} for e in edits]
    return rows, edits, img


def read_existing(what_if):
    """The 500 existing test scenes (real runs only): questions with what-if scores, paired edits, image paths."""
    rows = s6.read_jsonl(SPL / "test.jsonl")
    for r in rows:
        if r["template"] == "compare_cs":
            scene = json.loads((ROOT / "data" / "pool" / "scenes" / f"{r['scene_id']}.json").read_text())
            r.update(score_what_if(r, scene, what_if))
    edits = [{**e, "relevant_image": ROOT / "data" / "test_edits" / f"{e['relevant_scene']}.png",
              "irrelevant_image": ROOT / "data" / "test_edits" / f"{e['irrelevant_scene']}.png"} for e in s6.read_jsonl(SPL / "test_edits.jsonl")]
    return rows, edits, lambda sid: ROOT / "data" / "pool" / "scenes" / f"{sid}.png"


def load_eval(cfg, dry_run):
    """-> (rows, held rows, held edits, items): all originals of the four templates plus the images of the paired edits of compare_cs."""
    what_if = load_eval_shortcuts(ROOT / "configs" / "eval_shortcuts.yaml")
    parts = [read_ext()] + ([] if dry_run else [read_existing(what_if)])
    rows, edits, items = [], [], []
    held = cfg["held_out_template"]
    for prow, pedits, img in parts:
        rows += prow
        edits += [e for e in pedits if e["template"] == held]
        items += [s4.eval_item(r["qid"], img(r["scene_id"]), r, r["answer"]) for r in prow]
    cx = [r for r in rows if r["template"] == held]
    assert cx and all("what_if_d" in r for r in cx), "held-out rows need their what-if score"
    items += s4.edit_items(edits, {r["qid"]: r for r in rows})
    return rows, cx, edits, items


def training_rows(cfg, dcfg, arm, seed):
    tag = f"r{round(cfg['study_rate'] * 100):02d}"
    pool = {r["qid"]: r for r in s6.read_jsonl(s6.DEV / f"pool_{tag}.jsonl")}
    path = s6.DEV / "stage7" / f"selection_seed{seed}.json"
    want = json.loads(S7_MANIFEST.read_text())["files_sha256"][f"selection_seed{seed}"]
    assert sha256_file(path) == want, f"{path} differs from the committed manifest; run `prepare`"
    rows = [{**pool[q], "image_path": s6.image(pool[q]["scene_id"])} for q in json.loads(path.read_text())[arm]]
    held = template_signature(cfg["held_out_template"])
    assert not any(r["signature"] == held for r in rows), "held-out combination in the training set"
    missing = [r["qid"] for r in rows if not r["image_path"].exists()]
    assert not missing, f"{len(missing)} training images missing, e.g. {missing[:3]}"
    return rows, want


def fingerprint(cfg, dcfg, args):
    paths = [s6.MANIFEST, S7_MANIFEST, MANIFESTS / "test_ext_manifest.json", MANIFESTS / "stage3_splits_manifest.json",
             MANIFESTS / "stage3_edits_manifest.json"]
    blob = json.dumps({"manifests": [json.loads(p.read_text()) for p in paths], "cfg": cfg, "dev": dcfg, "dry": args.dry_run,
                       "lora_r": args.lora_r}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def cmd_prepare(args):
    """Rebuild every input on the CPU and require byte-identical hashes with the committed manifests (stops on any mismatch)."""
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if not args.dry_run:
        t0 = time.time()
        s4.cmd_prepare(SimpleNamespace(skip_edits=False, out=str(out)))
        check = json.loads((out / "prepare_hash_check.json").read_text())["match"]
        if not all(check.values()):
            sys.exit(f"STOP: regenerated Stage 1-3 data differs from the committed manifests: {check}")
        print(f"stage 1-3 data: {time.time() - t0:.0f} s", flush=True)
    for cmd in (["scripts/build_dev.py", "--check", "--no-audit"], ["scripts/build_stage7.py", "--check", "--no-audit"],
                ["scripts/build_test_ext.py", "--check", "--no-audit"]):
        t0 = time.time()
        subprocess.run([sys.executable, *cmd], cwd=ROOT, check=True)
        print(f"{cmd[0]}: {time.time() - t0:.0f} s", flush=True)


def cmd_run(args):
    cfg, dcfg = configs()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    seeds = parse_seeds(args.seeds, cfg)
    rows, cx, edits, items = load_eval(cfg, args.dry_run)
    missing = [i["key"] for i in items if not Path(i["path"]).exists()]
    assert not missing, f"{len(missing)} eval images missing, e.g. {missing[:3]}; run `prepare` first"
    fp = fingerprint(cfg, dcfg, args)
    plan = [(arm, seed) for seed in seeds for arm in cfg["arms"]]
    n_conf = sum(r["what_if_d"] for r in cx)
    print(f"{BANNER}\neval items per run: {len(items)} ({len(rows)} originals, {len(edits)} held-out pairs, {n_conf} conflict items); "
          f"{'dry run (test_ext only)' if args.dry_run else 'all 2000 test scenes'}; seeds {seeds}; {len(plan)} runs", flush=True)
    if not args.dry_run:
        s4.preflight(args)
        s4.login_hf()
    ev = (rows, cx, edits, items)
    if cfg["seeds"][0] in seeds and not s6.done(out / "frozen.json", fp):
        s6c.one_run(args, cfg, dcfg, out, "frozen", "frozen", None, fp, ev)
    for n, (arm, seed) in enumerate(plan, 1):
        name = f"run_{arm}_seed{seed}"
        if s6.done(out / f"{name}.json", fp):
            print("skip (complete):", name)
            continue
        train, sel_sha = training_rows(cfg, dcfg, arm, seed)
        s6c.one_run(args, cfg, dcfg, out, name, arm, seed, fp, ev, train=train,
                    extra={"n_train": len(train), "selection_sha256": sel_sha, "selected_d1": d1_report(train), "epochs": cfg["epochs"],
                           "train_batch": cfg["batch_size"], "lr": cfg["lr"]})
        print(f"[{n}/{len(plan)}]", flush=True)
    write_run_meta(out, {"stage7": cfg, "dev": dcfg, "args": {k: str(v) for k, v in vars(args).items()}}, stage="7-test-study",
                   extra={"BANNER": BANNER, "fingerprint": fp})


def run_analysis(runs_dir, dest=None):
    """Needs every arm x seed (merge the session folders into one directory first). Refuses otherwise."""
    cfg, _ = configs()
    runs_dir, dest = Path(runs_dir), Path(dest or runs_dir)
    runs = [json.loads(p.read_text()) for p in sorted(runs_dir.glob("run_*_seed*.json"))]
    frozen = json.loads((runs_dir / "frozen.json").read_text()) if (runs_dir / "frozen.json").exists() else None
    an = analyse_test(runs, frozen, cfg)
    an["dry_run"] = any(r["dry_run"] for r in runs)
    dest.mkdir(parents=True, exist_ok=True)
    write_json_atomic(dest / "analysis.json", an)
    md = summary_md(an)
    if an["dry_run"]:
        md = "**DRY RUN: stand-in predictions equal the true answers. No model was run.**\n\n" + md
    (dest / "summary.md").write_text(md)
    print(md)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["prepare", "run", "analyse", "all"])
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--seeds", default=None, help="inclusive range, e.g. 0-7 (default: all)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--skip-version-check", action="store_true")
    ap.add_argument("--dtype", default="auto", choices=["auto", "fp16", "bf16"])
    ap.add_argument("--load-4bit", action="store_true")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=16, help="inference batch size")
    args = ap.parse_args()
    if args.cmd in ("run", "all"):
        s4.require_gpu(args)
    steps = ["prepare", "run"] if args.cmd == "all" else [args.cmd]          # `all` does not analyse: it needs both sessions
    for step in steps:
        {"prepare": cmd_prepare, "run": cmd_run, "analyse": lambda a: run_analysis(a.out)}[step](args)


if __name__ == "__main__":
    main()
