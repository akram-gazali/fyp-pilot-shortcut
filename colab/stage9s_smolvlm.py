"""Stage 9s GPU job (DEV / PILOT ONLY; PROTOCOL.md "Stage 9s", DRAFT). SmolVLM2: matched_random, loss_hard_mining, sift_d030 x seeds 0-2, the
Stage 8b training sets and settings, scored on the Stage 8 dev evaluation set; the frozen model once. Yes/no log-probs saved. No test scene is read.
A real run is refused while configs/stage9s.yaml says active: false.

  python colab/stage9s_smolvlm.py all --out /kaggle/working/stage9s_results
  python colab/stage9s_smolvlm.py all --dry-run --out /tmp/s9s               # CPU: stand-in predictions = truth
"""
import argparse
import gc
import hashlib
import importlib.util
import json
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
c8 = _load("stage8c_checks", "colab/stage8c_checks.py")
s6, s4 = s8.s6, s8.s4

from siftvqa.config import load_config  # noqa: E402
from siftvqa.devdata import d1_report  # noqa: E402
from siftvqa.formats import write_json_atomic  # noqa: E402
from siftvqa.models.base import build_prediction_record  # noqa: E402
from siftvqa.models.smolvlm2 import MODEL_ID, REVISION, RES, SmolVLM2Adapter  # noqa: E402
from siftvqa.runmeta import write_run_meta  # noqa: E402
from siftvqa.selectorstudy import analyse_selectors, summary_md  # noqa: E402

BANNER = "DEV / PILOT ONLY - NOT RESULTS (Stage 9s: SmolVLM2 exploratory selector run)"
DEFAULT_OUT = "/kaggle/working/stage9s_results" if s4.ON_KAGGLE else str(ROOT / "runs" / "stage9s")


def config():
    return load_config(ROOT / "configs" / "stage9s.yaml")


def fingerprint(cfg, args):
    paths = [s6.MANIFEST, s8.MANIFESTS / "stage8a_manifest.json", s8.MANIFEST]
    blob = json.dumps({"manifests": [json.loads(p.read_text())["files_sha256"] for p in paths], "cfg": {k: v for k, v in cfg.items() if k != "active"},
                       "model": [MODEL_ID, REVISION, RES], "dry": args.dry_run}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def one_run(args, cfg, out, name, arm, seed, fp, ev, train=None, extra=None):
    rows, held, items = ev
    t0 = time.time()
    ad = SmolVLM2Adapter(cfg["dtype"], batch_size=cfg["eval_batch_size"], dry_run=args.dry_run, lora_r=cfg["lora_r"])
    rec = {"BANNER": BANNER, "fingerprint": fp, "dry_run": args.dry_run, "arm": arm, "seed": seed, "model_id": MODEL_ID, "revision": REVISION,
           "resolution": RES, **(extra or {})}
    if seed is not None and not args.dry_run:
        s4.seed_all(seed)                          # before the LoRA layers are created: arms of one seed share the initialisation
    ad.load(trainable=train is not None)
    if train is not None:
        log = ad.train(train, {"batch_size": cfg["batch_size"], "lr": cfg["lr"]}, seed)
        n10 = min(10, len(log["losses"]))
        rec.update(steps=log["steps"], train_seconds=round(log["seconds"], 1), lora=log.get("lora"), peak_gpu_gb=log.get("peak_gpu_gb"),
                   loss_first10=round(sum(log["losses"][:n10]) / n10, 4) if n10 else None,
                   loss_last10=round(sum(log["losses"][-n10:]) / n10, 4) if n10 else None)
    p = ad.predict(items, save_logprobs=True)
    write_json_atomic(out / f"preds_{name}.json", build_prediction_record(p, items, True))       # kept, not committed
    rec.update(describe=ad.describe(), nonfinite_batches=p.nonfinite_batches, sec_per_eval_item=round(p.seconds_per_item, 4), n_eval_items=len(items),
               **s8.score_run(rows, held, p.answers, cfg["held_out_templates"]), env=s4.env_info() if not args.dry_run else {},
               wall_seconds=round(time.time() - t0, 1), complete=True)
    write_json_atomic(out / f"{name}.json", rec)
    ad.model = None
    del ad
    gc.collect()
    if not args.dry_run:
        s6._free()
    print(name, json.dumps({"trained_conflict_pct": rec["conflict"]["all_with_a_shortcut"]["conflict_pct"], "plain_seen": rec["plain"]["seen_pct"],
                            "wall_s": rec["wall_seconds"]}), flush=True)


def analyse(out):
    cfg = config()
    runs = [json.loads(p.read_text()) for p in sorted(out.glob("run_*_seed*.json"))]
    frozen = json.loads((out / "frozen.json").read_text())
    an = analyse_selectors(runs, frozen, cfg)
    an["BANNER"] = BANNER
    an["dry_run"] = any(r["dry_run"] for r in runs)
    an["caveats"] = ["3 seeds per arm (2 df): intervals are very wide; exploratory, no pass/fail",
                     "loss_hard_mining uses the frozen Qwen pool scores (the Stage 8b training sets), not SmolVLM2's own losses",
                     "resolution 384 px (Qwen runs used 224): no cross-model comparison of accuracy levels",
                     "compare_cx conflict items are all intended 'no' and frozen SmolVLM2 has a 'no' bias (Stage 8c report): read it with non-conflict yes"]
    write_json_atomic(out / "analysis.json", an)
    md = summary_md(an).replace("# Stage 8b: selector comparison on compare_cx (dev, exploratory)", "# Stage 9s: SmolVLM2 selector run (dev, exploratory)")
    if an["dry_run"]:
        md = "**DRY RUN: stand-in predictions equal the true answers. No model was run.**\n\n" + md
    (out / "summary.md").write_text(md)
    print(md)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["prepare", "run", "analyse", "all"])
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--skip-version-check", action="store_true")
    ap.add_argument("--dtype", default="auto", choices=["auto", "fp16", "bf16"], help=argparse.SUPPRESS)
    ap.add_argument("--load-4bit", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    cfg, out = config(), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    real = args.cmd in ("run", "all") and not args.dry_run
    if real:
        if not cfg["active"]:
            sys.exit("STOP: Stage 9s is a DRAFT (configs/stage9s.yaml active: false); it needs the owner's approval")
        c8.check_imports()
        s4.require_gpu(args)
    if args.cmd in ("prepare", "all"):
        s8.cmd_prepare(args)
    if args.cmd in ("run", "all"):
        s8cfg, _ = s8.configs()
        ev = s8.load_eval(s8cfg)
        missing = [i["key"] for i in ev[2] if not Path(i["path"]).exists()]
        assert not missing, f"{len(missing)} eval images missing; run `prepare` first"
        fp = fingerprint(cfg, args)
        if real:
            s4.preflight(args)
            s4.login_hf()
        print(f"{BANNER}\neval items per run: {len(ev[2])}; seeds {cfg['seeds']}; {len(cfg['arms']) * len(cfg['seeds'])} runs", flush=True)
        if not s6.done(out / "frozen.json", fp):
            one_run(args, cfg, out, "frozen", "frozen", None, fp, ev)
        for seed in cfg["seeds"]:
            for arm in cfg["arms"]:
                name = f"run_{arm}_seed{seed}"
                if s6.done(out / f"{name}.json", fp):
                    print("skip (complete):", name)
                    continue
                train, sel_sha = s8.training_rows(s8cfg, arm, seed)          # the Stage 8b training set, hash-checked
                one_run(args, cfg, out, name, arm, seed, fp, ev, train=train,
                        extra={"n_train": len(train), "selection_sha256": sel_sha, "selected_d1": d1_report(train), "epochs": cfg["epochs"],
                               "train_batch": cfg["batch_size"], "lr": cfg["lr"]})
        write_run_meta(out, {"stage9s": cfg, "args": {k: str(v) for k, v in vars(args).items()}}, stage="9s-smolvlm",
                       extra={"BANNER": BANNER, "fingerprint": fp})
    if args.cmd in ("analyse", "all"):
        analyse(out)


if __name__ == "__main__":
    main()
