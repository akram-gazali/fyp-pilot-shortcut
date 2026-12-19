"""Stage 11a GPU job (DEV / PILOT ONLY; PROTOCOL.md "Stage 11a (dev): headroom pilot"). SmolVLM2 on three compositional splits (C: count_cs pairs, R: left_cc
colour pairs, Q: question type x filter): the frozen model, random fine tuning (1 and 4 epochs) and the oracle arm (4 epochs; trained on a pool that includes
the held-out combinations), seeds 0-2. Evaluation: in-distribution and held-out-combination items per split, plus the held-out items with a blank image.
Yes/no log-probs saved. No test data. A real run is refused while configs/stage11a.yaml says active: false.

  python colab/stage11a_headroom.py all --out /kaggle/working/stage11a_results
  python colab/stage11a_headroom.py all --dry-run --out /tmp/s11a              # CPU: stand-in predictions = truth
"""
import argparse
import gc
import hashlib
import importlib.util
import json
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


s10a = _load("stage10a_length", "colab/stage10a_length.py")       # loads Stage 9s / 8 / 8c / 4 / 6 first (CUDA / HF_HOME before torch)
s8, c8, s6, s4 = s10a.s8, s10a.c8, s10a.s6, s10a.s4

from siftvqa.compsplit import BANNER, score_split  # noqa: E402
from siftvqa.compstudy import analyse_headroom, summary_md  # noqa: E402
from siftvqa.config import load_config, sha256_file  # noqa: E402
from siftvqa.formats import write_json_atomic  # noqa: E402
from siftvqa.models.base import build_prediction_record  # noqa: E402
from siftvqa.models.smolvlm2 import MODEL_ID, REVISION, RES, SmolVLM2Adapter  # noqa: E402
from siftvqa.runmeta import write_run_meta  # noqa: E402

MANIFEST = ROOT / "data" / "manifests" / "stage11a_manifest.json"
OUT11 = s6.DEV / "stage11a"
IMG = OUT11 / "images"
DEFAULT_OUT = "/kaggle/working/stage11a_results" if s4.ON_KAGGLE else str(ROOT / "runs" / "stage11a")
_CACHE = {}


def config():
    return load_config(ROOT / "configs" / "stage11a.yaml")


def fingerprint(cfg, args):
    blob = json.dumps({"manifest": json.loads(MANIFEST.read_text())["files_sha256"], "cfg": {k: v for k, v in cfg.items() if k != "active"},
                       "model": [MODEL_ID, REVISION, RES], "dry": args.dry_run, "job_rev": 1}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def run_name(split, arm, epochs, seed):
    return f"run_{split}_{arm}_ep{epochs}_seed{seed}"


def cmd_prepare(args):
    t0 = time.time()
    subprocess.run([sys.executable, "scripts/build_stage11a.py", "--check", "--no-audit"], cwd=ROOT, check=True)
    print(f"scripts/build_stage11a.py: {time.time() - t0:.0f} s", flush=True)
    check_images(config())


def _pool():
    if "pool" not in _CACHE:
        _CACHE["pool"] = {r["qid"]: r for r in s6.read_jsonl(OUT11 / "pool.jsonl")}
        _CACHE["eval"] = {r["qid"]: r for r in s6.read_jsonl(OUT11 / "eval_pool.jsonl")}
    return _CACHE["pool"], _CACHE["eval"]


def _verified(name):
    path = OUT11 / f"{name}.json"
    want = json.loads(MANIFEST.read_text())["files_sha256"][name]
    assert sha256_file(path) == want, f"{path} differs from the committed manifest; run `prepare`"
    return json.loads(path.read_text()), want


def training_rows(cfg, split, arm, seed):
    """The arm's 400 training examples, hash-checked against the committed manifest. -> (rows, selection sha256)."""
    sel, sha = _verified(f"selection_{split}_seed{seed}")
    pool = _pool()[0]
    rows = [{**pool[q], "image_path": IMG / f"{pool[q]['scene_id']}.png"} for q in sel[arm]]
    missing = [r["qid"] for r in rows if not r["image_path"].exists()]
    assert not missing, f"{len(missing)} training images missing, e.g. {missing[:3]}; run `prepare`"
    assert len(rows) == cfg["n_train"] and len({r["qid"] for r in rows}) == cfg["n_train"]
    return rows, sha


def eval_items(cfg, split, blind=True):
    """-> (items for the adapter, metadata for scoring). ID and held-out items; plus the held-out items on a blank image when blind."""
    sel, _ = _verified("eval_items")
    ev = _pool()[1]
    items, meta = [], []
    for side in ("id", "held"):
        for q in sel[split][side]:
            r = ev[q]
            items.append(s4.eval_item(q, IMG / f"{r['scene_id']}.png", r, r["answer"]))
            meta.append({"key": q, "side": side, "template": r["template"], "truth": r["answer"]})
            if blind and side == "held":
                items.append(s4.eval_item(q + "__blind", IMG / "blank.png", r, r["answer"]))
                meta.append({"key": q + "__blind", "side": "blind", "template": r["template"], "truth": r["answer"]})
    return items, meta


def check_images(cfg):
    """Every training image (random and oracle, every split and seed; also hash-checks each selection file) and every eval image must exist:
    stops BEFORE any GPU work. The epoch count does not change the image set."""
    missing, train, ev = [], set(), set()
    for split in cfg["splits"]:
        for it in eval_items(cfg, split)[0]:
            ev.add(str(it["path"]))
        for seed in cfg["seeds"]:
            for arm in cfg["arms"]:
                try:
                    rows = training_rows(cfg, split, arm, seed)[0]
                except AssertionError as e:
                    sys.exit(f"STOP: {str(e)[:300]}")
                train |= {str(r["image_path"]) for r in rows}
    missing = [p for p in train | ev if not Path(p).exists()]
    if missing:
        sys.exit(f"STOP: {len(missing)} images missing before the GPU work, e.g. {sorted(missing)[:3]}; run `prepare`")
    print(f"image check: {len(train)} distinct training images, {len(ev)} eval images, all present", flush=True)


def one_run(args, cfg, out, name, split, arm, seed, epochs, fp, train=None, blind=True, extra=None):
    t0 = time.time()
    items, meta = eval_items(cfg, split, blind)
    ad = SmolVLM2Adapter(cfg["dtype"], batch_size=cfg["eval_batch_size"], dry_run=args.dry_run, lora_r=cfg["lora_r"])
    rec = {"BANNER": BANNER, "fingerprint": fp, "dry_run": args.dry_run, "split": split, "arm": arm, "seed": seed, "epochs": epochs, "model_id": MODEL_ID,
           "revision": REVISION, "resolution": RES, **(extra or {})}
    if seed is not None and not args.dry_run:
        s4.seed_all(seed)                          # before the LoRA layers are created: arms and lengths of one seed share the initialisation
    ad.load(trainable=train is not None)
    if train is not None:
        log = ad.train(train, {"batch_size": cfg["batch_size"], "lr": cfg["lr"], "epochs": epochs}, seed)
        n10 = min(10, len(log["losses"]))
        rec.update(steps=log["steps"], train_seconds=round(log["seconds"], 1), lora=log.get("lora"), peak_gpu_gb=log.get("peak_gpu_gb"),
                   loss_first10=round(sum(log["losses"][:n10]) / n10, 4) if n10 else None,
                   loss_last10=round(sum(log["losses"][-n10:]) / n10, 4) if n10 else None)
    p = ad.predict(items, save_logprobs=True)
    write_json_atomic(out / f"preds_{name}.json", build_prediction_record(p, items, True))       # kept, not committed
    rec.update(describe=ad.describe(), nonfinite_batches=p.nonfinite_batches, sec_per_eval_item=round(p.seconds_per_item, 4), n_eval_items=len(items),
               score=score_split(meta, p.answers), env=s4.env_info() if not args.dry_run else {}, wall_seconds=round(time.time() - t0, 1), complete=True)
    write_json_atomic(out / f"{name}.json", rec)
    ad.model = None
    del ad
    gc.collect()
    if not args.dry_run:
        s6._free()
    sc = rec["score"]
    print(name, json.dumps({"id": sc["id"], "held": sc["held"], "gap": sc["gap"], "blind": sc["blind"], "wall_s": rec["wall_seconds"]}), flush=True)


def analyse(out):
    cfg = config()
    runs = [json.loads(p.read_text()) for p in sorted(out.glob("run_*_ep*_seed*.json"))]
    frozen = {json.loads(p.read_text())["split"]: json.loads(p.read_text()) for p in sorted(out.glob("frozen_*.json"))}
    an = analyse_headroom(runs, frozen, cfg)
    coverage = json.loads(MANIFEST.read_text())["counts"]["coverage"]
    an["coverage"] = coverage
    an["dry_run"] = any(r["dry_run"] for r in runs)
    write_json_atomic(out / "analysis.json", an)
    md = summary_md(an, coverage)
    if an["dry_run"]:
        md = "**DRY RUN: stand-in predictions equal the true answers. No model was run.**\n\n" + md
    (out / "summary.md").write_text(md)
    print(md)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["prepare", "check", "run", "analyse", "all"])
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
            sys.exit("STOP: Stage 11a is a DRAFT (configs/stage11a.yaml active: false); it needs the owner's approval")
        c8.check_imports()
        s4.require_gpu(args)
    if args.cmd in ("prepare", "all"):
        cmd_prepare(args)
    if args.cmd == "check":
        check_images(cfg)
    if args.cmd in ("run", "all"):
        check_images(cfg)
        fp = fingerprint(cfg, args)
        if real:
            s4.preflight(args)
            s4.login_hf()
        n = len(cfg["splits"]) * (len(cfg["epochs_list"]) + 1) * len(cfg["seeds"])
        print(f"{BANNER}\nsplits {cfg['splits']}; seeds {cfg['seeds']}; epochs {cfg['epochs_list']} (oracle {cfg['oracle_epochs']}); {n} runs plus {len(cfg['splits'])} frozen", flush=True)
        for split in cfg["splits"]:
            if not s6.done(out / f"frozen_{split}.json", fp):
                one_run(args, cfg, out, f"frozen_{split}", split, "frozen", None, None, fp)
            for seed in cfg["seeds"]:
                plan = [("random", e) for e in cfg["epochs_list"]] + [("oracle", cfg["oracle_epochs"])]
                for arm, epochs in plan:
                    name = run_name(split, arm, epochs, seed)
                    if s6.done(out / f"{name}.json", fp):
                        print("skip (complete):", name)
                        continue
                    train, sha = training_rows(cfg, split, arm, seed)
                    one_run(args, cfg, out, name, split, arm, seed, epochs, fp, train=train, blind=(arm == "random"),
                            extra={"n_train": len(train), "selection_sha256": sha, "train_batch": cfg["batch_size"], "lr": cfg["lr"]})
        write_run_meta(out, {"stage11a": cfg, "args": {k: str(v) for k, v in vars(args).items()}}, stage="11a-headroom", extra={"BANNER": BANNER, "fingerprint": fp})
    if args.cmd in ("analyse", "all"):
        analyse(out)


if __name__ == "__main__":
    main()
