"""Stage 10b GPU job (DEV / PILOT ONLY; PROTOCOL.md "Stage 10b (dev): planted shortcut"). SmolVLM2 with a background tint tied to the yes/no answer on the
chosen template (compare_shape): d0_only, matched_random, sift_d030 x 1 and 4 epochs x seeds 0-2, plus the frozen model, all fresh in one job. Evaluation:
the dev compare_shape questions under each tint plus the untinted dev seen-template items. Yes/no log-probs saved. No test data.
A real run is refused while configs/stage10b.yaml says active: false.

  python colab/stage10b_planted.py all --out /kaggle/working/stage10b_results
  python colab/stage10b_planted.py all --dry-run --out /tmp/s10b               # CPU: stand-in predictions = truth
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

from siftvqa.config import load_config  # noqa: E402
from siftvqa.formats import write_json_atomic  # noqa: E402
from siftvqa.models.base import build_prediction_record  # noqa: E402
from siftvqa.models.smolvlm2 import MODEL_ID, REVISION, RES, SmolVLM2Adapter  # noqa: E402
from siftvqa.planted import BANNER, NoTemplate, choose_template, score_planted  # noqa: E402
from siftvqa.plantedstudy import analyse_planted, summary_md  # noqa: E402
from siftvqa.runmeta import write_run_meta  # noqa: E402

MANIFEST = ROOT / "data" / "manifests" / "stage10b_manifest.json"
OUT10B = s6.DEV / "stage10b"
SEEN = ("count_cs", "exists_cs", "compare_shape")
DEFAULT_OUT = "/kaggle/working/stage10b_results" if s4.ON_KAGGLE else str(ROOT / "runs" / "stage10b")


def config():
    return load_config(ROOT / "configs" / "stage10b.yaml")


def fingerprint(cfg, args):
    blob = json.dumps({"manifests": [json.loads(p.read_text())["files_sha256"] for p in (s6.MANIFEST, MANIFEST)],
                       "cfg": {k: v for k, v in cfg.items() if k != "active"}, "model": [MODEL_ID, REVISION, RES], "dry": args.dry_run, "job_rev": 2}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def run_name(arm, epochs, seed):
    return f"run_{arm}_ep{epochs}_seed{seed}"


def cmd_prepare(args):
    for cmd in (["scripts/build_dev.py", "--check", "--no-audit"], ["scripts/build_stage10b.py", "--check", "--no-audit"]):
        t0 = time.time()
        subprocess.run([sys.executable, *cmd], cwd=ROOT, check=True)
        print(f"{cmd[0]}: {time.time() - t0:.0f} s", flush=True)
    check_images(config())


def check_images(cfg):
    """Every training image of every arm and seed (also hash-checks each selection file) and every eval image must exist: stops BEFORE any GPU work.
    The epoch count does not change the image set, so arm x seed covers every arm x length x seed run."""
    ev = load_eval(cfg)[2]
    missing = [str(i["path"]) for i in ev if not Path(i["path"]).exists()]
    train = set()
    for seed in cfg["seeds"]:
        for arm in cfg["arms"]:
            try:
                rows = training_rows(cfg, arm, seed)[0]
            except AssertionError as e:
                sys.exit(f"STOP: {str(e)[:300]}")
            train |= {r["image_path"] for r in rows}
    missing += [str(p) for p in train if not Path(p).exists()]
    if missing:
        sys.exit(f"STOP: {len(missing)} images missing before the GPU work, e.g. {sorted(missing)[:3]}; run `prepare`")
    print(f"image check: {len(train)} distinct training images, {len(ev)} eval images, all present", flush=True)


def load_eval(cfg):
    """-> (untinted seen-template rows, tinted rows, items). 1,500 untinted + 1,000 tinted (both tints of each dev compare_shape question)."""
    plain = [r for r in s6.read_jsonl(s6.DEV / "eval.jsonl") if r["template"] in SEEN]
    tinted = s6.read_jsonl(OUT10B / "eval_tint.jsonl")
    items = [s4.eval_item(r["qid"], s6.image(r["scene_id"]), r, r["answer"]) for r in plain]
    items += [s4.eval_item(r["qid"], OUT10B / "images" / f"{r['qid']}.png", r, r["answer"]) for r in tinted]
    return plain, tinted, items


def training_rows(cfg, arm, seed):
    """The arm's 200 tinted examples plus the 200 untinted shared ones, hash-checked against the committed manifest. -> (rows, selection sha256, n tinted d=1)."""
    from siftvqa.config import sha256_file
    path = OUT10B / f"selection_seed{seed}.json"
    want = json.loads(MANIFEST.read_text())["files_sha256"][f"selection_seed{seed}"]
    assert sha256_file(path) == want, f"{path} differs from the committed manifest; run `prepare`"
    sel = json.loads(path.read_text())
    pool = {r["qid"]: r for r in s6.read_jsonl(OUT10B / "pool_tint.jsonl")}
    pool95 = {r["qid"]: r for r in s6.read_jsonl(s6.DEV / "pool_r95.jsonl")}
    tinted = [{**pool[q], "image_path": OUT10B / "images" / f"{pool[q]['scene_id']}.png"} for q in sel[arm]]
    shared = [{**pool95[q], "image_path": s6.image(pool95[q]["scene_id"])} for q in sel["shared"]]
    rows = tinted + shared
    missing = [r["qid"] for r in rows if not r["image_path"].exists()]
    assert not missing, f"{len(missing)} training images missing, e.g. {missing[:3]}; run `prepare`"
    assert len(tinted) == cfg["n_tinted_examples"] and len(rows) == 400 and len({r["qid"] for r in rows}) == 400
    return rows, want, sum(r["d"] for r in tinted)


def one_run(args, cfg, out, name, arm, seed, epochs, fp, ev, train=None, extra=None):
    plain, tinted, items = ev
    t0 = time.time()
    ad = SmolVLM2Adapter(cfg["dtype"], batch_size=cfg["eval_batch_size"], dry_run=args.dry_run, lora_r=cfg["lora_r"])
    rec = {"BANNER": BANNER, "fingerprint": fp, "dry_run": args.dry_run, "arm": arm, "seed": seed, "epochs": epochs, "model_id": MODEL_ID,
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
               **score_planted(plain, tinted, p.answers), env=s4.env_info() if not args.dry_run else {},
               wall_seconds=round(time.time() - t0, 1), complete=True)
    write_json_atomic(out / f"{name}.json", rec)
    ad.model = None
    del ad
    gc.collect()
    if not args.dry_run:
        s6._free()
    print(name, json.dumps({"cue_conflict": rec["cue"]["conflict_pct"], "cue_aligned": rec["cue"]["aligned_pct"], "gap": rec["cue"]["gap"],
                            "wall_s": rec["wall_seconds"]}), flush=True)


def analyse(out):
    cfg = config()
    runs = [json.loads(p.read_text()) for p in sorted(out.glob("run_*_ep*_seed*.json"))]
    frozen = json.loads((out / "frozen.json").read_text()) if (out / "frozen.json").exists() else None
    an = analyse_planted(runs, frozen, cfg)
    acc = {t: frozen["plain"]["by_template_pct"][t] for t in cfg["candidates"]}
    try:
        picks = choose_template(acc, cfg["candidates"], *cfg["template_range"], cfg["template_target"])
    except NoTemplate as e:                        # a dry run (stand-in accuracy 100) or a real re-measure outside the range: reported, not hidden
        picks = f"none in range ({e})"
    an["template_rule_check"] = {"frozen_untinted_plain_by_template": {**acc, "count_cs": frozen["plain"]["by_template_pct"]["count_cs"]},
                                 "rule_picks": picks, "used": cfg["template"]}
    an["dry_run"] = any(r["dry_run"] for r in runs)
    write_json_atomic(out / "analysis.json", an)
    md = summary_md(an) + f"\nTemplate rule re-measured on this run's frozen model: `{an['template_rule_check']}`\n"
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
            sys.exit("STOP: Stage 10b is a DRAFT (configs/stage10b.yaml active: false); it needs the owner's approval")
        c8.check_imports()
        s4.require_gpu(args)
    if args.cmd in ("prepare", "all"):
        cmd_prepare(args)
    if args.cmd == "check":
        check_images(cfg)
    if args.cmd in ("run", "all"):
        check_images(cfg)
        ev = load_eval(cfg)
        missing = [i["key"] for i in ev[2] if not Path(i["path"]).exists()]
        assert not missing, f"{len(missing)} eval images missing; run `prepare` first"
        fp = fingerprint(cfg, args)
        if real:
            s4.preflight(args)
            s4.login_hf()
        n = len(cfg["arms"]) * len(cfg["epochs_list"]) * len(cfg["seeds"])
        print(f"{BANNER}\neval items per run: {len(ev[2])}; seeds {cfg['seeds']}; epochs {cfg['epochs_list']}; {n} runs", flush=True)
        if not s6.done(out / "frozen.json", fp):
            one_run(args, cfg, out, "frozen", "frozen", None, None, fp, ev)
        for seed in cfg["seeds"]:
            for epochs in cfg["epochs_list"]:
                for arm in cfg["arms"]:
                    name = run_name(arm, epochs, seed)
                    if s6.done(out / f"{name}.json", fp):
                        print("skip (complete):", name)
                        continue
                    train, sel_sha, d1 = training_rows(cfg, arm, seed)
                    one_run(args, cfg, out, name, arm, seed, epochs, fp, ev, train=train,
                            extra={"n_train": len(train), "selection_sha256": sel_sha, "tinted_d1": d1, "train_batch": cfg["batch_size"], "lr": cfg["lr"]})
        write_run_meta(out, {"stage10b": cfg, "args": {k: str(v) for k, v in vars(args).items()}}, stage="10b-planted",
                       extra={"BANNER": BANNER, "fingerprint": fp})
    if args.cmd in ("analyse", "all"):
        analyse(out)


if __name__ == "__main__":
    main()
