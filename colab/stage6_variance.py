"""Stage 6 GPU job (DEV / PILOT ONLY): frozen reference, then matched_random and shortcut_aware x 3 seeds trained on
the biased dev pool and scored on the dev eval set. The test split is never read.

  python colab/stage6_variance.py all --out /kaggle/working/stage6_results      # prepare, run, analyse
  python colab/stage6_variance.py run --dry-run --out /tmp/s6                   # CPU: stand-in predictions = truth

Every run writes its own file as soon as it finishes; a rerun skips completed runs with the same fingerprint.
No run is ever dropped: analysis refuses to run unless every arm x seed is present.
"""
import argparse
import hashlib
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

_spec = importlib.util.spec_from_file_location("stage4", ROOT / "colab" / "stage4_feasibility.py")
s4 = importlib.util.module_from_spec(_spec)           # sets CUDA_VISIBLE_DEVICES / HF_HOME on Kaggle before torch
_spec.loader.exec_module(s4)

from siftvqa.config import load_config, sha256_file  # noqa: E402
from siftvqa.devdata import d1_report  # noqa: E402
from siftvqa.edits import joint_correct  # noqa: E402
from siftvqa.formats import write_json_atomic  # noqa: E402
from siftvqa.runmeta import write_run_meta  # noqa: E402
from siftvqa.splits import template_signature  # noqa: E402
from siftvqa.variance import BANNER, analyse, summary_md  # noqa: E402
from siftvqa.vlm_eval import conflict_report, joint_report, plain_accuracy_report  # noqa: E402

DEV = ROOT / "data" / "dev"
MANIFEST = ROOT / "data" / "manifests" / "stage6_dev_manifest.json"
DEFAULT_OUT = "/kaggle/working/stage6_results" if s4.ON_KAGGLE else str(ROOT / "runs" / "stage6")


def read_jsonl(p):
    return [json.loads(line) for line in open(p)]


def image(scene_id):
    return DEV / "images" / f"{scene_id}.png"


def load_eval(dcfg):
    rows = read_jsonl(DEV / "eval.jsonl")
    edits = [{**e, "relevant_image": image(e["relevant_scene"]), "irrelevant_image": image(e["irrelevant_scene"])}
             for e in read_jsonl(DEV / "eval_edits.jsonl")]
    items = [s4.eval_item(r["qid"], image(r["scene_id"]), r, r["answer"]) for r in rows]
    items += s4.edit_items(edits, {r["qid"]: r for r in rows})
    return rows, edits, items


def training_rows(dcfg, arm, seed):
    """The selected examples of one arm and seed from the biased pool at the study rate, with image paths."""
    tag = f"r{round(dcfg['study_rate'] * 100):02d}"
    pool = {r["qid"]: r for r in read_jsonl(DEV / f"pool_{tag}.jsonl")}
    path = DEV / f"selection_{tag}_seed{seed}.json"
    qids = json.loads(path.read_text())[arm]
    rows = [{**pool[q], "image_path": image(pool[q]["scene_id"])} for q in qids]
    held = template_signature(dcfg["held_out_template"])
    assert not any(r["signature"] == held for r in rows), "held-out combination in the training set"
    missing = [r["qid"] for r in rows if not r["image_path"].exists()]
    assert not missing, f"{len(missing)} training images missing, e.g. {missing[:3]}"
    return rows, sha256_file(path)


def score(rows, edits, norm, held):
    held_edits = [e for e in edits if e["template"] == held]
    return {"plain": plain_accuracy_report(rows, norm, held), "joint": joint_report(edits, norm, held),
            "conflict": conflict_report(rows, norm),
            "joint_items": {e["qid"]: joint_correct(norm.get(e["qid"]), norm.get(e["relevant_scene"]),
                                                    norm.get(e["irrelevant_scene"]), e["answers"]) for e in held_edits}}


def fingerprint(dcfg, args):
    blob = json.dumps({"manifest": json.loads(MANIFEST.read_text())["files_sha256"], "cfg": dcfg,
                       "dry": args.dry_run, "lora_r": args.lora_r}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def done(path, fp):
    if not path.exists():
        return False
    j = json.loads(path.read_text())
    if j.get("fingerprint") != fp:
        raise SystemExit(f"{path} comes from a different data/config (fingerprint {j.get('fingerprint')} != {fp}). "
                         "Use a new --out directory; results are never overwritten.")
    return bool(j.get("complete"))


def cmd_prepare(args, dcfg):
    """Rebuild the dev data on CPU and require byte-identical hashes with the committed manifest."""
    subprocess.run([sys.executable, "scripts/build_dev.py", "--check", "--no-audit"], cwd=ROOT, check=True)


def cmd_run(args, dcfg):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    held, res, method = dcfg["held_out_template"], dcfg["resolution"], dcfg["method"]
    rows, edits, items = load_eval(dcfg)
    missing = [i["key"] for i in items if not Path(i["path"]).exists()]
    assert not missing, f"{len(missing)} eval images missing; run `prepare` first"
    fp = fingerprint(dcfg, args)
    plan = [(arm, seed) for seed in dcfg["seeds"] for arm in dcfg["arms"]]
    print(f"{BANNER}\neval items per run: {len(items)} ({len(rows)} originals, {len(edits)} paired); runs: {plan}", flush=True)
    if not args.dry_run:
        s4.preflight(args)
        s4.login_hf()

    def finish(path, extra, norm, spe, t0):
        rec = {"BANNER": BANNER, "fingerprint": fp, "dry_run": args.dry_run, "method": method, "resolution": res,
               "env": s4.env_info(), **extra, **score(rows, edits, norm, held), "sec_per_eval_item": round(spe, 4),
               "n_eval_items": len(items), "wall_seconds": round(time.time() - t0, 1), "complete": True}
        write_json_atomic(out / f"preds_{path.stem}.json", norm)       # per-item predictions: kept, not committed
        write_json_atomic(path, rec)
        print(path.name, json.dumps({"joint_heldout": rec["joint"]["held_out"], "plain_heldout": rec["plain"]["held_out_pct"]}), flush=True)

    path = out / "frozen.json"
    if not done(path, fp):
        t0 = time.time()
        if args.dry_run:
            _raw, norm, spe = s4.dry_predict(items)
        else:
            model, proc, dtype = s4.load_model(args)
            _raw, norm, spe = s4.predict(model, proc, items, res, args.batch_size, method)
            del model
            _free()
        finish(path, {"arm": "frozen", "seed": None}, norm, spe, t0)

    for arm, seed in plan:
        path = out / f"run_{arm}_seed{seed}.json"
        if done(path, fp):
            print("skip (complete):", path.name)
            continue
        t0 = time.time()
        train, sel_sha = training_rows(dcfg, arm, seed)
        extra = {"arm": arm, "seed": seed, "n_train": len(train), "selection_sha256": sel_sha, "selected_d1": d1_report(train),
                 "epochs": dcfg["epochs"], "train_batch": dcfg["batch_size"], "lr": dcfg["lr"]}
        if args.dry_run:
            _raw, norm, spe = s4.dry_predict(items)
        else:
            s4.seed_all(seed)                                    # LoRA init, dropout, shuffling
            model, proc, dtype = s4.load_model(args, for_training=True)
            tr = s4.train_steps(model, proc, dtype, train, res, dcfg["batch_size"], dcfg["epochs"], dcfg["lr"], seed=seed, method=method)
            n10 = min(10, len(tr["losses"]))
            extra.update(steps=tr["steps"], train_seconds=round(tr["seconds"], 1), dtype=s4.dtype_name(dtype),
                         lora=s4.lora_report(model), loss_first10=round(sum(tr["losses"][:n10]) / n10, 4),
                         loss_last10=round(sum(tr["losses"][-n10:]) / n10, 4))
            _raw, norm, spe = s4.predict(model, proc, items, res, args.batch_size, method)
            del model
            _free()
        finish(path, extra, norm, spe, t0)
    write_run_meta(out, {"dev": dcfg, "args": {k: str(v) for k, v in vars(args).items()}}, stage="6-variance",
                   extra={"BANNER": BANNER, "fingerprint": fp})


def _free():
    import gc

    import torch
    gc.collect()
    torch.cuda.empty_cache()


def run_analysis(out, dcfg, dest=None):
    """Read the per-run files in `out`; write analysis.json and summary.md into `dest` (default: `out`)."""
    out, dest = Path(out), Path(dest or out)
    runs = [json.loads(p.read_text()) for p in sorted(out.glob("run_*_seed*.json")) if p.name != "run_meta.json"]
    frozen = json.loads((out / "frozen.json").read_text()) if (out / "frozen.json").exists() else None
    st3 = json.loads((ROOT / "reports" / "stage3_edits.json").read_text())            # pair counts only, no test scoring
    n_test = load_config(ROOT / "configs" / "splits.yaml")["n_test_scenes"]
    n_pairs = n_test - st3["n_without_valid_pair"]["compare_cs"]
    steps = [r for r in runs if r.get("steps")]
    cost = None
    if steps and frozen:
        cost = {"sec_per_step": sum(r["train_seconds"] for r in steps) / sum(r["steps"] for r in steps),
                "batch": dcfg["batch_size"], "n_train": steps[0]["n_train"], "epochs": dcfg["epochs"],
                "sec_per_eval": frozen["sec_per_eval_item"], "eval_items_per_500_scenes": 7266}
    an = analyse(runs, frozen, dcfg["arms"], dcfg["seeds"], n_pairs, n_pairs / n_test, cost)
    an["dry_run"] = any(r["dry_run"] for r in runs)
    dest.mkdir(parents=True, exist_ok=True)
    write_json_atomic(dest / "analysis.json", an)
    md = summary_md(an)
    if an["dry_run"]:
        md = "**DRY RUN: stand-in predictions equal the true answers. No model was run.**\n\n" + md
    (dest / "summary.md").write_text(md)
    print(md)


def cmd_analyse(args, dcfg):
    run_analysis(args.out, dcfg)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["prepare", "run", "analyse", "all"])
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--skip-version-check", action="store_true")
    ap.add_argument("--dtype", default="auto", choices=["auto", "fp16", "bf16"])
    ap.add_argument("--load-4bit", action="store_true")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=16, help="inference batch size")
    args = ap.parse_args()
    dcfg = load_config(ROOT / "configs" / "dev.yaml")
    if args.cmd in ('run', 'all'):
        s4.require_gpu(args)
    steps = ["prepare", "run", "analyse"] if args.cmd == "all" else [args.cmd]
    for s in steps:
        {"prepare": cmd_prepare, "run": cmd_run, "analyse": cmd_analyse}[s](args, dcfg)


if __name__ == "__main__":
    main()
