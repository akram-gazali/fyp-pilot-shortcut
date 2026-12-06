"""Stage 6b GPU job (DEV / PILOT ONLY): d=1 dose sweep with the 1-epoch, lr 5e-5 configuration, 5 seeds, on the
Stage 6 dev split. The test split is never read. The frozen-model reference is the committed Stage 6 one.

  python colab/stage6b_dose.py all --out /kaggle/working/stage6b_results      # prepare, run, analyse
  python colab/stage6b_dose.py run --dry-run --out /tmp/s6b                   # CPU: stand-in predictions = truth

Runs go seed by seed (all four arms), each writes its own file when it finishes, a rerun skips completed runs with
the same fingerprint, and no run is dropped: analysis refuses to run unless every arm x seed is present.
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


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


s6 = _load("stage6", "colab/stage6_variance.py")      # loads the Stage 4 script first (CUDA / HF_HOME before torch)
s4 = s6.s4

from siftvqa.config import load_config, sha256_file  # noqa: E402
from siftvqa.devdata import d1_report  # noqa: E402
from siftvqa.diagnostics import count_conflict_errors, relevant_edit_yesno  # noqa: E402
from siftvqa.formats import write_json_atomic  # noqa: E402
from siftvqa.runmeta import write_run_meta  # noqa: E402
from siftvqa.splits import template_signature  # noqa: E402
from siftvqa.variance import BANNER, analyse_dose, dose_summary_md  # noqa: E402

DEV = s6.DEV
MANIFEST = ROOT / "data" / "manifests" / "stage6b_manifest.json"
FROZEN = ROOT / "reports" / "stage6" / "frozen.json"
DEFAULT_OUT = "/kaggle/working/stage6b_results" if s4.ON_KAGGLE else str(ROOT / "runs" / "stage6b")


def configs():
    return load_config(ROOT / "configs" / "stage6b.yaml"), load_config(ROOT / "configs" / "dev.yaml")


def load_eval(dcfg):
    """All dev originals plus the held-out edit images only."""
    rows, edits, _ = s6.load_eval(dcfg)
    held = [e for e in edits if e["template"] == dcfg["held_out_template"]]
    items = [s4.eval_item(r["qid"], s6.image(r["scene_id"]), r, r["answer"]) for r in rows]
    items += s4.edit_items(held, {r["qid"]: r for r in rows})
    return rows, held, items


def training_rows(cfg, dcfg, arm, seed):
    tag = f"r{round(cfg['study_rate'] * 100):02d}"
    pool = {r["qid"]: r for r in s6.read_jsonl(DEV / f"pool_{tag}.jsonl")}
    path = DEV / "stage6b" / f"selection_seed{seed}.json"
    want = json.loads(MANIFEST.read_text())["files_sha256"][f"selection_seed{seed}"]
    assert sha256_file(path) == want, f"{path} differs from the committed manifest; run `prepare`"
    rows = [{**pool[q], "image_path": s6.image(pool[q]["scene_id"])} for q in json.loads(path.read_text())[arm]]
    held = template_signature(dcfg["held_out_template"])
    assert not any(r["signature"] == held for r in rows), "held-out combination in the training set"
    missing = [r["qid"] for r in rows if not r["image_path"].exists()]
    assert not missing, f"{len(missing)} training images missing, e.g. {missing[:3]}"
    return rows, want


def fingerprint(cfg, dcfg, args):
    blob = json.dumps({"stage6": json.loads(s6.MANIFEST.read_text())["files_sha256"],
                       "stage6b": json.loads(MANIFEST.read_text())["files_sha256"], "cfg": cfg, "dev": dcfg,
                       "dry": args.dry_run, "lora_r": args.lora_r}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def cmd_prepare(args):
    for cmd in (["scripts/build_dev.py", "--check", "--no-audit"], ["scripts/build_stage6b.py", "--check", "--no-audit"]):
        t0 = time.time()
        subprocess.run([sys.executable, *cmd], cwd=ROOT, check=True)
        print(f"{cmd[0]}: {time.time() - t0:.0f} s", flush=True)


def cmd_run(args):
    cfg, dcfg = configs()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    held, res, method = dcfg["held_out_template"], dcfg["resolution"], dcfg["method"]
    assert method == "choice"
    rows, edits, items = load_eval(dcfg)
    missing = [i["key"] for i in items if not Path(i["path"]).exists()]
    assert not missing, f"{len(missing)} eval images missing; run `prepare` first"
    fp = fingerprint(cfg, dcfg, args)
    plan = [(arm, seed) for seed in cfg["seeds"] for arm in cfg["arms"]]
    print(f"{BANNER}\neval items per run: {len(items)} ({len(rows)} originals, {len(edits)} held-out pairs); {len(plan)} runs", flush=True)
    if not args.dry_run:
        s4.preflight(args)
        s4.login_hf()
    for n, (arm, seed) in enumerate(plan, 1):
        path = out / f"run_{arm}_seed{seed}.json"
        if s6.done(path, fp):
            print("skip (complete):", path.name)
            continue
        t0 = time.time()
        train, sel_sha = training_rows(cfg, dcfg, arm, seed)
        rec = {"BANNER": BANNER, "fingerprint": fp, "dry_run": args.dry_run, "method": method, "resolution": res,
               "arm": arm, "seed": seed, "n_train": len(train), "selection_sha256": sel_sha, "selected_d1": d1_report(train),
               "epochs": cfg["epochs"], "train_batch": cfg["batch_size"], "lr": cfg["lr"]}
        logps = {}
        if args.dry_run:
            _raw, norm, spe = s4.dry_predict(items)
            logps = {i["key"]: {a: (0.0 if a == i["truth"] else -1.0) for a in ("yes", "no")} for i in items if i["truth"] in ("yes", "no")}
        else:
            s4.seed_all(seed)                                    # LoRA init, dropout, shuffling
            model, proc, dtype = s4.load_model(args, for_training=True)
            tr = s4.train_steps(model, proc, dtype, train, res, cfg["batch_size"], cfg["epochs"], cfg["lr"], seed=seed, method=method)
            n10 = min(10, len(tr["losses"]))
            rec.update(steps=tr["steps"], train_seconds=round(tr["seconds"], 1), dtype=s4.dtype_name(dtype), lora=s4.lora_report(model),
                       loss_first10=round(sum(tr["losses"][:n10]) / n10, 4), loss_last10=round(sum(tr["losses"][-n10:]) / n10, 4))
            norm, spe = s4.run_choice(model, proc, items, res, args.batch_size, keep=logps)
            del model
            s6._free()
        rec.update(env=s4.env_info(), **s6.score(rows, edits, norm, held),
                   diagnostics={"relevant_edit": relevant_edit_yesno(edits, norm, logps, held),
                                "count_conflict": count_conflict_errors(rows, norm)},
                   sec_per_eval_item=round(spe, 4), n_eval_items=len(items), wall_seconds=round(time.time() - t0, 1), complete=True)
        write_json_atomic(out / f"preds_{path.stem}.json", {"predictions": norm, "yesno_logprobs": logps})   # kept, not committed
        write_json_atomic(path, rec)
        print(f"[{n}/{len(plan)}]", path.name, json.dumps({"joint_heldout": rec["joint"]["held_out"]["joint_pct"],
              "plain_seen": rec["plain"]["seen_pct"], "wall_s": rec["wall_seconds"]}), flush=True)
    write_run_meta(out, {"stage6b": cfg, "dev": dcfg, "args": {k: str(v) for k, v in vars(args).items()}}, stage="6b-dose",
                   extra={"BANNER": BANNER, "fingerprint": fp})


def run_analysis(runs_dir, dest=None, frozen_path=FROZEN):
    """Read the per-run files in `runs_dir`; write analysis.json and summary.md into `dest` (default: `runs_dir`)."""
    cfg, dcfg = configs()
    runs_dir, dest = Path(runs_dir), Path(dest or runs_dir)
    runs = [json.loads(p.read_text()) for p in sorted(runs_dir.glob("run_*_seed*.json"))]
    frozen = json.loads(Path(frozen_path).read_text())
    st3 = json.loads((ROOT / "reports" / "stage3_edits.json").read_text())            # pair counts only, no test scoring
    n_pairs = load_config(ROOT / "configs" / "splits.yaml")["n_test_scenes"] - st3["n_without_valid_pair"]["compare_cs"]
    stage6 = json.loads((ROOT / "reports" / "stage6" / "analysis.json").read_text())["metrics"]["joint_heldout"]["sigma_seed_pooled"]
    an = analyse_dose(runs, frozen, cfg, n_pairs, previous_sd=stage6)
    an["dry_run"] = any(r["dry_run"] for r in runs)
    dest.mkdir(parents=True, exist_ok=True)
    write_json_atomic(dest / "analysis.json", an)
    md = dose_summary_md(an)
    if an["dry_run"]:
        md = "**DRY RUN: stand-in predictions equal the true answers. No model was run.**\n\n" + md
    (dest / "summary.md").write_text(md)
    print(md)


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
    if args.cmd in ('run', 'all'):
        s4.require_gpu(args)
    for step in ["prepare", "run", "analyse"] if args.cmd == "all" else [args.cmd]:
        {"prepare": cmd_prepare, "run": cmd_run, "analyse": lambda a: run_analysis(a.out)}[step](args)


if __name__ == "__main__":
    main()
