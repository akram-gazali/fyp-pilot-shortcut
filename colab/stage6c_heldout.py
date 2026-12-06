"""Stage 6c GPU job (DEV / PILOT ONLY): option (a) dev check. matched_random, sa_d030 and shortcut_aware x 5 seeds, the Stage 6b
training sets and settings, scored on the dev seen templates plus the new held-out template compare_cx (primary: held-out conflict
accuracy). The frozen model is rerun on the same evaluation. The test split is never read.

  python colab/stage6c_heldout.py all --out /kaggle/working/stage6c_results      # prepare, run, analyse
  python colab/stage6c_heldout.py run --dry-run --out /tmp/s6c                   # CPU: stand-in predictions = truth

Every run writes its own file when it finishes; a rerun skips completed runs with the same fingerprint; nothing is dropped.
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

_spec = importlib.util.spec_from_file_location("stage6b_dose", ROOT / "colab" / "stage6b_dose.py")
s6b = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s6b)
s6, s4 = s6b.s6, s6b.s4

from siftvqa.config import load_config  # noqa: E402
from siftvqa.devdata import d1_report  # noqa: E402
from siftvqa.diagnostics import auc, count_conflict_errors, relevant_edit_yesno  # noqa: E402
from siftvqa.formats import write_json_atomic  # noqa: E402
from siftvqa.heldout import BANNER, analyse_heldout, summary_md  # noqa: E402
from siftvqa.runmeta import write_run_meta  # noqa: E402
from siftvqa.vlm_eval import held_out_conflict_report  # noqa: E402

DEV = s6.DEV
OUT6C = DEV / "stage6c"
MANIFEST = ROOT / "data" / "manifests" / "stage6c_manifest.json"
SEEN = ("count_cs", "exists_cs", "compare_shape")
DEFAULT_OUT = "/kaggle/working/stage6c_results" if s4.ON_KAGGLE else str(ROOT / "runs" / "stage6c")


def configs():
    return load_config(ROOT / "configs" / "stage6c.yaml"), load_config(ROOT / "configs" / "dev.yaml")


def load_eval(cfg, dcfg):
    """Seen-template originals (Stage 6 dev eval) + compare_cx originals + the images of their paired edits."""
    seen = [r for r in s6.read_jsonl(DEV / "eval.jsonl") if r["template"] in SEEN]
    cx = s6.read_jsonl(OUT6C / "eval_cx.jsonl")
    edits = [{**e, "relevant_image": s6.image(e["relevant_scene"]), "irrelevant_image": s6.image(e["irrelevant_scene"])}
             for e in s6.read_jsonl(OUT6C / "eval_cx_edits.jsonl")]
    rows = seen + cx
    items = [s4.eval_item(r["qid"], s6.image(r["scene_id"]), r, r["answer"]) for r in rows]
    items += s4.edit_items(edits, {r["qid"]: r for r in rows})
    return rows, cx, edits, items


def fingerprint(cfg, dcfg, args):
    blob = json.dumps({"stage6": json.loads(s6.MANIFEST.read_text())["files_sha256"], "stage6b": json.loads(s6b.MANIFEST.read_text())["files_sha256"],
                       "stage6c": json.loads(MANIFEST.read_text())["files_sha256"], "cfg": cfg, "dry": args.dry_run, "lora_r": args.lora_r}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def cmd_prepare(args):
    for cmd in (["scripts/build_dev.py", "--check", "--no-audit"], ["scripts/build_stage6b.py", "--check", "--no-audit"],
                ["scripts/build_stage6c.py", "--check", "--no-audit"]):
        t0 = time.time()
        subprocess.run([sys.executable, *cmd], cwd=ROOT, check=True)
        print(f"{cmd[0]}: {time.time() - t0:.0f} s", flush=True)


def extras(rows, cx, edits, norm, logps, held):
    """Per-run records beyond the standard score: held-out conflict accuracy (primary), its per-item correctness for the paired
    analysis, the yes/no margin diagnostics and the count error directions."""
    conflict = [r for r in cx if r["what_if_d"]]
    margins = [(logps[r["qid"]]["yes"] - logps[r["qid"]]["no"], r["answer"]) for r in cx if r["qid"] in logps]
    diag = {"relevant_edit": relevant_edit_yesno(edits, norm, logps, held),
            "count_conflict": count_conflict_errors([r for r in rows if r["template"] == "count_cs"], norm),
            "original_auc": None if not margins else auc([m for m, t in margins if t == "yes"], [m for m, t in margins if t == "no"])}
    return {"held_out_conflict": held_out_conflict_report(cx, norm), "diagnostics": diag,
            "held_out_conflict_items": {r["qid"]: int(norm.get(r["qid"]) == r["answer"]) for r in conflict}}


def one_run(args, cfg, dcfg, out, name, arm, seed, fp, ev, train=None, extra=None):
    rows, cx, edits, items = ev
    held, res = cfg["held_out_template"], dcfg["resolution"]
    t0, rec, logps = time.time(), {"BANNER": BANNER, "fingerprint": fp, "dry_run": args.dry_run, "method": dcfg["method"], "resolution": res,
                                   "arm": arm, "seed": seed, **(extra or {})}, {}
    if args.dry_run:
        _raw, norm, spe = s4.dry_predict(items)
        logps = {i["key"]: {a: (0.0 if a == i["truth"] else -1.0) for a in ("yes", "no")} for i in items if i["truth"] in ("yes", "no")}
    else:
        if train is not None:
            s4.seed_all(seed)
            model, proc, dtype = s4.load_model(args, for_training=True)
            tr = s4.train_steps(model, proc, dtype, train, res, cfg["batch_size"], cfg["epochs"], cfg["lr"], seed=seed, method=dcfg["method"])
            n10 = min(10, len(tr["losses"]))
            rec.update(steps=tr["steps"], train_seconds=round(tr["seconds"], 1), dtype=s4.dtype_name(dtype), lora=s4.lora_report(model),
                       loss_first10=round(sum(tr["losses"][:n10]) / n10, 4), loss_last10=round(sum(tr["losses"][-n10:]) / n10, 4))
        else:
            model, proc, dtype = s4.load_model(args)
        norm, spe = s4.run_choice(model, proc, items, res, args.batch_size, keep=logps)
        del model
        s6._free()
    rec.update(env=s4.env_info(), **s6.score(rows, edits, norm, held), **extras(rows, cx, edits, norm, logps, held),
               sec_per_eval_item=round(spe, 4), n_eval_items=len(items), wall_seconds=round(time.time() - t0, 1), complete=True)
    write_json_atomic(out / f"preds_{name}.json", {"predictions": norm, "yesno_logprobs": logps})       # kept, not committed
    write_json_atomic(out / f"{name}.json", rec)
    print(name, json.dumps({"primary_conflict_pct": rec["held_out_conflict"]["conflict_pct"], "plain_seen": rec["plain"]["seen_pct"],
                            "wall_s": rec["wall_seconds"]}), flush=True)


def cmd_run(args):
    cfg, dcfg = configs()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ev = load_eval(cfg, dcfg)
    items = ev[3]
    missing = [i["key"] for i in items if not Path(i["path"]).exists()]
    assert not missing, f"{len(missing)} eval images missing; run `prepare` first"
    fp = fingerprint(cfg, dcfg, args)
    plan = [(arm, seed) for seed in cfg["seeds"] for arm in cfg["arms"]]
    print(f"{BANNER}\neval items per run: {len(items)} ({len(ev[0])} originals, {len(ev[2])} held-out pairs); frozen + {len(plan)} runs", flush=True)
    if not args.dry_run:
        s4.preflight(args)
        s4.login_hf()
    if not s6.done(out / "frozen.json", fp):
        one_run(args, cfg, dcfg, out, "frozen", "frozen", None, fp, ev)
    for n, (arm, seed) in enumerate(plan, 1):
        name = f"run_{arm}_seed{seed}"
        if s6.done(out / f"{name}.json", fp):
            print("skip (complete):", name)
            continue
        train, sel_sha = s6b.training_rows(cfg, dcfg, arm, seed)
        one_run(args, cfg, dcfg, out, name, arm, seed, fp, ev, train=train,
                extra={"n_train": len(train), "selection_sha256": sel_sha, "selected_d1": d1_report(train), "epochs": cfg["epochs"],
                       "train_batch": cfg["batch_size"], "lr": cfg["lr"]})
        print(f"[{n}/{len(plan)}]", flush=True)
    write_run_meta(out, {"stage6c": cfg, "dev": dcfg, "args": {k: str(v) for k, v in vars(args).items()}}, stage="6c-heldout",
                   extra={"BANNER": BANNER, "fingerprint": fp})


def run_analysis(runs_dir, dest=None):
    cfg, dcfg = configs()
    runs_dir, dest = Path(runs_dir), Path(dest or runs_dir)
    runs = [json.loads(p.read_text()) for p in sorted(runs_dir.glob("run_*_seed*.json"))]
    frozen = json.loads((runs_dir / "frozen.json").read_text()) if (runs_dir / "frozen.json").exists() else None
    prior = {(r["arm"], r["seed"]): r for r in (json.loads(p.read_text()) for p in sorted((ROOT / "reports" / "stage6b").glob("run_*_seed*.json")))}
    rate = json.loads((ROOT / "reports" / "stage6b" / "followup.json").read_text())["applicability"]["compare_cs_what_if"]["either_differs_pct"] / 100
    an = analyse_heldout(runs, frozen, cfg, rate, prior_runs=prior)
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
