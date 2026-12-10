"""Stage 8b GPU job (DEV / PILOT ONLY; PROTOCOL.md version 5 draft). Seven selectors (plain_random, matched_random, loss_hard_mining, diversity,
d0_only, sift_d030, sift_d100) x seeds 0-4, trained on the biased dev pool (1 epoch, lr 5e-5, 400 examples) and scored on the dev seen templates plus
the held-out template(s) of configs/stage8.yaml (compare_cx), originals only. The frozen model is scored once on the same items.
The test split is never read.

  python colab/stage8_selectors.py all --seeds 0-2 --out /kaggle/working/stage8_results_s1     # session 1: prepare, frozen, seeds 0-2
  python colab/stage8_selectors.py all --seeds 3-4 --out /kaggle/working/stage8_results_s2     # session 2: seeds 3-4
  python colab/stage8_selectors.py run --dry-run --out /tmp/s8                                 # CPU: stand-in predictions = truth

Every run writes its own file when it finishes; a rerun skips completed runs with the same fingerprint; nothing is dropped or re-seeded.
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


s6c = _load("stage6c_heldout", "colab/stage6c_heldout.py")      # loads Stage 4/6/6b first (CUDA / HF_HOME before torch)
s6, s4 = s6c.s6, s6c.s4

from siftvqa.config import load_config, sha256_file  # noqa: E402
from siftvqa.devdata import d1_report  # noqa: E402
from siftvqa.formats import write_json_atomic  # noqa: E402
from siftvqa.runmeta import write_run_meta  # noqa: E402
from siftvqa.selectorstudy import BANNER, analyse_selectors, summary_md  # noqa: E402
from siftvqa.splits import template_signature  # noqa: E402
from siftvqa.vlm_eval import conflict_report, held_out_conflict_report, plain_accuracy_report  # noqa: E402

MANIFESTS = ROOT / "data" / "manifests"
MANIFEST = MANIFESTS / "stage8_manifest.json"
S8 = s6.DEV / "stage8"
SEEN = ("count_cs", "exists_cs", "compare_shape")
REPEAT = {"matched_random": "matched_random", "sift_d030": "sa_d030", "sift_d100": "shortcut_aware"}     # Stage 6c names
DEFAULT_OUT = "/kaggle/working/stage8_results" if s4.ON_KAGGLE else str(ROOT / "runs" / "stage8")


def configs():
    return load_config(ROOT / "configs" / "stage8.yaml"), load_config(ROOT / "configs" / "dev.yaml")


def parse_seeds(text, cfg):
    if text is None:
        return list(cfg["seeds"])
    lo, _, hi = text.partition("-")
    seeds = list(range(int(lo), int(hi or lo) + 1))
    bad = [s for s in seeds if s not in cfg["seeds"]]
    if bad:
        raise SystemExit(f"seeds {bad} are not in the protocol seeds {cfg['seeds']}")
    return seeds


def load_eval(cfg):
    """-> (all rows, {template: held-out rows}, items): the dev seen-template originals plus the held-out template originals. No edit images."""
    seen = [r for r in s6.read_jsonl(s6.DEV / "eval.jsonl") if r["template"] in SEEN]
    cand = s6.read_jsonl(S8 / "eval_candidates.jsonl")
    held = {t: [r for r in cand if r["template"] == t] for t in cfg["held_out_templates"]}
    assert all(held.values()) and all("what_if_d" in r for rs in held.values() for r in rs), "held-out rows need their what-if score"
    rows = seen + [r for rs in held.values() for r in rs]
    return rows, held, [s4.eval_item(r["qid"], s6.image(r["scene_id"]), r, r["answer"]) for r in rows]


def training_rows(cfg, arm, seed):
    tag = f"r{round(cfg['study_rate'] * 100):02d}"
    pool = {r["qid"]: r for r in s6.read_jsonl(s6.DEV / f"pool_{tag}.jsonl")}
    path = S8 / f"selection_seed{seed}.json"
    want = json.loads(MANIFEST.read_text())["files_sha256"][f"selection_seed{seed}"]
    assert sha256_file(path) == want, f"{path} differs from the committed manifest; run `prepare`"
    rows = [{**pool[q], "image_path": s6.image(pool[q]["scene_id"])} for q in json.loads(path.read_text())[arm]]
    for t in cfg["held_out_templates"]:
        assert not any(r["signature"] == template_signature(t) for r in rows), "held-out combination in the training set"
    missing = [r["qid"] for r in rows if not r["image_path"].exists()]
    assert not missing, f"{len(missing)} training images missing, e.g. {missing[:3]}"
    return rows, want


def fingerprint(cfg, dcfg, args):
    paths = [s6.MANIFEST, MANIFESTS / "stage8a_manifest.json", MANIFEST]
    blob = json.dumps({"manifests": [json.loads(p.read_text())["files_sha256"] for p in paths], "pool_scores": json.loads(MANIFEST.read_text())["pool_scores_sha256"],
                       "cfg": cfg, "dev": dcfg, "dry": args.dry_run, "lora_r": args.lora_r}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def cmd_prepare(args):
    for cmd in (["scripts/build_dev.py", "--check", "--no-audit"], ["scripts/build_stage8a.py", "--check", "--no-audit"],
                ["scripts/build_stage8.py", "--check", "--no-audit"]):
        t0 = time.time()
        subprocess.run([sys.executable, *cmd], cwd=ROOT, check=True)
        print(f"{cmd[0]}: {time.time() - t0:.0f} s", flush=True)


def score_run(rows, held, norm, templates):
    """Per-run metrics from predictions: plain accuracy, trained-template conflict accuracy, held-out conflict accuracy per template."""
    conflict_items = {t: {r["qid"]: int(norm.get(r["qid"]) == r["answer"]) for r in rs if r["what_if_d"]} for t, rs in held.items()}
    return {"plain": plain_accuracy_report(rows, norm, templates[0]), "conflict": conflict_report([r for r in rows if r["template"] in SEEN], norm),
            "held_out": {t: held_out_conflict_report(rs, norm) for t, rs in held.items()}, "held_out_conflict_items": conflict_items}


def one_run(args, cfg, dcfg, out, name, arm, seed, fp, ev, train=None, extra=None):
    rows, held, items = ev
    res = dcfg["resolution"]
    keep = None
    t0, rec = time.time(), {"BANNER": BANNER, "fingerprint": fp, "dry_run": args.dry_run, "method": dcfg["method"], "resolution": res,
                            "arm": arm, "seed": seed, **(extra or {})}
    if args.dry_run:
        _raw, norm, spe = s4.dry_predict(items)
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
        keep = {} if getattr(args, "save_logprobs", True) else None
        norm, spe = s4.run_choice(model, proc, items, res, args.batch_size, keep=keep)
        del model
        s6._free()
    rec.update(env=s4.env_info(), **score_run(rows, held, norm, cfg["held_out_templates"]), sec_per_eval_item=round(spe, 4), n_eval_items=len(items),
               wall_seconds=round(time.time() - t0, 1), complete=True)
    write_json_atomic(out / f"preds_{name}.json", {"predictions": norm})                 # kept, not committed
    if getattr(args, "save_logprobs", True):                                             # owner rule 2026-12-10: yes/no margins for every yes/no eval item
        lp = keep if not args.dry_run else {i["key"]: {"yes": 0.0, "no": -1.0} for i in items if i["truth"] in ("yes", "no")}
        write_json_atomic(out / f"logps_{name}.json", {"logps": {k: {a: round(v, 4) for a, v in d.items()} for k, d in lp.items()},
                                                       "yes_minus_no": {k: round(d["yes"] - d["no"], 4) for k, d in lp.items()}})
    write_json_atomic(out / f"{name}.json", rec)
    t = cfg["held_out_templates"][0]
    print(name, json.dumps({"heldout_conflict_pct": rec["held_out"][t]["conflict_pct"], "plain_seen": rec["plain"]["seen_pct"], "wall_s": rec["wall_seconds"]}), flush=True)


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
    print(f"{BANNER}\neval items per run: {len(items)} ({len(rows)} originals; conflict items "
          f"{ {t: sum(r['what_if_d'] for r in rs) for t, rs in held.items()} }); seeds {seeds}; {len(plan)} runs", flush=True)
    if not args.dry_run:
        s4.preflight(args)
        s4.login_hf()
    if cfg["seeds"][0] in seeds and not s6.done(out / "frozen.json", fp):
        one_run(args, cfg, dcfg, out, "frozen", "frozen", None, fp, ev)
    for n, (arm, seed) in enumerate(plan, 1):
        name = f"run_{arm}_seed{seed}"
        if s6.done(out / f"{name}.json", fp):
            print("skip (complete):", name)
            continue
        train, sel_sha = training_rows(cfg, arm, seed)
        one_run(args, cfg, dcfg, out, name, arm, seed, fp, ev, train=train,
                extra={"n_train": len(train), "selection_sha256": sel_sha, "selected_d1": d1_report(train), "epochs": cfg["epochs"],
                       "train_batch": cfg["batch_size"], "lr": cfg["lr"]})
        print(f"[{n}/{len(plan)}]", flush=True)
    write_run_meta(out, {"stage8": cfg, "dev": dcfg, "args": {k: str(v) for k, v in vars(args).items()}}, stage="8b-selectors",
                   extra={"BANNER": BANNER, "fingerprint": fp})


def run_analysis(runs_dir, dest=None):
    """Needs every arm x seed (merge the session folders into one directory first). Refuses otherwise."""
    cfg, _ = configs()
    runs_dir, dest = Path(runs_dir), Path(dest or runs_dir)
    runs = [json.loads(p.read_text()) for p in sorted(runs_dir.glob("run_*_seed*.json"))]
    frozen = json.loads((runs_dir / "frozen.json").read_text()) if (runs_dir / "frozen.json").exists() else None
    prior = {(r["arm"], r["seed"]): r for r in (json.loads(p.read_text()) for p in sorted((ROOT / "reports" / "stage6c").glob("run_*_seed*.json")))}
    sel = json.loads((ROOT / "reports" / "stage8" / "selection_report.json").read_text())
    an = analyse_selectors(runs, frozen, cfg, selection_report=sel, prior_runs=prior, repeat_names=REPEAT)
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
    ap.add_argument("--seeds", default=None, help="inclusive range, e.g. 0-2 (default: all)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--skip-version-check", action="store_true")
    ap.add_argument("--dtype", default="auto", choices=["auto", "fp16", "bf16"])
    ap.add_argument("--load-4bit", action="store_true")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=16, help="inference batch size")
    ap.add_argument("--no-save-logprobs", action="store_true", help="owner rule: yes/no log-probs of every eval item are saved by default")
    args = ap.parse_args()
    args.save_logprobs = not args.no_save_logprobs
    if args.cmd in ("run", "all"):
        s4.require_gpu(args)
    steps = ["prepare", "run"] if args.cmd == "all" else [args.cmd]          # `all` does not analyse: it needs both sessions
    for step in steps:
        {"prepare": cmd_prepare, "run": cmd_run, "analyse": lambda a: run_analysis(a.out)}[step](args)


if __name__ == "__main__":
    main()
