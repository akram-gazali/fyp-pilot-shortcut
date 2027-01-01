"""Stage 12B GPU job (DEV / PILOT ONLY; PROTOCOL.md "Stage 12", amendment 2). SmolVLM2: the frozen model once and four training arms x three
seeds, each evaluated on stage12b_eval, the stage12_dev recalibration scenes, the 1,500 seen-template dev items and the grey image.
stage12_test is never read: prepare rebuilds stage12_dev only.

  python colab/stage12b_pairs.py prepare                  # CPU: rebuild the data and check the committed hashes
  python colab/stage12b_pairs.py run --out O              # GPU; resumable, one scores file per run
  python colab/stage12b_pairs.py run --out O --resume-from DIR   # also reuse finished runs of an earlier session found under DIR
  python colab/stage12b_pairs.py analyse --out O          # CPU
  python colab/stage12b_pairs.py run --dry-run --out O    # CPU stand-in (predictions follow the truth)

A real run is refused while configs/stage12b.yaml says active: false."""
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


job = _load("stage12a_frozen", "colab/stage12a_frozen.py")          # loads Stage 4 first (CUDA / HF_HOME before torch)
s4 = job.s4

from siftvqa import stage12b as an12b  # noqa: E402
from siftvqa import stage12bdata as b12  # noqa: E402
from siftvqa import stage12data as s12  # noqa: E402
from siftvqa.stage12a import blank_key  # noqa: E402
from siftvqa.config import load_config, sha256_file  # noqa: E402
from siftvqa.eval_shortcuts import load_eval_shortcuts  # noqa: E402
from siftvqa.formats import write_json_atomic  # noqa: E402
from siftvqa.scene import render  # noqa: E402

DATA = ROOT / "data" / "stage12b"
IMG = DATA / "images"
DEV = DATA / "dev"                                                   # stage12_dev, rebuilt here; never stage12_test
RETENTION = ROOT / "data" / "dev"
MANIFEST = ROOT / "data" / "manifests" / "stage12b_manifest.json"
MANIFEST_12A = ROOT / "data" / "manifests" / "stage12a_manifest.json"
DEFAULT_OUT = "/kaggle/working/stage12b_results" if s4.ON_KAGGLE else str(ROOT / "runs" / "stage12b")
SEEN = ("count_cs", "exists_cs", "compare_shape")
JOB_REV = 1


def config():
    return load_config(ROOT / "configs" / "stage12b.yaml")


def read(name):
    path = DATA / f"{name}.jsonl"
    want = json.loads(MANIFEST.read_text())["files_sha256"][name]
    if not path.exists() or sha256_file(path) != want:
        sys.exit(f"STOP: {path} is missing or differs from the committed manifest; run `prepare`")
    return s4.read_jsonl(path)


def build_stage12_dev():
    """stage12_dev alone (12A builds it before test, so it needs no test scene), checked against the 12A manifest."""
    cfg, gcfg = (load_config(ROOT / "configs" / n) for n in ("stage12a.yaml", "generator.yaml"))
    want = json.loads(MANIFEST_12A.read_text())
    what_if = load_eval_shortcuts(ROOT / "configs" / "eval_shortcuts.yaml")
    scenes, rows, _edits, edited = s12.build_split("dev", cfg, gcfg, what_if, set(want["redrawn_against_earlier"]))
    (DEV / "images").mkdir(parents=True, exist_ok=True)
    for name, data in (("scenes_dev", [*scenes, *edited]), ("questions_dev", rows)):
        path = DEV / f"{name}.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in data))
        if sha256_file(path) != want["files_sha256"][name]:
            sys.exit(f"STOP: {name} differs from the Stage 12A manifest")
    for sc in scenes:
        render(sc).save(DEV / "images" / f"{sc['scene_id']}.png")


def dev_rows():
    path = DEV / "questions_dev.jsonl"
    if not path.exists() or sha256_file(path) != json.loads(MANIFEST_12A.read_text())["files_sha256"]["questions_dev"]:
        sys.exit(f"STOP: {path} is missing or differs from the Stage 12A manifest; run `prepare`")
    return [r for r in s4.read_jsonl(path) if r["kind"] == "w_more"]


def retention_rows():
    want = json.loads((ROOT / "data" / "manifests" / "stage6_dev_manifest.json").read_text())["files_sha256"]["eval"]
    path = RETENTION / "eval.jsonl"
    if not path.exists() or sha256_file(path) != want:
        sys.exit(f"STOP: {path} is missing or differs from the Stage 6 manifest; run `prepare`")
    return [r for r in s4.read_jsonl(path) if r["template"] in SEEN]


def eval_data():
    """-> (eval rows, edit records, stage12_dev w_more rows, retention rows)."""
    return read("eval_questions"), read("eval_edits"), dev_rows(), retention_rows()


def eval_items():
    """Every item of one run, in SmolVLM2's form: count questions are scored after the space (primary) and on the bare digit ("bare::")."""
    rows, edits, dev, retention = eval_data()
    items = [s4.eval_item(r["qid"], IMG / f"{r['scene_id']}.png", r, r["answer"]) for r in rows]
    base = {r["scene_id"]: r for r in rows if r["kind"] == "w_more"}
    for e in edits:
        items += [s4.eval_item(e[n]["scene_id"], IMG / f"{e[n]['scene_id']}.png", base[e["scene_id"]], e[n]["answer"])
                  for n in ("relevant", "irrelevant")]
    items += [s4.eval_item(r["qid"], DEV / "images" / f"{r['scene_id']}.png", r, r["answer"]) for r in dev]
    items += [s4.eval_item(r["qid"], RETENTION / "images" / f"{r['scene_id']}.png", r, r["answer"]) for r in retention]
    seen = set()
    for r in [x for x in rows if x["kind"] in ("w_more", "w_fewer")] + dev:
        if r["question"] not in seen:
            seen.add(r["question"])
            items.append(s4.eval_item(blank_key(r["question"]), IMG / "blank.png", r, r["answer"]))
    return job.smolvlm_items(items, "test")          # "test" here only means: also score counts on the bare digit; no test data is read


def train_rows(arm, seed):
    return [{**r, "image_path": IMG / f"{r['scene_id']}.png"} for r in read(f"train_seed{seed}_{arm}")]


def fingerprint(cfg, dry_run):
    blob = json.dumps({"files": json.loads(MANIFEST.read_text())["files_sha256"], "dev": json.loads(MANIFEST_12A.read_text())["files_sha256"]["questions_dev"],
                       "cfg": {k: v for k, v in cfg.items() if k != "active"}, "job_rev": JOB_REV, "dry": dry_run}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def done(path, fp):
    if not path.exists():
        return False
    rec = json.loads(path.read_text())
    if rec.get("fingerprint") != fp:
        sys.exit(f"STOP: {path.name} comes from a different data or configuration; use a new --out directory")
    return bool(rec.get("complete"))


def reuse(source, out, names, fp, keys, commit):
    """Copy the finished runs of an earlier session (anywhere under `source`) into `out`. A run is reused only if it comes from the same data
    and configuration (fingerprint), the same commit and the same items; anything else stops the job before any GPU work."""
    for name in names:
        target, found = out / f"scores_{name}.json", sorted(Path(source).rglob(f"scores_{name}.json"))
        if target.exists() or not found:
            continue
        if len({sha256_file(p) for p in found}) > 1:
            sys.exit(f"STOP: {len(found)} different copies of scores_{name}.json under {source}; attach one earlier output only")
        rec = json.loads(found[0].read_text())
        if rec.get("fingerprint") != fp:
            sys.exit(f"STOP: {found[0]} comes from a different data or configuration (fingerprint {rec.get('fingerprint')}, now {fp})")
        if rec.get("commit") != commit:
            sys.exit(f"STOP: {found[0]} was scored at commit {rec.get('commit')}, this job is at {commit}")
        if not rec.get("complete") or set(rec.get("logps", {})) != keys:
            sys.exit(f"STOP: {found[0]} is not a complete run of these items")
        target.write_bytes(found[0].read_bytes())
        print("reused from an earlier session:", found[0])


def check_images(rows):
    missing = [str(r.get("path", r.get("image_path"))) for r in rows if not Path(r.get("path", r.get("image_path"))).exists()]
    if missing:
        sys.exit(f"STOP: {len(missing)} images missing before the GPU work, e.g. {missing[:3]}; run `prepare`")


def cmd_prepare(args):
    for cmd in (["scripts/build_dev.py", "--check", "--no-audit"], ["scripts/build_stage12b.py", "--check", "--no-audit"]):
        t0 = time.time()
        subprocess.run([sys.executable, *cmd], cwd=ROOT, check=True)
        print(f"{cmd[0]}: {time.time() - t0:.0f} s", flush=True)
    build_stage12_dev()
    print("stage12_dev: hash match with the Stage 12A manifest (stage12_test was not built)")


def one_run(args, cfg, out, name, arm, seed, fp, items):
    path = out / f"scores_{name}.json"
    if done(path, fp):
        print("skip (complete):", path.name)
        return
    t0 = time.time()
    rec = {"BANNER": b12.BANNER, "fingerprint": fp, "commit": job.commit(), "dry_run": args.dry_run, "arm": arm, "seed": seed, "n_items": len(items)}
    if args.dry_run:
        logps = job.stand_in_logps(items)
    else:
        from siftvqa.models.smolvlm2 import MODEL_ID, REVISION, RES, SmolVLM2Adapter
        m, t = cfg["model"], cfg["train"]
        assert (m["model_id"], m["revision"], m["resolution"]) == (MODEL_ID, REVISION, RES), "config and adapter disagree"
        if seed is not None:
            s4.seed_all(seed)                          # before the LoRA layers: the arms of one seed share the initialisation
        ad = SmolVLM2Adapter(m["dtype"], batch_size=m["batch_size"], lora_r=t["lora_r"])
        ad.load(trainable=arm != "frozen")
        if arm != "frozen":
            log = ad.train(train_rows(arm, seed), {**t, "fixed_order": True}, seed)
            rec.update(steps=log["steps"], train_seconds=round(log["seconds"], 1), lora=log.get("lora"), peak_gpu_gb=log.get("peak_gpu_gb"),
                       losses=[round(x, 4) for x in log["losses"]])
        p = ad.predict(items, save_logprobs=True)
        if p.nonfinite_batches:
            sys.exit(f"STOP: {p.nonfinite_batches} batches with non-finite logits")
        logps = p.logps
        rec.update(sec_per_item=round(p.seconds_per_item, 4), describe=ad.describe(), env=s4.env_info())
        ad.model = None
        del ad
        gc.collect()
        import torch
        torch.cuda.empty_cache()
    assert set(logps) == {i["key"] for i in items}, "not every item was scored"
    rec.update(logps=logps, wall_seconds=round(time.time() - t0, 1), complete=True)
    write_json_atomic(path, rec)
    print(name, f"{rec['wall_seconds']} s", flush=True)


def cmd_run(args, cfg):
    out = Path(args.out)
    items = eval_items()
    check_images(items)
    fp = fingerprint(cfg, args.dry_run)
    for seed in cfg["seeds"]:
        for arm in cfg["arms"]:
            check_images(train_rows(arm, seed))
    print(f"{b12.BANNER}\n{len(items)} items per run; 1 frozen run and {len(cfg['arms']) * len(cfg['seeds'])} training runs", flush=True)
    if args.resume_from:
        names = ["frozen", *(f"{a}_seed{s}" for s in cfg["seeds"] for a in cfg["arms"])]
        reuse(args.resume_from, out, names, fp, {i["key"] for i in items}, job.commit())
    one_run(args, cfg, out, "frozen", "frozen", None, fp, items)
    for seed in cfg["seeds"]:
        for arm in cfg["arms"]:
            one_run(args, cfg, out, f"{arm}_seed{seed}", arm, seed, fp, items)


def cmd_analyse(args, cfg):
    out = Path(args.out)
    fp = fingerprint(cfg, args.dry_run)
    rows, edits, dev, retention = eval_data()

    def report(name):
        path = out / f"scores_{name}.json"
        if not done(path, fp):
            sys.exit(f"STOP: {path} is missing or incomplete; every run is needed")
        return an12b.run_report(rows, edits, dev, retention, json.loads(path.read_text())["logps"], cfg)

    runs = {(a, s): report(f"{a}_seed{s}") for a in cfg["arms"] for s in cfg["seeds"]}
    result = an12b.analysis(runs, report("frozen"), cfg["seeds"])
    result["dry_run"] = args.dry_run
    result["compositions"] = json.loads(MANIFEST.read_text())["compositions"]
    write_json_atomic(out / "analysis.json", result)
    md = an12b.summary_md(result)
    if args.dry_run:
        md = "**DRY RUN: a stand-in model that follows the truth. No model was run.**\n\n" + md
    (out / "summary.md").write_text(md)
    print(md)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["prepare", "run", "analyse"])
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--resume-from", help="run: folder holding an earlier session's output")
    ap.add_argument("--skip-version-check", action="store_true")
    args = ap.parse_args()
    cfg = config()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    if args.cmd == "run" and not args.dry_run:
        if not cfg["active"]:
            sys.exit("STOP: Stage 12B is not active (configs/stage12b.yaml active: false); it needs the owner's written approval")
        _load("stage8c_checks", "colab/stage8c_checks.py").check_imports()
        s4.require_gpu(args)
        s4.preflight(args)
        s4.login_hf()
    {"prepare": cmd_prepare, "run": lambda a: cmd_run(a, cfg), "analyse": lambda a: cmd_analyse(a, cfg)}[args.cmd](args)


if __name__ == "__main__":
    main()
