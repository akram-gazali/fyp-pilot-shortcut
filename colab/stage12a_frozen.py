"""Stage 12A GPU job (TEST STUDY; PROTOCOL.md "Stage 12" and its clarifications). Qwen2.5-VL-3B (224 px) and SmolVLM2-2.2B (384 px), both
frozen, fp16, choice scoring, log-probabilities of every item saved; count_then_answer (greedy) on the 200-scene test subset. No training.

Two sessions, with the calibration committed between them:
  python colab/stage12a_frozen.py prepare                                   # rebuild the data on the CPU and check the hashes
  python colab/stage12a_frozen.py run --split dev --out O1                  # session 1
  python colab/stage12a_frozen.py analyse --fit-calibration --out O1        # CPU: writes reports/stage12a/calibration.json; commit and push it
  python colab/stage12a_frozen.py run --split test --out O2                 # session 2, on the calibration commit
  python colab/stage12a_frozen.py analyse --out O2                          # CPU

A real run is refused while configs/stage12a.yaml says active: false or count_scoring_decision: null. Scoring stage12_test is refused unless
calibration.json is tracked by git, unchanged from HEAD and fitted for this dev data and configuration.
--dry-run: CPU, a stand-in model (margins follow the truth); the calibration stays in --out and the git check is skipped."""
import argparse
import hashlib
import importlib.util
import json
import math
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


s4 = _load("stage4_feasibility", "colab/stage4_feasibility.py")          # sets CUDA / HF_HOME before torch

from siftvqa import formats  # noqa: E402
from siftvqa import stage12a as an12  # noqa: E402
from siftvqa import stage12data as s12  # noqa: E402
from siftvqa.config import load_config, sha256_file  # noqa: E402
from siftvqa.formats import write_json_atomic  # noqa: E402
from siftvqa.models.base import eos_token_ids, greedy_generate  # noqa: E402
from siftvqa.templates import WORDINGS  # noqa: E402

DATA = ROOT / "data" / "stage12a"
IMG = DATA / "images"
MANIFEST = ROOT / "data" / "manifests" / "stage12a_manifest.json"
CALIBRATION = ROOT / "reports" / "stage12a" / "calibration.json"
DEFAULT_OUT = "/kaggle/working/stage12a_results" if s4.ON_KAGGLE else str(ROOT / "runs" / "stage12a")
JOB_REV = 1
COUNT_PREFIX = " "                                   # configs/stage12a.yaml count_scoring_decision: after_space
MODELS = ("smolvlm2", "qwen")


def config():
    return load_config(ROOT / "configs" / "stage12a.yaml")


def _digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:16]


def dev_fingerprint_contents(cfg):
    """Everything calibration depends on, and nothing of the test split or the git commit."""
    files = json.loads(MANIFEST.read_text())["files_sha256"]
    return {"dev_files_sha256": {n: files[n] for n in ("questions_dev", "scenes_dev")},
            "config": {k: v for k, v in cfg.items() if k != "active"},
            "prompt_suffixes": {"yesno": formats.SUFFIX_YESNO, "number": formats.SUFFIX_NUMBER}, "job_rev": JOB_REV}


def fingerprint(cfg, split, dry_run):
    return _digest({"dev": dev_fingerprint_contents(cfg), "split": split, "dry": dry_run,
                    "files": json.loads(MANIFEST.read_text())["files_sha256"] if split == "test" else None})


def commit():
    r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    return r.stdout.strip() or None


def read_data(name):
    path = DATA / f"{name}.jsonl"
    want = json.loads(MANIFEST.read_text())["files_sha256"][name]
    if not path.exists() or sha256_file(path) != want:
        sys.exit(f"STOP: {path} is missing or differs from the committed manifest; run `prepare`")
    return s4.read_jsonl(path)


def check_calibration(path, dev_fp, root=ROOT, require_git=True):
    """The calibration of the dev session, or SystemExit: test is never scored without a committed, unchanged, matching file."""
    path = Path(path)
    if not path.exists():
        sys.exit(f"STOP: {path} does not exist. Score dev, fit the calibration and commit it before stage12_test is scored.")
    if require_git:
        rel = path.resolve().relative_to(Path(root).resolve()).as_posix()
        if subprocess.run(["git", "ls-files", "--error-unmatch", "--", rel], cwd=root, capture_output=True).returncode:
            sys.exit(f"STOP: {rel} is not committed to git")
        if subprocess.run(["git", "diff", "--quiet", "HEAD", "--", rel], cwd=root, capture_output=True).returncode:
            sys.exit(f"STOP: {rel} differs from the committed version")
    cal = json.loads(path.read_text())
    if cal.get("dev_fingerprint") != dev_fp:
        sys.exit(f"STOP: {path.name} was fitted for dev fingerprint {cal.get('dev_fingerprint')}, this data and config give {dev_fp}")
    missing = [f"{m}:{w}" for m in MODELS for w in WORDINGS if w not in cal.get("models", {}).get(m, {})]
    if missing:
        sys.exit(f"STOP: {path.name} has no calibration for {missing}")
    return cal


# ------------------------------------------------------------------ items
def items_for(split):
    """-> (items to choice-score, question rows). Every question row, the edited images of the test split (w_more), and the grey image once
    per distinct question text."""
    rows = read_data(f"questions_{split}")
    items = [s4.eval_item(r["qid"], IMG / f"{r['scene_id']}.png", r, r["answer"]) for r in rows]
    if split == "test":
        base = {r["scene_id"]: r for r in rows if r["kind"] == "w_more"}
        for e in read_data("edits_test"):
            q = base[e["scene_id"]]
            items += [s4.eval_item(e[n]["scene_id"], IMG / f"{e[n]['scene_id']}.png", q, e[n]["answer"]) for n in ("relevant", "irrelevant")]
    seen = set()
    for r in rows:
        if r["question"] not in seen:
            seen.add(r["question"])
            items.append(s4.eval_item(an12.blank_key(r["question"]), IMG / "blank.png", r, r["answer"]))
    return items, rows


def smolvlm_items(items, split):
    """SmolVLM2's version of the split's items. It writes a space before a digit ("Assistant: 3" has no single " 3" token), so count
    questions are scored AFTER that space: these are the counts every measure and rule uses. The test split also scores the count questions
    on the bare digit, as Stages 8c to 11a did, under "bare::<qid>" (secondary). Yes/no items are unchanged; Qwen needs none of this."""
    number = lambda it: formats.answer_kind(it["template"]) == "number"
    out = [{**it, "answer_prefix": COUNT_PREFIX} if number(it) else it for it in items]
    if split == "test":
        out += [{**it, "key": an12.BARE + it["key"]} for it in items if number(it) and not it["key"].startswith("blank::")]
    return out


def cta_items(rows):
    wanted = {r["scene_id"] for r in read_data("cta_test")}
    out = []
    for r in rows:
        if r["kind"] == "w_more" and r["scene_id"] in wanted:
            prompt, a, b = s12.cta_prompt(r)
            out.append({"key": r["scene_id"], "path": IMG / f"{r['scene_id']}.png", "prompt": prompt, "nouns": (a, b), "row": r})
    return out


def check_images(items):
    missing = [str(i["path"]) for i in items if not Path(i["path"]).exists()]
    if missing:
        sys.exit(f"STOP: {len(missing)} images missing before the GPU work, e.g. {missing[:3]}; run `prepare`")


# ------------------------------------------------------------------ models
def stand_in_logps(items):
    """--dry-run: the margin follows the truth (+1 / -1), counts are one-hot, the grey image gives margin 0."""
    out = {}
    for it in items:
        if formats.answer_kind(it["template"]) == "number":
            out[it["key"]] = {d: (0.0 if d == it["truth"] else -5.0) for d in formats.COUNT_DIGITS}
        else:
            m = 0.0 if it["key"].startswith("blank::") else (1.0 if it["truth"] == "yes" else -1.0)
            out[it["key"]] = {"yes": m / 2, "no": -m / 2}
    return out


def stand_in_text(item):
    r, (a, b) = item["row"], item["nouns"]
    return f"There are {r['c1']} {a}. There are {r['c2']} {b}. The answer is {r['answer']}.", False


def score_smolvlm2(spec, items, gen_items, max_new_tokens):
    from siftvqa.models.smolvlm2 import MODEL_ID, REVISION, RES, SmolVLM2Adapter
    assert (spec["model_id"], spec["revision"], spec["resolution"]) == (MODEL_ID, REVISION, RES), "config and adapter disagree"
    ad = SmolVLM2Adapter(spec["dtype"], batch_size=spec["batch_size"])
    ad.load()
    t0 = time.time()
    p = ad.predict(items, save_logprobs=True)
    if p.nonfinite_batches:
        sys.exit(f"STOP: {p.nonfinite_batches} batches with non-finite logits in {spec['dtype']}")
    spi = (time.time() - t0) / len(items)
    t1 = time.time()
    gen = ad.generate(gen_items, max_new_tokens) if gen_items else {}
    return p.logps, gen, {"sec_per_item": round(spi, 4), "generate_seconds": round(time.time() - t1, 1), "describe": ad.describe()}


def score_qwen(spec, items, gen_items, max_new_tokens):
    assert spec["model_id"] == s4.MODEL, "config and Stage 4 disagree on the Qwen model"
    model, proc, dtype = s4.load_model(SimpleNamespace(dtype=spec["dtype"], load_4bit=False, revision=spec["revision"]))
    logps = {}
    _out, spi = s4.run_choice(model, proc, items, spec["resolution"], spec["batch_size"], keep=logps, keep_all=True)
    if any(not math.isfinite(v) for d in logps.values() for v in d.values()):
        sys.exit(f"STOP: non-finite log-probabilities in {spec['dtype']}")
    t1, gen = time.time(), {}
    proc.tokenizer.padding_side = "left"
    eos = eos_token_ids(model, proc.tokenizer, ("<|im_end|>",))
    for i in range(0, len(gen_items), spec["batch_size"]):
        chunk = gen_items[i:i + spec["batch_size"]]
        msgs = [[{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": c["prompt"]}]}] for c in chunk]
        texts = [proc.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs]
        enc = proc(text=texts, images=[s4.load_image(c["path"], spec["resolution"]) for c in chunk], return_tensors="pt", padding=True).to(model.device)
        out, cut = greedy_generate(model, enc, proc.tokenizer, max_new_tokens, eos)
        gen.update({c["key"]: (t, x) for c, t, x in zip(chunk, out, cut)})
    return logps, gen, {"sec_per_item": round(spi, 4), "generate_seconds": round(time.time() - t1, 1),
                        "describe": {"model_id": s4.MODEL, "revision": spec["revision"], "loaded_commit": getattr(model.config, "_commit_hash", None),
                                     "resolution": spec["resolution"], "dtype": s4.dtype_name(dtype)}}


def cta_record(item, text, cut):
    a, b = item["nouns"]
    return {"text": text, "cut_off": bool(cut), "answer": an12.parse_yes_no(text, cut), "count_1": an12.parse_count(text, a),
            "count_2": an12.parse_count(text, b)}


# ------------------------------------------------------------------ commands
def cmd_prepare(args):
    """Rebuild the Stage 12A data from seeds and require the committed hashes. (Distinctness from earlier scenes was established when the
    manifest was built; `scripts/build_stage12a.py --check --full` re-derives it.)"""
    t0 = time.time()
    subprocess.run([sys.executable, "scripts/build_stage12a.py", "--check", "--no-audit"], cwd=ROOT, check=True)
    print(f"prepare: {time.time() - t0:.0f} s", flush=True)
    for split in ("dev", "test"):
        check_images(items_for(split)[0])


def cmd_run(args, cfg):
    split, out = args.split, Path(args.out)
    if split is None:
        sys.exit("STOP: run needs --split dev or --split test")
    cal_path, cal = (out / "calibration.json") if args.dry_run else CALIBRATION, None
    if split == "test":
        cal = check_calibration(cal_path, _digest(dev_fingerprint_contents(cfg)), require_git=not args.dry_run)
    items, rows = items_for(split)
    gen_items = cta_items(rows) if split == "test" else []
    check_images(items + gen_items)
    fp = fingerprint(cfg, split, args.dry_run)
    print(f"{s12.BANNER}\nsplit {split}: {len(items)} choice items (SmolVLM2: {len(smolvlm_items(items, split))}) and {len(gen_items)} generations per model; fingerprint {fp}", flush=True)
    if not args.dry_run:
        s4.preflight(args)
        s4.login_hf()
    limit = cfg["count_then_answer"]["max_new_tokens"]
    for name in MODELS:
        path = out / f"scores_{split}_{name}.json"
        if path.exists() and json.loads(path.read_text()).get("fingerprint") == fp:
            print("skip (complete):", path.name)
            continue
        t0 = time.time()
        mine = smolvlm_items(items, split) if name == "smolvlm2" else items
        if args.dry_run:
            logps, gen, info = stand_in_logps(mine), {i["key"]: stand_in_text(i) for i in gen_items}, {"sec_per_item": 0.0}
        else:
            logps, gen, info = {"smolvlm2": score_smolvlm2, "qwen": score_qwen}[name](cfg["models"][name], mine, gen_items, limit)
        assert set(logps) == {i["key"] for i in mine}, "not every item was scored"
        rec = {"BANNER": s12.BANNER, "fingerprint": fp, "commit": commit(), "dry_run": args.dry_run, "split": split, "model": name,
               "n_items": len(mine), **info, "env": {} if args.dry_run else s4.env_info(), "wall_seconds": round(time.time() - t0, 1),
               "calibration_sha256": sha256_file(cal_path) if cal else None,
               "cta": {i["key"]: cta_record(i, *gen[i["key"]]) for i in gen_items}, "logps": logps, "complete": True}
        write_json_atomic(path, rec)
        print(name, split, f"{rec['wall_seconds']} s, {rec['sec_per_item']} s/item", flush=True)


def read_scores(cfg, out, split, dry_run):
    got = {}
    for name in MODELS:
        path = out / f"scores_{split}_{name}.json"
        if not path.exists():
            sys.exit(f"STOP: {path} is missing; both models are needed")
        rec = json.loads(path.read_text())
        if rec["split"] != split or rec["model"] != name or rec["fingerprint"] != fingerprint(cfg, split, dry_run):
            sys.exit(f"STOP: {path.name} is not the {split} run of {name} for this data and configuration")
        got[name] = rec
    return got


def cmd_fit_calibration(args, cfg):
    """Dev only: reads questions_dev and the two dev score files, nothing else."""
    out = Path(args.out)
    scores = read_scores(cfg, out, "dev", args.dry_run)
    rows = read_data("questions_dev")
    contents = dev_fingerprint_contents(cfg)
    cal = {"BANNER": s12.BANNER, "dev_fingerprint": _digest(contents), "dev_fingerprint_contents": contents,
           "models": an12.fit_calibration(rows, {m: s["logps"] for m, s in scores.items()}, cfg),
           "dev_logps_sha256": {m: an12.scores_digest(s["logps"]) for m, s in scores.items()},
           "dev_run_commit": {m: s["commit"] for m, s in scores.items()}}
    path = out / "calibration.json" if args.dry_run else CALIBRATION
    write_json_atomic(path, cal)
    print(f"dev fingerprint {cal['dev_fingerprint']}: {json.dumps(contents)}")
    for model, per in cal["models"].items():
        for w, c in per.items():
            print(f"{model} {w}: lambda {c['lambda']} tau {c['tau']} balanced accuracy {c['balanced_accuracy']:.4f}; dev margins "
                  f"{c['dev_margin_range'][0]:.2f} to {c['dev_margin_range'][1]:.2f}; {c['n_grid_taus_at_best']} grid taus tie at this lambda"
                  + ("  WARNING: tau is within 0.5 of a grid edge" if c["tau_near_grid_edge"] else ""))
    print(f"wrote {path}" + ("" if args.dry_run else "; commit and push it before stage12_test is scored"))


def cmd_analyse(args, cfg):
    out = Path(args.out)
    cal_path = out / "calibration.json" if args.dry_run else CALIBRATION
    cal = check_calibration(cal_path, _digest(dev_fingerprint_contents(cfg)), require_git=not args.dry_run)
    scores = read_scores(cfg, out, "test", args.dry_run)
    stale = [m for m, s in scores.items() if s["calibration_sha256"] != sha256_file(cal_path)]
    if stale:
        sys.exit(f"STOP: the test run of {stale} was made with a different calibration file")
    rows, edits = read_data("questions_test"), read_data("edits_test")
    models = {m: an12.model_report(rows, s["logps"], edits, cal["models"][m], cfg["bootstrap"], cfg["bootstrap_seed"])
              for m, s in scores.items()}
    cta = {m: an12.cta_report(s["cta"], rows) for m, s in scores.items()}
    for m, rep in cta.items():
        rep["B2_against_frozen_raw"] = an12.cta_against_raw(rep, rows, scores[m]["logps"])
    joint = {m: r["edits"]["raw"]["joint"]["pct"] for m, r in models.items()}
    result = {"BANNER": s12.BANNER, "limitation": an12.LIMITATION, "dry_run": args.dry_run, "calibration": cal["models"], "models": models,
              "cta": cta, "pass_rules": an12.pass_rules(models),
              "decision": an12.decision({m: r["outcome"]["code"] for m, r in models.items()}, joint),
              "decision_original": an12.decision({m: r["outcome_original"]["code"] for m, r in models.items()}, joint),
              "runs": {m: {k: s[k] for k in ("commit", "fingerprint", "n_items", "sec_per_item", "wall_seconds")} for m, s in scores.items()}}
    write_json_atomic(out / "analysis.json", result)
    md = an12.summary_md(result)
    if args.dry_run:
        md = "**DRY RUN: a stand-in model that follows the truth. No model was run.**\n\n" + md
    (out / "summary.md").write_text(md)
    print(md)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["prepare", "run", "analyse"])
    ap.add_argument("--split", choices=["dev", "test"])
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--fit-calibration", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--skip-version-check", action="store_true")
    args = ap.parse_args()
    cfg = config()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    if args.cmd == "run" and not args.dry_run:
        if not cfg["active"]:
            sys.exit("STOP: Stage 12A is not active (configs/stage12a.yaml active: false); it needs the owner's written approval")
        if cfg["count_scoring_decision"] != "after_space":
            sys.exit("STOP: count_scoring_decision must be after_space, the only count scoring the job implements (owner, 2026-12-28)")
        _load("stage8c_checks", "colab/stage8c_checks.py").check_imports()
        s4.require_gpu(args)
    if args.cmd == "prepare":
        cmd_prepare(args)
    elif args.cmd == "run":
        cmd_run(args, cfg)
    elif args.fit_calibration:
        cmd_fit_calibration(args, cfg)
    else:
        cmd_analyse(args, cfg)


if __name__ == "__main__":
    main()
