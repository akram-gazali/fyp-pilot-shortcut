"""Stage 8a GPU job (DEV / PILOT ONLY; PROTOCOL.md version 5 draft). Two things with the FROZEN model, dev scenes only:
  1. the frozen-headroom check: held-out conflict accuracy on the four candidate templates (reported whether or not they qualify);
  2. the frozen-model loss and prompt embedding of every selectable pool question (count_cs, exists_cs), for loss_hard_mining and diversity.
No model is trained. The test split is never read.

  python colab/stage8a_headroom.py all --out /kaggle/working/stage8a_results      # prepare, candidates, pool scores, report
  python colab/stage8a_headroom.py run --dry-run --out /tmp/s8a                   # CPU: stand-in predictions and scores

Pool scores are written in parts; a rerun skips completed parts with the same fingerprint. Nothing is overwritten.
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

import numpy as np  # noqa: E402

from siftvqa.config import load_config  # noqa: E402
from siftvqa.formats import write_json_atomic  # noqa: E402
from siftvqa.headroom import BANNER, headroom_md, headroom_report  # noqa: E402
from siftvqa.registry import save_scores  # noqa: E402
from siftvqa.runmeta import write_run_meta  # noqa: E402
from siftvqa.scoring import random_projection  # noqa: E402

MANIFEST = ROOT / "data" / "manifests" / "stage8a_manifest.json"
S8 = s6.DEV / "stage8"
SELECTABLE = ("count_cs", "exists_cs")
PART = 1800                                                       # pool questions per part file
DEFAULT_OUT = "/kaggle/working/stage8a_results" if s4.ON_KAGGLE else str(ROOT / "runs" / "stage8a")


def configs():
    return load_config(ROOT / "configs" / "stage8.yaml"), load_config(ROOT / "configs" / "dev.yaml")


def fingerprint(cfg, args):
    blob = json.dumps({"stage6": json.loads(s6.MANIFEST.read_text())["files_sha256"], "stage8a": json.loads(MANIFEST.read_text())["files_sha256"],
                       "cfg": cfg, "dry": args.dry_run, "lora_r": args.lora_r}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def cmd_prepare(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for cmd in (["scripts/build_dev.py", "--check", "--no-audit"], ["scripts/build_stage8a.py", "--check", "--no-audit"]):
        t0 = time.time()
        subprocess.run([sys.executable, *cmd], cwd=ROOT, check=True)
        print(f"{cmd[0]}: {time.time() - t0:.0f} s", flush=True)


def candidate_items():
    rows = s6.read_jsonl(S8 / "eval_candidates.jsonl")
    return rows, [s4.eval_item(r["qid"], s6.image(r["scene_id"]), r, r["answer"]) for r in rows]


def pool_rows(cfg):
    tag = f"r{round(cfg['study_rate'] * 100):02d}"
    return [r for r in s6.read_jsonl(s6.DEV / f"pool_{tag}.jsonl") if r["template"] in SELECTABLE]


def dry_scores(rows):
    """Deterministic stand-in scores (hash of the qid): NOT model output."""
    def vec(q):
        h = hashlib.sha256(q.encode()).digest()
        return [b / 255 for b in h[:8]]
    emb = [vec(r["qid"]) for r in rows]
    return [vec(r["qid"] + "L")[0] for r in rows], emb


def score_pool_batch(model, proc, chunk, res):
    """Frozen loss on the true answer and prompt embedding for one batch (left padding, answer tokens last)."""
    import torch

    from siftvqa.scoring import N_ANS, answer_loss, prompt_embedding
    proc.tokenizer.padding_side = "left"
    prompts = [s4.chat_text(proc, r["question"], r["template"], "choice") for r in chunk]
    full = [p + r["answer"] + "<|im_end|>" for p, r in zip(prompts, chunk)]
    images = [s4.load_image(s6.image(r["scene_id"]), res) for r in chunk]
    enc = proc(text=full, images=images, return_tensors="pt", padding=True).to(model.device)
    ans = enc["input_ids"][:, -N_ANS:]
    with torch.no_grad():
        out = model(**enc, output_hidden_states=True, logits_to_keep=N_ANS + 1)
        loss = answer_loss(out.logits[:, -(N_ANS + 1):], ans)
        emb = prompt_embedding(out.hidden_states[-1], enc["attention_mask"])
    return loss.cpu().tolist(), emb.cpu().numpy()


def check_answer_tokens(proc, rows):
    """Every training answer must be exactly one token followed by <|im_end|> (the layout the scoring assumes)."""
    tok = proc.tokenizer
    for a in sorted({r["answer"] for r in rows}):
        n = len(tok.encode(a + "<|im_end|>", add_special_tokens=False))
        if n != 2:
            raise SystemExit(f"STOP: answer {a!r} + <|im_end|> is {n} tokens, expected 2")


def cmd_run(args):
    cfg, dcfg = configs()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, items = candidate_items()
    prows = pool_rows(cfg)
    missing = [i["key"] for i in items if not Path(i["path"]).exists()] + [r["qid"] for r in prows if not s6.image(r["scene_id"]).exists()]
    assert not missing, f"{len(missing)} images missing; run `prepare` first"
    fp = fingerprint(cfg, args)
    print(f"{BANNER}\ncandidate items: {len(items)}; pool questions to score: {len(prows)}", flush=True)
    model = proc = None
    if not args.dry_run:
        s4.preflight(args)
        s4.login_hf()
        model, proc, _dtype = s4.load_model(args)
        check_answer_tokens(proc, prows)
    res = dcfg["resolution"]

    if not s6.done(out / "headroom.json", fp):
        t0 = time.time()
        if args.dry_run:
            _raw, norm, spe = s4.dry_predict(items)
        else:
            norm, spe = s4.run_choice(model, proc, items, res, args.batch_size)
        rep = headroom_report(rows, norm, cfg)
        rep.update(fingerprint=fp, dry_run=args.dry_run, complete=True, env=s4.env_info(), sec_per_eval_item=round(spe, 4),
                   n_eval_items=len(items), wall_seconds=round(time.time() - t0, 1))
        write_json_atomic(out / "frozen_candidate_preds.json", {"predictions": norm})
        write_json_atomic(out / "headroom.json", rep)
        (out / "headroom.md").write_text(headroom_md(rep, ["**DRY RUN: stand-in predictions equal the truth.**"] if args.dry_run else None))
        print(headroom_md(rep), flush=True)

    parts = [prows[i:i + PART] for i in range(0, len(prows), PART)]
    for n, part in enumerate(parts):
        path = out / f"pool_scores_part{n:02d}.json"
        if s6.done(path, fp):
            print("skip (complete):", path.name)
            continue
        t0 = time.time()
        if args.dry_run:
            loss, emb = dry_scores(part)
        else:
            loss, emb, spe = [], [], 0
            for i in range(0, len(part), args.batch_size):
                lo, em = score_pool_batch(model, proc, part[i:i + args.batch_size], res)
                loss += lo
                emb.append(em)
            emb = random_projection(np.concatenate(emb)).tolist()       # 128-d fixed random projection; the full embedding is not stored
        write_json_atomic(path, {"fingerprint": fp, "complete": True, "dry_run": args.dry_run, "qids": [r["qid"] for r in part],
                                 "loss": loss, "emb": emb, "wall_seconds": round(time.time() - t0, 1)})
        print(f"[{n + 1}/{len(parts)}] pool scores part {n} ({len(part)} questions, {time.time() - t0:.0f} s)", flush=True)
    merge_scores(out, fp, len(prows))
    write_run_meta(out, {"stage8a": cfg, "dev": dcfg, "args": {k: str(v) for k, v in vars(args).items()}}, stage="8a-headroom",
                   extra={"BANNER": BANNER, "fingerprint": fp})


def merge_scores(out, fp, n_expected):
    qids, loss, emb = [], [], []
    for p in sorted(out.glob("pool_scores_part*.json")):
        d = json.loads(p.read_text())
        assert d["fingerprint"] == fp, f"{p.name} has a different fingerprint"
        qids += d["qids"]
        loss += d["loss"]
        emb += d["emb"]
    assert len(qids) == len(set(qids)) == n_expected, f"pool scores cover {len(qids)} of {n_expected} questions"
    save_scores(out / "pool_scores.npz", qids, loss, emb)
    print(f"pool_scores.npz: {len(qids)} questions", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["prepare", "run", "all"])
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--skip-version-check", action="store_true")
    ap.add_argument("--dtype", default="auto", choices=["auto", "fp16", "bf16"])
    ap.add_argument("--load-4bit", action="store_true")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=16, help="inference batch size")
    args = ap.parse_args()
    if args.cmd in ("run", "all"):
        s4.require_gpu(args)
    for step in ["prepare", "run"] if args.cmd == "all" else [args.cmd]:
        {"prepare": cmd_prepare, "run": cmd_run}[step](args)


if __name__ == "__main__":
    main()
