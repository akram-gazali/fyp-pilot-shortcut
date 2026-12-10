"""Stage 8c GPU job (DEV / PILOT ONLY; PROTOCOL.md "Stage 8c"): two feasibility checks (+ D3), one Kaggle session.

  D1  CLEVR CoGenT frozen headroom: frozen Qwen2.5-VL-3B, choice scoring at 224 px, six yes/no question families defined by program structure,
      conflict items from evaluator-only what-if programs run on the CLEVR scene graphs. valB = held-out composition, valA = reference.
      Qualification rule fixed beforehand: frozen conflict accuracy <= 85% and >= 100 conflict items (valB sample). trainA is NOT downloaded.
  D2  SmolVLM2-2.2B-Instruct (pinned id + revision) behind the ModelAdapter interface: fp16 load, finite logits, choice scoring, frozen headroom on
      dev compare_cx and the trained-template conflict items, one 100-step LoRA run (sift_d030, seed 0), seconds per step / per eval item, peak memory.

  D3  (amendment 1) frozen SmolVLM2 on the same CLEVR sample and rule, only if load_frozen succeeds; cannot change the Qwen D1 verdict.

  python colab/stage8c_checks.py smolvlm --out /kaggle/working/stage8c_results_2   # D2 then D3 (D1 skipped)
  python colab/stage8c_checks.py all --out /kaggle/working/stage8c_results
  python colab/stage8c_checks.py all --dry-run --out /tmp/s8c        # CPU: stand-in predictions = truth, placeholder images, no weights
Log-probs of every yes/no eval item are saved by default (--no-save-logprobs turns that off). The test split is never read. No CLEVR data is committed.
"""
import argparse
import concurrent.futures as cf
import hashlib
import importlib.util
import json
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


s8 = _load("stage8_selectors", "colab/stage8_selectors.py")
s6, s4 = s8.s6, s8.s4

from siftvqa import clevr  # noqa: E402
from siftvqa.config import load_config, sha256_file  # noqa: E402
from siftvqa.formats import write_json_atomic  # noqa: E402
from siftvqa.models.base import build_prediction_record  # noqa: E402
from siftvqa.models.smolvlm2 import MODEL_ID, REVISION, RES, SmolVLM2Adapter  # noqa: E402
from siftvqa.runmeta import write_run_meta  # noqa: E402

CFG = load_config(ROOT / "configs" / "stage8c.yaml")
BANNER = "DEV / PILOT ONLY - NOT RESULTS (Stage 8c feasibility checks: CLEVR CoGenT headroom, SmolVLM2 fit)"
DATA = Path("/kaggle/temp/clevr") if s4.ON_KAGGLE else ROOT / "data" / "clevr"          # git-ignored, never committed
DEFAULT_OUT = "/kaggle/working/stage8c_results" if s4.ON_KAGGLE else str(ROOT / "runs" / "stage8c")


def fingerprint(args):
    blob = json.dumps({"cfg": CFG, "dry": args.dry_run, "git": "see run_meta"}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def check_imports(names=("num2words", "torchvision")):
    """The SmolVLM processor needs these at load time. Stop BEFORE any download, data build or GPU work if one is missing (Stage 8c amendment 1)."""
    import importlib
    missing = {}
    for n in names:
        try:
            importlib.import_module(n)
        except Exception as e:                                          # noqa: BLE001 - reported with its error
            missing[n] = f"{type(e).__name__}: {str(e)[:120]}"
    if missing:
        raise SystemExit(f"STOP: required packages missing or broken: {missing}. Run scripts/install_pinned.py (num2words is pinned in requirements-gpu.txt).")


# ----------------------------------------------------------------------------- D1: CLEVR
def sha_row(member, path, url):
    b = Path(path).read_bytes()
    return {"member": member, "url": url, "bytes": len(b), "sha256": hashlib.sha256(b).hexdigest()}


def fetch_json_members(manifest, dry):
    """valA / valB scenes and questions (plus LICENSE and COPYRIGHT) from the official zip by range requests; cached under DATA."""
    cc = CFG["clevr"]
    names = [f"{clevr.ROOT_DIR}/{k}/CLEVR_{sp}_{k}.json" for sp in (cc["reference_split"], cc["held_out_split"]) for k in ("scenes", "questions")]
    names += [f"{clevr.ROOT_DIR}/LICENSE.txt", f"{clevr.ROOT_DIR}/COPYRIGHT.txt"]
    need = [n for n in names if not (DATA / Path(n).name).exists()]
    z = f = None
    if need:
        z, f = clevr.open_remote_zip(cc["url"])
        if f.size != cc["zip_bytes"]:
            raise SystemExit(f"STOP: the host reports {f.size} bytes for the zip, the protocol recorded {cc['zip_bytes']}")
    for n in names:
        dest = DATA / Path(n).name
        if n in need:
            clevr.fetch_member(z, n, dest, manifest, cc["url"])
        else:
            manifest.append(sha_row(n, dest, cc["url"]))
    return f.bytes_read if f else 0


_tl = threading.local()


def fetch_image(member, dest, dry):
    if dest.exists():
        return sha_row(member, dest, CFG["clevr"]["url"])
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dry:                                                          # placeholder; nothing is downloaded
        from PIL import Image
        Image.new("RGB", (480, 320), (128, 128, 128)).save(dest)
        return {"member": member, "url": None, "bytes": dest.stat().st_size, "sha256": None, "placeholder": True}
    for attempt in range(3):
        try:
            if not hasattr(_tl, "z"):
                _tl.z, _tl.f = clevr.open_remote_zip(CFG["clevr"]["url"])
            data = _tl.z.read(member)
            dest.write_bytes(data)
            return {"member": member, "url": CFG["clevr"]["url"], "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        except Exception as e:                                       # noqa: BLE001 - retried, then the run stops
            if attempt == 2:
                raise
            if hasattr(_tl, "z"):
                del _tl.z
            time.sleep(2 * (attempt + 1))


def clevr_sample(args):
    """The CLEVR valA/valB sample of PROTOCOL Stage 8c (seed, caps, families fixed there): downloads the JSONs and the images of the sampled items.
    -> (sampled items, sampling report, manifest rows, JSON bytes). Used by D1 and D3 so both score exactly the same items."""
    cc = CFG["clevr"]
    manifest = []
    DATA.mkdir(parents=True, exist_ok=True)
    json_bytes = fetch_json_members(manifest, args.dry_run)
    items_all, reports = [], {}
    for sp in (cc["reference_split"], cc["held_out_split"]):
        scenes = {s["image_index"]: s for s in json.load(open(DATA / f"CLEVR_{sp}_scenes.json"))["scenes"]}
        qs = json.load(open(DATA / f"CLEVR_{sp}_questions.json"))["questions"]
        items, rep = clevr.all_items(qs, scenes, sp)
        share = rep["executor_mismatch"] / max(1, rep["family_questions"])
        if share > cc["max_executor_mismatch_share"]:
            raise SystemExit(f"STOP: the executor disagrees with the dataset answer on {share:.2%} of {sp} family questions")
        sample = clevr.sample_items(items, cc["caps"][sp], cc["sample_seed"])
        reports[sp] = {**rep, "sampled_items": len(sample), "sampled_images": len({i["image_filename"] for i in sample})}
        items_all += sample
    print(f"{BANNER}\nCLEVR sample: {reports}", flush=True)
    imgs = sorted({(i["split"], i["image_filename"]) for i in items_all})
    nthreads = 1 if args.dry_run else 8
    with cf.ThreadPoolExecutor(nthreads) as ex:
        futs = {sp_fn: ex.submit(fetch_image, f"{clevr.ROOT_DIR}/images/{sp_fn[0]}/{sp_fn[1]}", DATA / "images" / sp_fn[0] / sp_fn[1], args.dry_run)
                for sp_fn in imgs}
        for n, (k, fu) in enumerate(futs.items(), 1):
            manifest.append(fu.result())
            if n % 200 == 0:
                print(f"  images {n}/{len(imgs)}", flush=True)
    return items_all, reports, manifest, json_bytes


def cmd_clevr(args, out, fp):
    cc = CFG["clevr"]
    path = out / "clevr_headroom.json"
    if s6.done(path, fp):
        print("skip (complete): clevr_headroom")
        return
    t0 = time.time()
    items_all, reports, manifest, json_bytes = clevr_sample(args)
    write_json_atomic(out / "clevr_manifest.json", {"BANNER": BANNER, "url": cc["url"], "license_note": "CLEVR: dataset CC BY 4.0, code BSD (see LICENSE.txt, COPYRIGHT.txt fetched below); not committed",
                                                    "files": manifest, "total_bytes": sum(m["bytes"] for m in manifest)})
    items = [{"key": i["key"], "path": str(DATA / "images" / i["split"] / i["image_filename"]), "question": i["question"], "template": i["template"],
              "truth": i["truth"]} for i in items_all]
    keep = {} if args.save_logprobs else None
    if args.dry_run:
        _raw, norm, spe = s4.dry_predict(items)
        keep = {i["key"]: {a: (0.0 if a == i["truth"] else -1.0) for a in ("yes", "no")} for i in items} if keep is not None else None
    else:
        model, proc, dtype = s4.load_model(args)
        norm, spe = s4.run_choice(model, proc, items, cc["resolution"], args.batch_size, keep=keep)
        del model
        s6._free()
    rule = {"max_conflict_pct": cc["qualify_max_conflict_pct"], "min_conflict_items": cc["qualify_min_conflict_items"]}
    rows = clevr.family_report(items_all, norm, rule, qualify_split=cc["held_out_split"])
    rec = {"BANNER": BANNER, "fingerprint": fp, "dry_run": args.dry_run, "rule": rule, "resolution": cc["resolution"], "model": "Qwen2.5-VL-3B-Instruct (frozen)",
           "sampling": reports, "families": rows, "sec_per_eval_item": round(spe, 4), "n_items": len(items), "env": s4.env_info() if not args.dry_run else {},
           "json_bytes_downloaded": json_bytes, "image_bytes": sum(m["bytes"] for m in manifest) - json_bytes, "wall_seconds": round(time.time() - t0, 1), "complete": True}
    write_json_atomic(out / "clevr_preds.json", {"answers": norm, "logps": {k: {a: round(v, 4) for a, v in d.items()} for k, d in (keep or {}).items()},
                                                "yes_minus_no": {k: round(d["yes"] - d["no"], 4) for k, d in (keep or {}).items()}})        # kept, not committed
    write_json_atomic(path, rec)
    (out / "clevr_headroom.md").write_text(clevr_md(rec))
    print(clevr_md(rec), flush=True)


def clevr_md(rec, title="Stage 8c / D1: CLEVR CoGenT frozen headroom"):
    L = [f"# {title}", "", f"**{rec['BANNER']}**", "",
         ("**DRY RUN: stand-in predictions equal the true answers; placeholder images.**" if rec["dry_run"] else
          f"Frozen {rec['model']}, choice scoring at {rec['resolution']} px. Rule (fixed before the run): frozen conflict accuracy <= {rec['rule']['max_conflict_pct']}% and >= {rec['rule']['min_conflict_items']} conflict items in the valB sample."), "",
         "| split | family | items | conflict items | plain % | conflict % | non-conflict yes % | non-conflict no % | pred yes share | qualifies (valB) |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rec["families"]:
        L.append(f"| {r['split']} | {r['family']} | {r['n_items']} | {r['n_conflict']} | {r['plain_pct']} | {r['conflict_pct']} | {r['non_conflict_yes_pct']} | "
                 f"{r['non_conflict_no_pct']} | {r['pred_yes_share']} | {r.get('qualifies', '')} |")
    if rec.get("note"):
        L += ["", f"**{rec['note']}**"]
    L += ["", "Plain accuracy is on a per-family stratified sample (conflict and non-conflict capped separately), not representative; the rule uses conflict accuracy only.",
          f"Sampling and executor check: {json.dumps(rec['sampling'])}"]
    return "\n".join(L) + "\n"


# ----------------------------------------------------------------------------- D2: SmolVLM2
def score_all(rows, held, norm, cfg8):
    sc = s8.score_run(rows, held, norm, cfg8["held_out_templates"])
    t = cfg8["held_out_templates"][0]
    return {"seen_plain_pct": sc["plain"]["seen_pct"], "trained_conflict_all_pct": sc["conflict"]["all_with_a_shortcut"]["conflict_pct"],
            "trained_conflict_by_template": {k: (v or {}).get("conflict_pct") for k, v in sc["conflict"]["by_template"].items()},
            "heldout_conflict_pct": sc["held_out"][t]["conflict_pct"], "heldout_n_conflict": sc["held_out"][t]["n_conflict"],
            "heldout_plain_pct": sc["plain"]["by_template_pct"].get(t)}


def finite_probe(adapter, items, n=32):
    p = adapter.predict(items[:n], save_logprobs=False)
    return p.nonfinite_batches


def cmd_smolvlm(args, out, fp):
    sc = CFG["smolvlm"]
    path = out / "smolvlm_fit.json"
    if s6.done(path, fp):
        print("skip (complete): smolvlm_fit")
        return
    cfg8, _ = s8.configs()
    rows, held, items = s8.load_eval(cfg8)
    rec = {"BANNER": BANNER, "fingerprint": fp, "dry_run": args.dry_run, "model_id": MODEL_ID, "revision": REVISION, "resolution": RES, "n_eval_items": len(items),
           "stages": {}, "complete": False}
    assert sc["model_id"] == MODEL_ID and sc["revision"] == REVISION and sc["resolution"] == RES, "config and adapter pins differ"

    def stage(name, fn):
        t0 = time.time()
        try:
            rec["stages"][name] = {"ok": True, **fn(), "seconds": round(time.time() - t0, 1)}
        except Exception as e:                                          # noqa: BLE001 - the failure IS the result of this check
            rec["stages"][name] = {"ok": False, "error": f"{type(e).__name__}: {str(e)[:600]}", "seconds": round(time.time() - t0, 1)}
            print(f"STAGE FAILED {name}: {rec['stages'][name]['error']}", flush=True)
        write_json_atomic(out / "smolvlm_fit_partial.json", rec)
        return rec["stages"][name]["ok"]

    ad = SmolVLM2Adapter("fp16", batch_size=sc["eval_batch_size"], dry_run=args.dry_run, lora_r=sc["train"]["lora_r"])

    def frozen_load():
        ad.load()
        bad = finite_probe(ad, items)
        if bad and not args.dry_run:                                     # fp16 overflow: record it, retry once in fp32
            rec["fp16_nonfinite_batches"] = bad
            import gc
            ad.model = None
            gc.collect()
            s6._free()
            fp32 = SmolVLM2Adapter("fp32", batch_size=sc["eval_batch_size"], lora_r=sc["train"]["lora_r"])
            fp32.load()
            ad.__dict__.update(fp32.__dict__)
        return {"describe": ad.describe(), "nonfinite_batches_probe_fp16": bad}

    def frozen_eval():
        p = ad.predict(items, save_logprobs=args.save_logprobs)
        write_json_atomic(out / "smolvlm_frozen_preds.json", build_prediction_record(p, items, args.save_logprobs))
        return {"sec_per_eval_item": round(p.seconds_per_item, 4), "nonfinite_batches": p.nonfinite_batches, **score_all(rows, held, p.answers, cfg8)}

    def train_and_eval():
        import gc
        ad.model = None
        gc.collect()
        s6._free()
        ad.load(trainable=True)
        train, _sha = s8.training_rows(cfg8, sc["train_arm"], sc["train_seed"])
        log = ad.train(train, {**sc["train"]}, sc["train_seed"])
        n10 = min(10, len(log["losses"]))
        res = {"train_steps": log["steps"], "train_seconds": round(log["seconds"], 1), "seconds_per_step": round(log.get("seconds_per_step", 0.0), 3),
               "peak_gpu_gb": log.get("peak_gpu_gb"), "lora": log.get("lora"),
               "loss_first10": round(sum(log["losses"][:n10]) / n10, 4) if n10 else None, "loss_last10": round(sum(log["losses"][-n10:]) / n10, 4) if n10 else None,
               "losses_finite": all(l == l and abs(l) != float("inf") for l in log["losses"])}
        p = ad.predict(items, save_logprobs=args.save_logprobs)
        write_json_atomic(out / "smolvlm_trained_preds.json", build_prediction_record(p, items, args.save_logprobs))
        return {**res, "after_training": {"sec_per_eval_item": round(p.seconds_per_item, 4), "nonfinite_batches": p.nonfinite_batches, **score_all(rows, held, p.answers, cfg8)}}

    def d3():
        """D3 (amendment 1): the frozen SmolVLM2 on the same CLEVR sample as D1, same rule. Cannot change the Qwen D1 verdict."""
        cc = CFG["clevr"]
        items_all, reports, manifest, json_bytes = clevr_sample(args)
        write_json_atomic(out / "smolvlm_clevr_manifest.json", {"BANNER": BANNER, "url": cc["url"], "files": manifest,
                                                               "total_bytes": sum(m["bytes"] for m in manifest)})
        citems = [{"key": i["key"], "path": str(DATA / "images" / i["split"] / i["image_filename"]), "question": i["question"], "template": i["template"],
                   "truth": i["truth"]} for i in items_all]
        p = ad.predict(citems, save_logprobs=args.save_logprobs)
        write_json_atomic(out / "smolvlm_clevr_preds.json", build_prediction_record(p, citems, args.save_logprobs))
        rule = {"max_conflict_pct": cc["qualify_max_conflict_pct"], "min_conflict_items": cc["qualify_min_conflict_items"]}
        frows = clevr.family_report(items_all, p.answers, rule, qualify_split=cc["held_out_split"])
        r3 = {"BANNER": BANNER, "fingerprint": fp, "dry_run": args.dry_run, "rule": rule, "resolution": RES, "model": f"SmolVLM2-2.2B-Instruct (frozen, {ad.dtype_name})",
              "note": "D3 (amendment 1): the Qwen D1 verdict is final; this cannot change it.", "sampling": reports, "families": frows,
              "sec_per_eval_item": round(p.seconds_per_item, 4), "n_items": len(citems), "nonfinite_batches": p.nonfinite_batches, "complete": True}
        write_json_atomic(out / "smolvlm_clevr_headroom.json", r3)
        (out / "smolvlm_clevr_headroom.md").write_text(clevr_md(r3, "Stage 8c / D3: SmolVLM2 frozen headroom on CLEVR CoGenT"))
        return {"families_valB": {r["family"]: {"n_conflict": r["n_conflict"], "conflict_pct": r["conflict_pct"], "qualifies": r.get("qualifies")} for r in frows if r["split"] == cc["held_out_split"]},
                "sec_per_eval_item": r3["sec_per_eval_item"], "nonfinite_batches": p.nonfinite_batches}

    ok_load = stage("load_frozen", frozen_load)
    ok_eval = ok_load and stage("frozen_eval", frozen_eval)
    if ok_load:
        stage("clevr_frozen_headroom_D3", d3)          # needs the frozen weights, so it runs before the LoRA stage replaces the model
    if ok_eval:
        stage("lora_train_and_eval", train_and_eval)
    rec.update(complete=True, env=s4.env_info() if not args.dry_run else {})
    write_json_atomic(path, rec)
    (out / "smolvlm_fit.md").write_text(smol_md(rec))
    print(smol_md(rec), flush=True)


def smol_md(rec):
    L = [f"# Stage 8c / D2: SmolVLM2 fit check", "", f"**{rec['BANNER']}**", "",
         f"`{rec['model_id']}` revision `{rec['revision']}`, {rec['resolution']} px (native tile, no image splitting), {rec['n_eval_items']} eval items (Stage 8 set: 1500 seen + 986 compare_cx).", ""]
    if rec["dry_run"]:
        L += ["**DRY RUN: no model was loaded; predictions equal the true answers.**", ""]
    for name, s in rec["stages"].items():
        L += [f"## {name}: {'ok' if s['ok'] else 'FAILED'} ({s['seconds']} s)", "", "```", json.dumps({k: v for k, v in s.items() if k not in ('ok', 'seconds')}, indent=1), "```", ""]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["prepare", "clevr", "smolvlm", "all"])
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-save-logprobs", action="store_true", help="owner rule: log-probs are saved by default")
    ap.add_argument("--skip-version-check", action="store_true")
    ap.add_argument("--dtype", default="auto", choices=["auto", "fp16", "bf16"])
    ap.add_argument("--load-4bit", action="store_true")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=16, help="inference batch size (Qwen part)")
    args = ap.parse_args()
    args.save_logprobs = not args.no_save_logprobs
    if args.cmd in ("smolvlm", "all") and not args.dry_run:
        check_imports()
    if args.cmd != "prepare":
        s4.require_gpu(args)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fp = fingerprint(args)
    if args.cmd in ("prepare", "smolvlm", "all"):
        s8.cmd_prepare(args)
    if args.cmd != "prepare" and not args.dry_run:
        s4.preflight(args)
        s4.login_hf()
    print(BANNER, flush=True)
    if args.cmd in ("clevr", "all"):
        cmd_clevr(args, out, fp)
    if args.cmd in ("smolvlm", "all"):
        cmd_smolvlm(args, out, fp)
    write_run_meta(out, {"stage8c": CFG, "args": {k: str(v) for k, v in vars(args).items()}}, stage="8c-checks", extra={"BANNER": BANNER, "fingerprint": fp})


if __name__ == "__main__":
    main()
