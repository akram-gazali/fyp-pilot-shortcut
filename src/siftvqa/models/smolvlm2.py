"""SmolVLM2 adapter (Stage 8c second-model fit check; DEV / PILOT ONLY). Model pinned by id AND revision.

Choices that differ from Qwen2.5-VL (all stated in PROTOCOL.md "Stage 8c"):
  * resolution 384 (the vision tower's native tile; image splitting OFF, so every image is 81 visual tokens); 224 would need interpolated
    position embeddings, which this processor does not do;
  * the chat template ends with 'Assistant:', so answers start with a leading space: candidate forms include ' yes', ' no', ' 3', ...;
  * training target = ' <answer><end_of_utterance>', loss on those tokens only;
  * LoRA r=16, alpha=32, dropout 0.05 on the language model's attention and MLP projections only (vision tower and connector frozen);
    adapters are fp32 on an fp16 base (as for Qwen), with fp16 loss scaling.
All torch / transformers imports are lazy: the module imports on a CPU box and `dry_run=True` needs no weights."""
import random
import time

from siftvqa import formats

from .base import ModelAdapter, Predictions, answer_table, eos_token_ids, first_single_token_form, greedy_generate

MODEL_ID = "HuggingFaceTB/SmolVLM2-2.2B-Instruct"
REVISION = "be92141c8d0ceb98596a923c308ac2bbb4a7c466"
RES = 384
LORA_REGEX = r".*(text_model|language_model).*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
END = "<end_of_utterance>"


class SmolVLM2Adapter(ModelAdapter):
    name = "smolvlm2-2.2b"

    def __init__(self, dtype="fp16", batch_size=8, dry_run=False, lora_r=16):
        self.dtype_name, self.bs, self.dry, self.lora_r = dtype, batch_size, dry_run, lora_r
        self.model = self.proc = self.dtype = None
        self.loaded_attn = None

    def describe(self):
        return {"adapter": self.name, "model_id": MODEL_ID, "revision": REVISION, "resolution": RES, "image_splitting": False,
                "dtype": self.dtype_name, "attn": self.loaded_attn, "lora_regex": LORA_REGEX, "lora_r": self.lora_r, "dry_run": self.dry}

    # ------------------------------------------------------------------ pure helpers (CPU-testable)
    def chat_text(self, question, template):
        return self.chat_raw(formats.prompt_text(question, template, "choice"))

    def chat_raw(self, text):
        """The chat prompt around `text` exactly as given (no answer-format suffix)."""
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]
        return self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def _to_dev(self, enc):
        """Move a processor batch to the GPU; floating tensors (pixel values) to the model dtype."""
        return {k: (v.to(self.model.device, self.dtype) if v.is_floating_point() else v.to(self.model.device)) for k, v in dict(enc).items()}

    def item_prompt(self, item):
        """The scoring prompt of one item. `answer_prefix` (Stage 12 count questions: a space) is text the answer is scored AFTER; items
        without it are unchanged."""
        return self.chat_text(item["question"], item["template"]) + item.get("answer_prefix", "")

    def encode(self, s):
        return self.proc.tokenizer.encode(s, add_special_tokens=False)

    def load_image(self, path):
        from PIL import Image
        return Image.open(path).convert("RGB").resize((RES, RES), Image.BICUBIC)

    # ------------------------------------------------------------------ model
    def load(self, trainable=False):
        if self.dry:
            return
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.dtype = {"fp16": torch.float16, "fp32": torch.float32}[self.dtype_name]
        self.proc = AutoProcessor.from_pretrained(MODEL_ID, revision=REVISION)
        ip = self.proc.image_processor
        ip.do_image_splitting = False
        ip.size = {"longest_edge": RES}
        ip.max_image_size = {"longest_edge": RES}
        if self.proc.tokenizer.pad_token is None:
            self.proc.tokenizer.pad_token = self.proc.tokenizer.eos_token
        err = None
        for attn in ("sdpa", "eager"):
            try:
                self.model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, revision=REVISION, torch_dtype=self.dtype,
                                                                         device_map={"": 0}, attn_implementation=attn)
                self.loaded_attn = attn
                break
            except Exception as e:                      # noqa: BLE001 - recorded, then the next attention implementation is tried
                err = e
        if self.model is None:
            raise err
        if trainable:
            self._add_lora()

    def _add_lora(self):
        from peft import LoraConfig, get_peft_model
        self.model.config.use_cache = False
        self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.model.enable_input_require_grads()
        cfg = LoraConfig(r=self.lora_r, lora_alpha=2 * self.lora_r, lora_dropout=0.05, target_modules=LORA_REGEX, task_type="CAUSAL_LM")
        self.model = get_peft_model(self.model, cfg, autocast_adapter_dtype=True)
        tr = {n: p for n, p in self.model.named_parameters() if p.requires_grad}
        if not tr:
            raise RuntimeError("LoRA regex matched no module")
        bad = [n for n in tr if "vision" in n or "connector" in n]
        if bad:
            raise RuntimeError(f"LoRA outside the language model: {bad[:3]}")
        if any(str(p.dtype) != "torch.float32" for p in tr.values()):
            raise RuntimeError("trainable parameters are not fp32")
        self.lora_summary = {"n_trainable_tensors": len(tr), "n_trainable_params": sum(p.numel() for p in tr.values())}

    # ------------------------------------------------------------------ train
    def _train_batch(self, rows, targets):
        prompts = [self.chat_text(r["question"], r["template"]) for r in rows]
        images = [[self.load_image(r["image_path"])] for r in rows]
        self.proc.tokenizer.padding_side = "right"
        full = [p + t + END for p, t in zip(prompts, targets)]
        enc_p = self.proc(text=prompts, images=images, return_tensors="pt", padding=True)
        enc = self.proc(text=full, images=images, return_tensors="pt", padding=True)
        labels = enc["input_ids"].clone()
        labels[enc["attention_mask"] == 0] = -100
        for i, n in enumerate(enc_p["attention_mask"].sum(1).tolist()):
            labels[i, :n] = -100
        enc["labels"] = labels
        return self._to_dev(enc)

    def train(self, examples, cfg, seed):
        if self.dry:
            return {"steps": 0, "losses": [], "seconds": 0.0, "dry_run": True}
        import torch
        opt = torch.optim.AdamW([p for p in self.model.parameters() if p.requires_grad], lr=cfg["lr"])
        scaler = torch.amp.GradScaler("cuda", enabled=(self.dtype == torch.float16))
        rng, losses, step, t0 = random.Random(seed), [], 0, time.time()
        targets = {a: first_single_token_form(self.encode, a) for a in {r["answer"] for r in examples}}
        torch.cuda.reset_peak_memory_stats()
        self.model.train()
        bs, max_steps = cfg["batch_size"], cfg.get("max_steps")
        for _ep in range(cfg.get("epochs", 1)):             # Stage 10a: each epoch reshuffles the same examples; epoch 1 = the one-pass order
            order = examples[:]
            if not cfg.get("fixed_order"):          # Stage 12B: the job gives the batches in order; default unchanged
                rng.shuffle(order)
            for i in range(0, len(order), bs):
                rows = order[i:i + bs]
                batch = self._train_batch(rows, [targets[r["answer"]] for r in rows])
                with torch.autocast("cuda", dtype=self.dtype):
                    loss = self.model(**batch).loss
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                losses.append(loss.item())
                step += 1
                if step % 10 == 0:
                    print(f"  step {step} loss {sum(losses[-10:]) / 10:.4f}", flush=True)
                if max_steps and step >= max_steps:
                    break
            if max_steps and step >= max_steps:
                break
        torch.cuda.synchronize()
        return {"steps": step, "losses": losses, "seconds": time.time() - t0, "seconds_per_step": (time.time() - t0) / max(1, step),
                "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2), "lora": getattr(self, "lora_summary", None)}

    # ------------------------------------------------------------------ pool loss (for loss_hard_mining)
    def pool_loss(self, rows):
        """Frozen-model loss of each row's true answer: mean CE over the same target tokens as training (answer + end token). Left padding,
        so the target tokens are the last positions. rows: dicts with question, template, answer, image_path. -> list of floats."""
        import torch

        from siftvqa.scoring import answer_loss
        self.proc.tokenizer.padding_side = "left"
        self.model.eval()
        targets = {a: first_single_token_form(self.encode, a) for a in {r["answer"] for r in rows}}
        tail = {a: self.encode(t + END) for a, t in targets.items()}
        n = {len(v) for v in tail.values()}
        if len(n) != 1:
            raise RuntimeError(f"answer targets differ in length: {tail}")
        n, out = n.pop(), []
        for i in range(0, len(rows), self.bs):
            chunk = rows[i:i + self.bs]
            texts = [self.chat_text(r["question"], r["template"]) + targets[r["answer"]] + END for r in chunk]
            enc = self._to_dev(self.proc(text=texts, images=[[self.load_image(r["image_path"])] for r in chunk], return_tensors="pt", padding=True))
            ids = enc["input_ids"][:, -n:]
            if ids.tolist() != [tail[r["answer"]] for r in chunk]:
                raise RuntimeError("the last tokens are not the target tokens")
            with torch.no_grad():
                try:
                    logits = self.model(**enc, logits_to_keep=n + 1).logits
                except TypeError:
                    logits = self.model(**enc).logits
                loss = answer_loss(logits[:, -(n + 1):], ids)
            if not torch.isfinite(loss).all():
                raise RuntimeError("non-finite pool loss")
            out += loss.cpu().tolist()
        return out

    # ------------------------------------------------------------------ generate (Stage 12: count_then_answer)
    def generate(self, items, max_new_tokens):
        """items: dicts with key, path, prompt. Greedy; same processor, padding side and image loading as choice scoring.
        -> {key: (text, cut_off)}."""
        self.proc.tokenizer.padding_side = "left"
        self.model.eval()
        eos = eos_token_ids(self.model, self.proc.tokenizer, (END,))
        out = {}
        for i in range(0, len(items), self.bs):
            chunk = items[i:i + self.bs]
            enc = self.proc(text=[self.chat_raw(c["prompt"]) for c in chunk], images=[[self.load_image(c["path"])] for c in chunk],
                            return_tensors="pt", padding=True)
            texts, cut = greedy_generate(self.model, self._to_dev(enc), self.proc.tokenizer, max_new_tokens, eos)
            out.update({c["key"]: (t, x) for c, t, x in zip(chunk, texts, cut)})
        return out

    # ------------------------------------------------------------------ predict
    def predict(self, items, method="choice", save_logprobs=True):
        """items: dicts with key, path, question, template, truth (and optionally answer_prefix). Candidate log-probs at the first answer position; the log-prob stored for an
        answer is the log-sum-exp over its single-token forms (plain, capitalised, leading-space variants)."""
        if self.dry:
            return Predictions({it["key"]: it["truth"] for it in items}, {it["key"]: {a: (0.0 if a == it["truth"] else -1.0) for a in formats.candidates(it["template"])}
                                                                   for it in items} if save_logprobs else {})
        import math

        import torch
        self.proc.tokenizer.padding_side = "left"
        self.model.eval()
        table = answer_table(self.encode, [it["template"] for it in items])
        out, lps, bad, t0 = {}, {}, 0, time.time()
        for i in range(0, len(items), self.bs):
            chunk = items[i:i + self.bs]
            enc = self.proc(text=[self.item_prompt(c) for c in chunk],
                            images=[[self.load_image(c["path"])] for c in chunk], return_tensors="pt", padding=True)
            enc = self._to_dev(enc)
            with torch.no_grad():
                try:
                    logits = self.model(**enc, logits_to_keep=1).logits[:, -1]
                except TypeError:
                    logits = self.model(**enc).logits[:, -1]
                bad += int(not torch.isfinite(logits).all())
                logp = torch.log_softmax(logits.float(), dim=-1).cpu()
            for row, c in enumerate(chunk):
                sc = {a: math.log(sum(math.exp(float(logp[row, t])) for t in ids) + 1e-30) for a, ids in table[c["template"]].items()}
                out[c["key"]] = max(sc, key=sc.get)
                if save_logprobs:
                    lps[c["key"]] = sc
            if (i // self.bs) % 20 == 0:
                print(f"  choice {i + len(chunk)}/{len(items)}", flush=True)
        torch.cuda.synchronize()
        return Predictions(out, lps, (time.time() - t0) / max(1, len(items)), bad)
