"""ModelAdapter: the four methods the framework needs from any VLM family (docs/architecture.md), plus the CPU-testable helpers they share.

  describe() -> dict                         what was loaded (id, revision, dtype, resolution), for the run record
  load(trainable) -> None                    weights (+ LoRA when trainable); never mutates global state silently
  train(examples, cfg, seed) -> dict         one LoRA fine-tune; log with steps, losses, seconds, peak memory
  predict(items, method, save_logprobs=True) -> Predictions   choice scoring; log-probs of EVERY candidate saved by default

Choice scoring needs each candidate answer to be ONE first token. Families differ in how the answer starts (a leading space after
'Assistant:' in some chat templates), so each adapter builds its candidate forms with `answer_forms` and the table with `answer_table`."""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from siftvqa import formats


@dataclass
class Predictions:
    answers: dict                                 # key -> chosen answer
    logps: dict = field(default_factory=dict)     # key -> {answer: log-prob of its best surface form}; filled when save_logprobs
    seconds_per_item: float = 0.0
    nonfinite_batches: int = 0                    # batches whose logits contained inf/nan (fp16 overflow check)


class ModelAdapter(ABC):
    name = "abstract"

    @abstractmethod
    def describe(self) -> dict: ...

    @abstractmethod
    def load(self, trainable: bool = False) -> None: ...

    @abstractmethod
    def train(self, examples: list, cfg: dict, seed: int) -> dict: ...

    @abstractmethod
    def predict(self, items: list, method: str = "choice", save_logprobs: bool = True) -> Predictions: ...


def answer_forms(answer, leading_space=True):
    """Surface forms whose first token can stand for an answer: plain, capitalised, and (if the chat template ends right after a colon) with a leading space."""
    base = formats.surface_forms(answer)
    forms = list(base)
    if leading_space:
        forms += [" " + b for b in base]
    return forms


def answer_table(encode, templates, leading_space=True):
    """{template: {answer: [token ids]}}. `encode(str) -> list of ids` (no special tokens). Forms that are not ONE token are dropped;
    an answer left with no form raises, so a family whose tokenizer splits the candidates cannot be scored by accident."""
    table = {}
    for t in set(templates):
        table[t] = {}
        for ans in formats.candidates(t):
            ids = []
            for s in answer_forms(ans, leading_space):
                enc = encode(s)
                if len(enc) == 1:
                    ids.append(enc[0])
            if not ids:
                raise ValueError(f"no single-token form for candidate {ans!r} of template {t!r}")
            table[t][ans] = sorted(set(ids))
    return table


def first_single_token_form(encode, answer, leading_space=True):
    """The string used as the TRAINING target for an answer: the first form (leading-space form first) that is one token."""
    for s in ([" " + answer] if leading_space else []) + [answer]:
        if len(encode(s)) == 1:
            return s
    raise ValueError(f"no single-token training form for {answer!r}")


def build_prediction_record(preds, items, save_logprobs=True):
    """Plain-JSON record of a predict() call (what the jobs write next to their run file)."""
    rec = {"answers": preds.answers, "seconds_per_item": round(preds.seconds_per_item, 4), "nonfinite_batches": preds.nonfinite_batches,
           "n": len(items), "logprobs_saved": bool(save_logprobs and preds.logps)}
    if rec["logprobs_saved"]:
        rec["logps"] = {k: {a: round(float(v), 4) for a, v in d.items()} for k, d in preds.logps.items()}
        yn = {k: d["yes"] - d["no"] for k, d in preds.logps.items() if "yes" in d and "no" in d}
        rec["yes_minus_no"] = {k: round(float(v), 4) for k, v in yn.items()}
    return rec
