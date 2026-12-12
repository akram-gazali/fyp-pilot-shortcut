"""ModelAdapter interface and the SmolVLM2 adapter's CPU-testable parts (Stage 8c, dev): no weights, no GPU."""
import pytest

from siftvqa.models import ModelAdapter, Predictions, answer_forms, answer_table, build_prediction_record
from siftvqa.models.base import first_single_token_form
from siftvqa.models.smolvlm2 import MODEL_ID, REVISION, RES, SmolVLM2Adapter


def enc(s):          # fake tokenizer: ' yes', ' no', 'yes', 'no', digits are one token; capitalised forms split in two
    return [len(s)] if s.strip() in ("yes", "no") or s.strip().isdigit() else [1, 2]


class Fake(ModelAdapter):
    name = "fake"

    def describe(self):
        return {"adapter": "fake"}

    def load(self, trainable=False):
        self.loaded = True

    def train(self, examples, cfg, seed):
        return {"steps": len(examples)}

    def predict(self, items, method="choice", save_logprobs=True):
        return Predictions({i["key"]: i["truth"] for i in items}, {i["key"]: {"yes": -0.1, "no": -2.3} for i in items})


def test_interface_is_abstract_and_fake_conforms():
    with pytest.raises(TypeError):
        ModelAdapter()
    f = Fake()
    f.load()
    p = f.predict([{"key": "a", "truth": "yes"}])
    rec = build_prediction_record(p, [{"key": "a"}])
    assert rec["answers"] == {"a": "yes"} and rec["logprobs_saved"] and rec["yes_minus_no"]["a"] == pytest.approx(2.2)
    assert not build_prediction_record(p, [{"key": "a"}], save_logprobs=False)["logprobs_saved"]


def test_answer_forms_and_table():
    assert answer_forms("yes") == ["yes", "Yes", " yes", " Yes"]
    table = answer_table(enc, ["exists_cs", "count_cs"])
    assert set(table["exists_cs"]) == {"yes", "no"} and len(table["count_cs"]) == 9
    with pytest.raises(ValueError):
        answer_table(lambda s: [1, 2], ["exists_cs"])              # nothing is a single token
    assert first_single_token_form(enc, "yes") == " yes"


def test_smolvlm_pins_and_dry_run():
    assert MODEL_ID == "HuggingFaceTB/SmolVLM2-2.2B-Instruct" and len(REVISION) == 40 and RES == 384
    ad = SmolVLM2Adapter(dry_run=True)
    ad.load(trainable=True)
    items = [{"key": "a", "path": "x", "question": "q", "template": "exists_cs", "truth": "no"}]
    p = ad.predict(items)
    assert p.answers == {"a": "no"} and p.logps["a"]["no"] == 0.0
    assert ad.train([], {"lr": 1e-4, "batch_size": 4}, 0)["dry_run"] is True
    d = ad.describe()
    assert d["revision"] == REVISION and d["image_splitting"] is False


def test_preflight_import_check_and_pin():
    import importlib.util

    from siftvqa.config import ROOT
    spec = importlib.util.spec_from_file_location("stage8c_checks", ROOT / "colab" / "stage8c_checks.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m.check_imports(("json",))                                   # present: no error
    with pytest.raises(SystemExit) as e:
        m.check_imports(("json", "definitely_not_installed_pkg"))
    assert "definitely_not_installed_pkg" in str(e.value)
    assert "num2words==0.5.14" in (ROOT / "requirements-gpu.txt").read_text()
    src = (ROOT / "colab" / "stage8c_checks.py").read_text()
    assert src.index("check_imports()") < src.index("s8.cmd_prepare(args)")        # before any data build or download
    assert src.index('"clevr_frozen_headroom_D3"') < src.index('stage("lora_train_and_eval"')   # D3 before the LoRA stage


def test_smolvlm_pool_loss_is_the_mean_cross_entropy_of_the_target_tokens():
    torch = pytest.importorskip("torch")
    from siftvqa.models.smolvlm2 import END, SmolVLM2Adapter
    vocab = {" yes": 5, " no": 6, "yes": 7, "no": 8, END: 9}

    class Fake:
        """Tokenizer + processor + model: left-padded ids; logits depend only on the position, so the loss is known by hand."""
        device = "cpu"

        class tokenizer:
            padding_side = "right"

        def __call__(self, text=None, images=None, input_ids=None, attention_mask=None, logits_to_keep=None, **kw):
            if input_ids is not None:
                logits = torch.zeros(*input_ids.shape, 12)
                logits[:, -3, 5] = 2.0                        # predicts the first target token (" yes")
                logits[:, -2, 9] = 1.0                        # predicts the end token
                return type("O", (), {"logits": logits})()
            seqs = []
            for t in text:
                body, ans = t[: t.index(" ", 1)], t[t.index(" ", 1):-len(END)]
                seqs.append([1] * len(body) + [vocab[ans], vocab[END]])
            n = max(map(len, seqs))
            return {"input_ids": torch.tensor([[0] * (n - len(s)) + s for s in seqs]), "attention_mask": torch.ones(len(seqs), n, dtype=torch.long)}

        def eval(self):
            return self

    f = Fake()
    ad = SmolVLM2Adapter(batch_size=2)
    ad.model, ad.proc, ad.dtype = f, f, torch.float32
    ad.encode = lambda s: [vocab[END]] if s == END else ([vocab[s[:-len(END)]], vocab[END]] if s.endswith(END) else [vocab[s]])
    ad.chat_text = lambda q, t: "Qxx"
    ad.load_image = lambda p: None
    rows = [{"question": "q", "template": "exists_cs", "answer": a, "image_path": "p"} for a in ("yes", "no")]
    got = ad.pool_loss(rows)
    lp_yes = torch.log_softmax(torch.eye(12)[5] * 2.0, 0)
    lp_end = torch.log_softmax(torch.eye(12)[9], 0)[9]
    want = [float(-(lp_yes[5] + lp_end) / 2), float(-(lp_yes[6] + lp_end) / 2)]
    assert got == pytest.approx(want, abs=1e-5) and got[0] < got[1]
