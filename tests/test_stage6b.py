"""Stage 6b: dose arms, label report, yes/no margin, trimmed evaluation, analysis and the fixed decision rules."""
import importlib.util
import json
from collections import Counter

import pytest

from siftvqa.config import ROOT, load_config, sha256_file
from siftvqa.devdata import biased_pool, d1_report, dev_scenes, main_scene_hashes, pool_candidates
from siftvqa.diagnostics import auc, count_conflict_errors, relevant_edit_yesno
from siftvqa.labels import label_stats, tvd
from siftvqa.selectors import bucket_of, run_all_arms, select_dose
from siftvqa.shortcuts import load_shortcuts
from siftvqa.variance import analyse_dose, dose_rule, dose_summary_md

GCFG = load_config(ROOT / "configs" / "generator.yaml")
DCFG = load_config(ROOT / "configs" / "dev.yaml")
CFG = load_config(ROOT / "configs" / "stage6b.yaml")
SCFG = {**load_config(ROOT / "configs" / "selection.yaml"), "budget": 50}
SHORTCUTS = load_shortcuts(ROOT / "configs" / "shortcuts.yaml")
B = SCFG["n_objects_buckets"]


@pytest.fixture(scope="module")
def pool():
    forbidden = main_scene_hashes({**GCFG, "n_scenes": 100})
    scenes, _ = dev_scenes(GCFG, "dev", "pool", 900, forbidden)
    small = {**DCFG, "pool_size": {"count_cs": 600, "exists_cs": 500, "compare_shape": 100}}
    return biased_pool(pool_candidates(scenes, small, GCFG, SHORTCUTS), 0.80, small)


def quota(by_id, ids):
    return Counter((by_id[i]["template"], by_id[i]["answer"], bucket_of(by_id[i]["n_objects"], B)) for i in ids)


def test_dose_arms_keep_labels_hit_the_dose_and_are_nested(pool):
    by_id = {r["qid"]: r for r in pool}
    arms, _q, plan = run_all_arms(pool, SCFG, 0)
    sa = arms["shortcut_aware"][0]
    eligible = lambda ids: {i for i in ids if by_id[i]["d"]}
    d1 = {}
    for f in (0.0, 0.3, 0.5, 1.0):
        ids, info = select_dose(pool, sa, f, 0, B)
        assert len(set(ids)) == len(ids) == len(sa)
        assert quota(by_id, ids) == quota(by_id, sa)                  # same template, answer and bucket counts
        assert info["eligible"] == {"count_cs": plan["count_cs"], "exists_cs": plan["exists_cs"] - plan["exists_yes"]}
        for t, n in info["eligible"].items():
            assert sum(by_id[i]["d"] for i in ids if by_id[i]["template"] == t) == info["d1_kept"][t] == round(f * n)
        shared = [i for i in sa if by_id[i]["template"] == "compare_shape" or by_id[i]["answer"] == "yes" and by_id[i]["template"] == "exists_cs"]
        assert set(shared) <= set(ids)
        assert select_dose(pool, sa, f, 0, B)[0] == ids               # deterministic
        d1[f] = eligible(ids)
    assert select_dose(pool, sa, 1.0, 0, B)[0] == sa and not d1[0.0]
    assert d1[0.3] <= d1[0.5] <= d1[1.0]
    with pytest.raises(ValueError):
        select_dose([r for r in pool if r["d"] or r["qid"] in sa], sa, 0.3, 0, B)      # no d=0 supply: fail loudly


def test_config_and_stage6_inputs_are_unchanged():
    assert CFG["arms"] == ["matched_random", "sa_d030", "sa_d050", "shortcut_aware"]
    assert (CFG["epochs"], CFG["lr"], CFG["seeds"]) == (1, 0.00005, [0, 1, 2, 3, 4])
    s6 = json.loads((ROOT / "data" / "manifests" / "stage6_dev_manifest.json").read_text())
    assert sha256_file(ROOT / "configs" / "dev.yaml") == s6["config_sha256"]["dev"]
    s6b = json.loads((ROOT / "data" / "manifests" / "stage6b_manifest.json").read_text())
    assert s6b["stage6_manifest_sha256"] == sha256_file(ROOT / "data" / "manifests" / "stage6_dev_manifest.json")
    assert s6b["config_sha256"]["stage6b"] == sha256_file(ROOT / "configs" / "stage6b.yaml")


def test_stage6b_code_never_reads_a_test_file():
    for f in ("colab/stage6b_dose.py", "scripts/build_stage6b.py", "scripts/analyse_stage6b.py",
              "src/siftvqa/diagnostics.py", "src/siftvqa/labels.py"):
        text = (ROOT / f).read_text()
        assert "test.jsonl" not in text and "test_edits" not in text and '"splits" /' not in text and "SPL" not in text, f


def test_label_stats_and_tvd():
    rows = [{"template": "count_cs", "answer": a, "d": d, "n_objects": 3} for a, d in (("0", 1), ("0", 0), ("1", 1))]
    st = label_stats(rows, B)["count_cs"]
    assert st["answers"] == {"0": 2, "1": 1} and st["d1"] == 2 and st["d1_by_answer"] == {"0": 1, "1": 1}
    assert tvd({"0": 2, "1": 2}, {"0": 1, "1": 1}) == 0 and tvd({"0": 4}, {"1": 4}) == 1 and tvd({"0": 3, "1": 1}, {"0": 1, "1": 3}) == 0.5


def test_auc_margins_and_count_errors():
    assert auc([2, 3], [0, 1]) == 1 and auc([0, 1], [2, 3]) == 0 and auc([1, 1], [1, 1]) == 0.5
    assert auc([3, 1], [2, 0]) == 0.75 and auc([], [1]) is None
    edits = [{"qid": f"q{i}", "template": "compare_cc", "relevant_scene": f"r{i}", "answers": {"relevant": a}}
             for i, a in enumerate(["yes", "yes", "no", "no"])]
    logps = {f"r{i}": {"yes": y, "no": 0.0} for i, y in enumerate([3.0, 1.0, 2.0, -1.0])}
    preds = {f"r{i}": "yes" if logps[f"r{i}"]["yes"] > 0 else "no" for i in range(4)}
    out = relevant_edit_yesno(edits, preds, logps, "compare_cc")
    assert out["true_yes"] == {"n": 2, "correct": 2} and out["true_no"] == {"n": 2, "correct": 1} and out["auc"] == 0.75
    assert relevant_edit_yesno(edits, preds, {}, "compare_cc")["auc"] is None
    rows = [{"qid": str(i), "template": "count_cs", "d": 1, "answer": "4"} for i in range(4)]
    c = count_conflict_errors(rows, {"0": "4", "1": "3", "2": "5", "3": "yes"})["true_3_plus"]
    assert c == {"n": 4, "correct": 1, "under": 1, "over": 1, "other": 1}


def test_choice_scoring_keeps_logprobs_without_changing_predictions():
    torch = pytest.importorskip("torch")
    spec = importlib.util.spec_from_file_location("s4t", ROOT / "colab" / "stage4_feasibility.py")
    s4 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s4)
    s4.load_image = lambda p, r: p
    s4.chat_text = lambda *a, **k: "p"
    s4.candidate_token_ids = lambda proc, t: {"exists_cs": {"yes": [1], "no": [2]}}
    torch.cuda.synchronize = lambda: None

    class Enc(dict):
        def to(self, _d):
            return self

    class Proc:
        tokenizer = type("T", (), {})()

        def __call__(self, text, **_k):
            return Enc(n=len(text))

    class Model:
        device = "cpu"

        def eval(self):
            pass

        def __call__(self, n, logits_to_keep=1):
            logits = torch.zeros(n, 1, 4)
            logits[:, 0, 1] = 2.0
            return type("O", (), {"logits": logits})()

    items = [{"key": "a", "path": "x", "question": "q", "template": "exists_cs"}]
    kept = {}
    with_keep, _ = s4.run_choice(Model(), Proc(), items, 224, 1, keep=kept)
    without, _ = s4.run_choice(Model(), Proc(), items, 224, 1)
    assert with_keep == without == {"a": "yes"} and kept["a"]["yes"] > kept["a"]["no"]


def make_runs(joint, seen, conflict):
    runs = []
    for arm in CFG["arms"]:
        for s in CFG["seeds"]:
            items = {f"q{i}": int(i < joint[arm][s]) for i in range(100)}
            counts = {"count_cs": {"answer_counts": {"0": 1}}}
            runs.append({"arm": arm, "seed": s, "joint_items": items, "loss_last10": 0.1,
                         "selected_d1": {"by_template": counts, "shortcut_applicable": {"d1_pct": 1.0}},
                         "joint": {"held_out": {"joint_pct": float(joint[arm][s])}},
                         "plain": {"held_out_pct": 90.0, "seen_pct": seen[arm]},
                         "conflict": {"all_with_a_shortcut": {"conflict_pct": conflict[arm], "consistent_pct": 90.0}},
                         "diagnostics": {"relevant_edit": {"true_yes": {"n": 1, "correct": 1}, "true_no": {"n": 1, "correct": 1}, "auc": 0.9},
                                         "count_conflict": {"true_3_plus": {"n": 1, "correct": 1, "under": 0, "over": 0}}}})
    return runs


def test_analysis_applies_the_fixed_rules():
    joint = {"matched_random": [70, 71, 72, 70, 71], "sa_d030": [74, 75, 76, 74, 75],
             "sa_d050": [78, 79, 80, 78, 79], "shortcut_aware": [85, 86, 87, 85, 86]}
    seen = {"matched_random": 96.0, "sa_d030": 95.0, "sa_d050": 94.0, "shortcut_aware": 93.0}      # 1.0 fails the guard
    conflict = {"matched_random": 90.0, "sa_d030": 90.0, "sa_d050": 89.0, "shortcut_aware": 95.0}  # 0.5 below on conflict
    runs = make_runs(joint, seen, conflict)
    an = analyse_dose(runs, None, CFG, 355)
    assert an["dose_rule"]["chosen"] == "sa_d030"
    sd = an["seed_sd_joint_heldout"]
    assert sd["df"] == 16 and sd["pooled_points"] == pytest.approx(0.837, abs=1e-3) and sd["promising"]
    assert sd["ci95"][0] < sd["pooled_points"] < sd["ci95"][1]
    assert an["minus_baseline"]["sa_d030"]["joint_heldout"]["mean"] == 4.0
    assert an["BANNER"] in dose_summary_md(an)
    with pytest.raises(ValueError):
        analyse_dose(runs[:-1], None, CFG, 355)                       # nothing may be dropped
    noisy = {a: [60, 70, 80, 65, 75] for a in CFG["arms"]}
    bad = analyse_dose(make_runs(noisy, seen, {a: 80.0 if a != "matched_random" else 90.0 for a in CFG["arms"]}), None, CFG, 355)
    assert not bad["seed_sd_joint_heldout"]["promising"] and "8 seeds" in bad["seed_sd_joint_heldout"]["consequence"]
    assert bad["dose_rule"]["chosen"] is None and "none is carried" in bad["dose_rule"]["statement"]


def test_dose_rule_boundaries_and_ties():
    def comp(j, seen, conf):
        return {"joint_heldout": {"a": {"mean": j}}, "plain_seen": {"difference_a_minus_b": {"mean": seen}},
                "conflict": {"difference_a_minus_b": {"mean": conf}}}
    doses = CFG["doses"]
    r = dose_rule({"sa_d050": comp(80, -2.0, 0.0), "sa_d030": comp(80, 0, 1), "shortcut_aware": comp(90, -2.01, 5)}, doses, 2.0)
    assert r["chosen"] == "sa_d030"                                   # guard fails just past 2; tie goes to the lower dose
    assert dose_rule({"sa_d050": comp(80, -2.0, 0.0)}, doses, 2.0)["chosen"] == "sa_d050"
