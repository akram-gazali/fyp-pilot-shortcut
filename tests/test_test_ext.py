import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_extension_builder_never_opens_a_test_file():
    src = (ROOT / "scripts" / "build_test_ext.py").read_text()
    assert not re.search(r"splits|test_edits|test\.jsonl|scene_split", src)


def test_extension_manifest_is_consistent():
    m = json.loads((ROOT / "data" / "manifests" / "test_ext_manifest.json").read_text())
    c = m["counts"]
    assert m["namespace"] == "test_ext" and c["scenes"] == 1500 and c["questions"] == 6000
    assert c["heldout_questions"] == 1500 and c["label_audit_mismatches"] == 0
    assert c["heldout_conflict_items"] == sum(c["conflict_intended_answers"].values())
    assert set(c["conflict_intended_answers"]) <= {"no", "yes"}


def test_extension_scenes_are_new_and_distinct(tmp_path):
    from siftvqa.config import load_config
    from siftvqa.leakage import scene_hash
    from siftvqa.scene import sample_scene
    from siftvqa.seeding import make_rng
    import importlib.util
    spec = importlib.util.spec_from_file_location("bte", ROOT / "scripts" / "build_test_ext.py")
    bte = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bte)
    g, e = load_config(ROOT / "configs" / "generator.yaml"), {**load_config(ROOT / "configs" / "test_ext.yaml"), "n_scenes": 5}
    main = {scene_hash(sample_scene(g, make_rng(g["seed"], "scene", i), f"s{i:05d}")) for i in range(60)}
    sc, _ = bte.new_scenes(g, e, set(main))
    assert [s["scene_id"] for s in sc] == [f"x{i:05d}" for i in range(5)]
    assert not ({scene_hash(s) for s in sc} & main)
