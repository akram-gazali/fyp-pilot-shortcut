"""Evaluator-only what-if shortcuts for held-out compare templates (PROTOCOL.md version 4 draft; DEV / PILOT ONLY).
A what-if applies a frozen filter-dropping rule to the LEFT count term of a compare program. It is computed with the same
executor as every other answer, never typed in, and it is never used to select training examples."""
from . import dsl
from .config import load_config
from .executor import answer_to_str, execute
from .shortcuts import apply_rule


def load_eval_shortcuts(path):
    return load_config(path)["shortcuts"]


def swap_left(program, rule):
    """The compare program with the rule applied to its left term only."""
    return dsl.GreaterThan(apply_rule(program.left, rule), program.right)


def swap_right(program, rule):
    """Stage 8: the compare program with the rule applied to its right term only (evaluator-only, like swap_left)."""
    return dsl.GreaterThan(program.left, apply_rule(program.right, rule))


def score_what_if(q, scene, shortcuts):
    """-> {"what_if": {name: {program_str, answer}}, "what_if_d_per_shortcut", "what_if_d"} for one question row."""
    prog = dsl.from_dict(q["program"])
    got = {}
    for s in shortcuts:
        if q["template"] in s["templates"]:
            if s["term"] not in ("left", "right"):
                raise ValueError(f"only the left or right term is supported, got {s['term']!r}")
            alt = (swap_left if s["term"] == "left" else swap_right)(prog, s["rule"])
            got[s["name"]] = {"program_str": dsl.to_str(alt), "answer": answer_to_str(execute(alt, scene))}
    flags = {n: int(v["answer"] != q["answer"]) for n, v in got.items()}
    return {"what_if": got, "what_if_d_per_shortcut": flags, "what_if_d": int(any(flags.values()))}
