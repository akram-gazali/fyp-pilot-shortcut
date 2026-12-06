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


def score_what_if(q, scene, shortcuts):
    """-> {"what_if": {name: {program_str, answer}}, "what_if_d_per_shortcut", "what_if_d"} for one question row."""
    prog = dsl.from_dict(q["program"])
    got = {}
    for s in shortcuts:
        if q["template"] in s["templates"]:
            if s["term"] != "left":
                raise ValueError(f"only the left term is supported, got {s['term']!r}")
            alt = swap_left(prog, s["rule"])
            got[s["name"]] = {"program_str": dsl.to_str(alt), "answer": answer_to_str(execute(alt, scene))}
    flags = {n: int(v["answer"] != q["answer"]) for n, v in got.items()}
    return {"what_if": got, "what_if_d_per_shortcut": flags, "what_if_d": int(any(flags.values()))}
