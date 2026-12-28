"""Question templates. Each template builds a *program*; the English question is
generated from the program (never the other way round)."""
from . import dsl
from .executor import answer_to_str, execute

TEMPLATES = ["count_cs", "exists_cs", "compare_shape", "compare_cs"]
# Held-out combination of the DEV split only. Deliberately NOT in TEMPLATES: adding it there would change
# the generated pool and test set.
DEV_HELD_OUT = "compare_cc"
# DEV held-out of the Stage 6c check (PROTOCOL.md version 4 draft). Also kept out of TEMPLATES.
DEV_HELD_OUT_6C = "compare_cx"
# Stage 8 headroom candidate (PROTOCOL.md version 5 draft): colour-only count against a colour+shape count, i.e. the colour+shape
# term is on the RIGHT. Dev only; kept out of TEMPLATES.
DEV_CANDIDATE_CR = "compare_cr"


# Stage 11a (dev): compositional-split templates. Dev only; kept out of TEMPLATES so the main generator and every existing output are unchanged.
DEV_COV_TEMPLATES = ("count_c", "count_s", "exists_c", "exists_s", "left_cc")
TIE_PX = 8          # left_cc: a question whose answer depends on an x-gap under this many pixels is never sampled


def _cs(color, shape):
    return dsl.FilterColor(dsl.FilterShape(dsl.Scene(), shape), color)


def _s(shape):
    return dsl.FilterShape(dsl.Scene(), shape)


def _color(color):
    return dsl.FilterColor(dsl.Scene(), color)


def build_program(template, params):
    if template == "count_cs":
        return dsl.Count(_cs(params["color"], params["shape"]))
    if template == "exists_cs":
        return dsl.Exists(_cs(params["color"], params["shape"]))
    if template == "compare_shape":
        return dsl.GreaterThan(dsl.Count(_s(params["shape_a"])), dsl.Count(_s(params["shape_b"])))
    if template == "compare_cs":  # colour+shape on one side only: the held-out combination
        return dsl.GreaterThan(
            dsl.Count(_cs(params["color"], params["shape_a"])), dsl.Count(_s(params["shape_b"]))
        )
    if template == DEV_HELD_OUT:  # two colour filters compared: unseen in the dev pool
        return dsl.GreaterThan(dsl.Count(_color(params["color_a"])), dsl.Count(_color(params["color_b"])))
    if template == DEV_HELD_OUT_6C:  # colour+shape count against a colour-only count: same structure as compare_cs
        return dsl.GreaterThan(dsl.Count(_cs(params["color"], params["shape"])), dsl.Count(_color(params["color_b"])))
    if template == DEV_CANDIDATE_CR:
        return dsl.GreaterThan(dsl.Count(_color(params["color_b"])), dsl.Count(_cs(params["color"], params["shape"])))
    if template == "count_c":
        return dsl.Count(_color(params["color"]))
    if template == "count_s":
        return dsl.Count(_s(params["shape"]))
    if template == "exists_c":
        return dsl.Exists(_color(params["color"]))
    if template == "exists_s":
        return dsl.Exists(_s(params["shape"]))
    if template == "left_cc":
        return dsl.LeftOf(_color(params["color_a"]), _color(params["color_b"]))
    raise ValueError(template)


def _phrase(p, plural=True):
    """Noun phrase for an ObjSet program, e.g. 'blue squares'."""
    color = shape = None
    while not isinstance(p, dsl.Scene):
        if isinstance(p, dsl.FilterColor):
            color = p.color
        elif isinstance(p, dsl.FilterShape):
            shape = p.shape
        p = p.child
    noun = (shape + ("s" if plural else "")) if shape else ("objects" if plural else "object")
    return f"{color} {noun}" if color else noun


def question_text(p):
    """Natural-language question generated from a program."""
    if isinstance(p, dsl.Count):
        return f"How many {_phrase(p.child)} are there?"
    if isinstance(p, dsl.Exists):
        return f"Is there a {_phrase(p.child, plural=False)}?"
    if isinstance(p, dsl.GreaterThan):
        return f"Are there more {_phrase(p.left.child)} than {_phrase(p.right.child)}?"
    if isinstance(p, dsl.LeftOf):
        return f"Is there a {_phrase(p.left, plural=False)} to the left of a {_phrase(p.right, plural=False)}?"
    raise ValueError(p)


# Stage 12 (PROTOCOL.md "Stage 12"): the question wordings asked about one compare_cs program. New functions only: question_text above is
# unchanged, so every earlier build stays byte-identical. w_more IS question_text.
WORDINGS = ("w_more", "w_fewer", "w_scope", "w_same", "w_order")


def wording_text(wording, program):
    """program: a compare_cs GreaterThan (colour+shape count against a shape count)."""
    a, b = _phrase(program.left.child), _phrase(program.right.child)
    if wording == "w_more":
        return question_text(program)
    if wording == "w_fewer":
        return f"Are there fewer {a} than {b}?"
    if wording == "w_scope":
        return f"Are there more {a} than {b} of any colour?"
    if wording == "w_same":
        return f"Are there the same number of {a} as {b}?"
    if wording == "w_order":
        return f"Are there fewer {b} than {a}?"
    raise ValueError(wording)


def wording_answer(wording, c1, c2):
    """Truth of each wording from the two counts (c1 = the colour+shape target, c2 = the shape)."""
    if wording in ("w_more", "w_scope"):
        yes = c1 > c2
    elif wording == "w_fewer":
        yes = c1 < c2
    elif wording == "w_same":
        yes = c1 == c2
    elif wording == "w_order":
        yes = c2 < c1
    else:
        raise ValueError(wording)
    return "yes" if yes else "no"


def _candidates(template, cfg):
    colors, shapes = cfg["colors"], cfg["shapes"]
    if template in ("count_cs", "exists_cs"):
        return [{"color": c, "shape": s} for c in colors for s in shapes]
    if template == "compare_shape":
        return [{"shape_a": a, "shape_b": b} for a in shapes for b in shapes if a != b]
    if template == "compare_cs":
        return [
            {"color": c, "shape_a": a, "shape_b": b}
            for c in colors for a in shapes for b in shapes if a != b
        ]
    if template == DEV_HELD_OUT:
        return [{"color_a": a, "color_b": b} for a in colors for b in colors if a != b]
    if template in (DEV_HELD_OUT_6C, DEV_CANDIDATE_CR):
        return [{"color": c, "shape": s, "color_b": b} for c in colors for s in shapes for b in colors if b != c]
    if template in ("count_c", "exists_c"):
        return [{"color": c} for c in colors]
    if template in ("count_s", "exists_s"):
        return [{"shape": s} for s in shapes]
    if template == "left_cc":
        return [{"color_a": a, "color_b": b} for a in colors for b in colors if a != b]
    raise ValueError(template)


def tie_ambiguous(template, params, scene):
    """left_cc only: both colours present and the leftmost A and the rightmost B centres less than TIE_PX apart in x."""
    if template != "left_cc":
        return False
    a = [o["x"] for o in scene["objects"] if o["color"] == params["color_a"]]
    b = [o["x"] for o in scene["objects"] if o["color"] == params["color_b"]]
    return bool(a and b) and abs(min(a) - max(b)) < TIE_PX


def sample_params(template, scene, cfg, rng, allowed=None):
    """Choose the desired answer class first, then a parameter that gives it.

    count_cs: answer class uniform over the feasible values in 0..count_max_target.
    exists_cs / compare_*: "yes" with probability p_yes (falls back to the other class
    if the scene cannot give the wanted one). Answer balance is on purpose, not luck.
    allowed (Stage 11a, default None = unchanged): a set of parameter tuples (the values of the candidate dict, in order) the question may use.
    """
    by_answer = {}
    for params in _candidates(template, cfg):
        if allowed is not None and tuple(params.values()) not in allowed:
            continue
        if tie_ambiguous(template, params, scene):
            continue
        a = answer_to_str(execute(build_program(template, params), scene))
        by_answer.setdefault(a, []).append(params)
    if template in ("count_cs", "count_c", "count_s"):
        feasible = sorted(a for a in by_answer if int(a) <= cfg["count_max_target"])
        # answer 0 is always feasible and would dominate; its weight is a config knob
        weights = [cfg.get("count_zero_weight", 1.0) if a == "0" else 1.0 for a in feasible]
        wanted = rng.choices(feasible, weights)[0]
    else:
        wanted = "yes" if rng.random() < cfg["p_yes"] else "no"
        if wanted not in by_answer:
            wanted = "no" if wanted == "yes" else "yes"
    return rng.choice(by_answer[wanted])
