"""Stage 11a analysis (DEV / PILOT ONLY, PROTOCOL.md "Stage 11a (dev): headroom pilot"). The Go rule only decides which split, if any, is taken to the
CoverSelect study; it is a proposal, not a claim. Pure Python."""
from statistics import mean, stdev

from .compsplit import BANNER
from .lengthstudy import _diff


def qualifies(cfg, id_, held, blind, chance, oracle_held):
    """The four conditions of the Go rule, at the longest length, per seed lists. All four must hold."""
    gap = [round(a - b, 2) for a, b in zip(id_, held)]
    gain = [round(o - h, 2) for o, h in zip(oracle_held, held)]
    c = {"1_gap_at_least": all(g >= cfg["rule_min_gap"] for g in gap), "2_heldout_below": all(h < cfg["rule_max_heldout"] for h in held),
         "3_blind_within_chance_margin": all(b <= chance + cfg["rule_blind_margin"] for b in blind),
         "4_oracle_gain": mean(gain) >= cfg["rule_min_oracle_gain"] and all(g > 0 for g in gain)}
    return {"gap_per_seed": gap, "oracle_gain_per_seed": gain, "conditions": c, "qualifies": all(c.values())}


def analyse_headroom(runs, frozen, cfg):
    """runs: run records; frozen: {split: frozen record}. Refuses incomplete, duplicated, mixed-fingerprint or dry/real mixed input."""
    seeds, eps, long_ = cfg["seeds"], cfg["epochs_list"], max(cfg["epochs_list"])
    by = {(r["split"], r["arm"], r["epochs"], r["seed"]): r for r in runs}
    want = [(sp, "random", e, s) for sp in cfg["splits"] for e in eps for s in seeds] + \
           [(sp, "oracle", cfg["oracle_epochs"], s) for sp in cfg["splits"] for s in seeds]
    missing = [k for k in want if k not in by]
    if missing or len(by) != len(runs) or len(runs) != len(want) or set(frozen) != set(cfg["splits"]):
        raise ValueError(f"runs missing, duplicated or unexpected (or a frozen run missing); missing: {missing[:6]}")
    recs = list(runs) + list(frozen.values())
    if len({r["dry_run"] for r in recs}) != 1 or len({r["fingerprint"] for r in recs}) != 1:
        raise ValueError("runs mix dry and real results or come from different fingerprints")
    st = lambda v: {"per_seed": v, "mean": round(mean(v), 3), "sd": round(stdev(v), 3)}
    out = {"BANNER": BANNER, "seeds": seeds, "epochs": eps, "config": {k: cfg[k] for k in ("batch_size", "lr", "lora_r", "resolution", "n_train")}, "splits": {}}
    for sp in cfg["splits"]:
        g = lambda arm, e, key: [by[sp, arm, e, s]["score"][key] for s in seeds]
        d = {"frozen": {k: frozen[sp]["score"][k] for k in ("id", "held", "gap", "blind", "chance")}, "chance": frozen[sp]["score"]["chance"], "random": {}}
        for e in eps:
            d["random"][str(e)] = {k: st(g("random", e, k)) for k in ("id", "held", "gap", "blind")}
            d["random"][str(e)]["loss_last10"] = [by[sp, "random", e, s].get("loss_last10") for s in seeds]
        oe = cfg["oracle_epochs"]
        d["oracle"] = {k: st(g("oracle", oe, k)) for k in ("id", "held", "gap")}
        d["oracle"]["loss_last10"] = [by[sp, "oracle", oe, s].get("loss_last10") for s in seeds]
        d["oracle_minus_random_heldout_at_4_epochs"] = _diff(g("oracle", oe, "held"), g("random", long_, "held"))
        d["per_type_at_4_epochs"] = {arm: [by[sp, arm, long_ if arm == "random" else oe, s]["score"]["per_type"] for s in seeds] for arm in ("random", "oracle")}
        d["go_rule"] = qualifies(cfg, g("random", long_, "id"), g("random", long_, "held"), g("random", long_, "blind"), d["chance"], g("oracle", oe, "held"))
        out["splits"][sp] = d
    ok = {sp: d for sp, d in out["splits"].items() if d["go_rule"]["qualifies"]}
    key = lambda sp: (round(mean(ok[sp]["go_rule"]["oracle_gain_per_seed"]), 2), round(mean(ok[sp]["go_rule"]["gap_per_seed"]), 2))
    out["qualifying_splits"] = sorted(ok, key=key, reverse=True)
    out["preferred_split"] = out["qualifying_splits"][0] if ok else None
    out["caveats"] = [f"{len(seeds)} seeds per arm and length: paired sd has {len(seeds) - 1} df; read the intervals, not the sign counts",
                      "dev/pilot study: no claim; the Go rule only decides whether and where a CoverSelect study is proposed",
                      "only the questions are held out: an object of a held-out combination can still appear in a training image as a distractor",
                      "in split Q the in-distribution and held-out items are different templates and the oracle has 100 examples per combination against the random arm's 200",
                      "one model (SmolVLM2 at 384 px), one budget (400 examples), constant learning rate; the 4-epoch runs repeat the same 400 examples"]
    return out


def summary_md(an, coverage=None):
    long_ = str(max(an["epochs"]))
    L = ["# Stage 11a: headroom pilot for compositional splits (dev, exploratory)", "", f"**{an['BANNER']}**", "",
         f"Seeds {an['seeds']}; epochs {an['epochs']} (oracle at {long_} only); lr {an['config']['lr']}, batch {an['config']['batch_size']}, "
         f"{an['config']['n_train']} training examples. Scores in points: yes/no balanced accuracy, counts plain accuracy; gap = in-distribution minus held-out.", "",
         "## Go rule (fixed in PROTOCOL.md before any run; a proposal, not a claim)", "",
         f"- Qualifying splits: **{an['qualifying_splits'] or 'none'}**; preferred (largest mean oracle-minus-random held-out, then largest gap): **{an['preferred_split']}**", "",
         "| split | 1 gap >= 10 in all seeds | 2 held-out < 90 | 3 blind <= chance + 10 | 4 oracle gain >= 5 mean, > 0 each | gap per seed | oracle gain per seed | qualifies |",
         "|---|---|---|---|---|---|---|---|"]
    for sp, d in an["splits"].items():
        c, r = d["go_rule"]["conditions"], d["go_rule"]
        L.append(f"| {sp} | {c['1_gap_at_least']} | {c['2_heldout_below']} | {c['3_blind_within_chance_margin']} | {c['4_oracle_gain']} | "
                 f"{r['gap_per_seed']} | {r['oracle_gain_per_seed']} | **{r['qualifies']}** |")
    L += ["", "## Scores per split", "", "| split | model | ID | held-out | gap | blind | chance |", "|---|---|---|---|---|---|---|"]
    for sp, d in an["splits"].items():
        f = d["frozen"]
        L.append(f"| {sp} | frozen | {f['id']} | {f['held']} | {f['gap']} | {f['blind']} | {f['chance']} |")
        for e, v in d["random"].items():
            L.append(f"| {sp} | random, {e} epochs | {v['id']['mean']} | {v['held']['mean']} {v['held']['per_seed']} | {v['gap']['mean']} {v['gap']['per_seed']} | "
                     f"{v['blind']['mean']} {v['blind']['per_seed']} | {f['chance']} |")
        o = d["oracle"]
        L.append(f"| {sp} | oracle, {long_} epochs | {o['id']['mean']} | {o['held']['mean']} {o['held']['per_seed']} | {o['gap']['mean']} | | |")
        m = d["oracle_minus_random_heldout_at_4_epochs"]
        L.append(f"| {sp} | oracle minus random (held-out) | | {m['mean']} [{m['ci95'][0]}, {m['ci95'][1]}] {m['per_seed']} | | | |")
    L += ["", "Per question type, 4 epochs, per seed (random arm): "]
    L += [f"- {sp}: {d['per_type_at_4_epochs']['random']}" for sp, d in an["splits"].items()]
    if coverage:
        L += ["", "## Coverage of the seen combinations by the 400 random training examples (non-gating)", "",
              "| split and seed | seen combinations | covered | with none | min | median | max |", "|---|---|---|---|---|---|---|"]
        L += [f"| {k} | {v['seen_combinations']} | {v['covered']} | {v['none']} | {v['min']} | {v['median']} | {v['max']} |" for k, v in coverage.items()]
    L += ["", "## Training loss (mean of the last 10 steps)", ""] + \
         [f"- {sp}: random {d['random'][long_]['loss_last10']}, oracle {d['oracle']['loss_last10']}" for sp, d in an["splits"].items()]
    L += ["", "## Caveats"] + [f"- {c}" for c in an["caveats"]]
    return "\n".join(L) + "\n"
