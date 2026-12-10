"""Seeding check (DEV / PILOT ONLY, CPU): do arms that share a seed share LoRA init and training order? -> reports/noise/seeding.json
Code facts (asserted by tests/test_noise.py): s4.seed_all(seed) runs before s4.load_model (which creates the LoRA adapters), and
train_steps shuffles with random.Random(seed). So the shuffle PERMUTATION is the same for every arm of a seed (same length); what an
arm trains on at each position is whatever its selection file lists at that index. This script measures how many examples sit at the
same training step in two arms of the same seed. Needs data/dev/stage8/selection_seed*.json (git-ignored, from build_stage8.py)."""
import json
import random
from itertools import combinations

from siftvqa.config import ROOT

BANNER = "DEV / PILOT ONLY - NOT RESULTS (seeding check, descriptive)"


def positions(order, seed):
    """position in the shuffled training order of each file index, as train_steps does it (1 epoch)."""
    idx = list(range(len(order)))
    random.Random(seed).shuffle(idx)
    pos = {i: p for p, i in enumerate(idx)}
    return {q: pos[i] for i, q in enumerate(order)}


def main():
    out = {"BANNER": BANNER, "seeds": {}}
    for seed in range(5):
        sel = json.loads((ROOT / "data" / "dev" / "stage8" / f"selection_seed{seed}.json").read_text())
        pos = {a: positions(v, seed) for a, v in sel.items()}
        pairs = {}
        for a, b in combinations(sel, 2):
            shared = set(sel[a]) & set(sel[b])
            same = sum(pos[a][q] == pos[b][q] for q in shared)
            pairs[f"{a}|{b}"] = {"shared_examples": len(shared), "same_training_step": same,
                                 "same_step_share_of_400": round(same / 400, 3)}
        out["seeds"][seed] = pairs
    d = ROOT / "reports" / "noise"
    d.mkdir(exist_ok=True)
    (d / "seeding.json").write_text(json.dumps(out, indent=1) + "\n")
    ex = out["seeds"][0]
    for k in ("matched_random|sift_d030", "d0_only|sift_d030", "loss_hard_mining|sift_d030", "plain_random|matched_random"):
        print(k, ex[k])


if __name__ == "__main__":
    main()
