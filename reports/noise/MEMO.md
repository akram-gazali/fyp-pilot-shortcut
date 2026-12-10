# Noise diagnostic: memo (descriptive; adopts nothing)

**DEV / PILOT ONLY - NOT RESULTS (noise diagnostic)**. Numbers: `noise.md` / `noise.json` (script `scripts/analyse_noise.py`), `seeding.json` (script `scripts/check_seeding.py`).

## 1. What could and could not be computed
- Saved yes-minus-no margins exist only for held-out **relevant-edit images** (Stages 6b, 6c, 7). Stage 8 saved none (answer strings only), and no stage saved margins for the original conflict items.
- So (a) AUC and (b) calibrated accuracy are **proxies on edit images**: AUC over all held-out edit items; calibrated accuracy = per-run threshold fitted on edits of NON-conflict items (balanced error), scored on the edits of conflict items (all of which have true answer "yes"). Stage 8: raw accuracy only.

## 2. Findings (point values from `noise.md`)
- Seed sd of matched_random: raw held-out conflict 11.0 (compare_cx, 6c and 8) and 1.66 (compare_cs, Stage 7, near the 95% ceiling); trained-template conflict 2.4 to 2.5 in every stage; proxy AUC 1.3 to 2.3; proxy calibrated accuracy 5.2 to 5.8.
- Signal-to-noise (dz = mean difference / paired sd, higher is better): raw held-out conflict 0.5 to 1.0 for arms with a positive effect (0.98 and 0.96 in 6c, 0.53 in Stage 7, 0.49 to 1.03 in Stage 8; negative for plain_random and diversity); raw trained-template conflict 0.7 to 1.3 for the SIFT arms; proxy AUC 0.00 to 0.62; proxy calibrated accuracy -0.2 to 0.29. **Neither proxy beats raw accuracy**, and they measure a different thing (edit images), so this is no evidence for either.
- Paired sd against matched_random's sd: ratio 0.8 to 1.9 for trained-template conflict (above 1 in 7 of 11 comparisons), and for compare_cx below 1 in 4 of 6 Stage 8 comparisons (0.67 to 0.91; 1.15 and 1.16 for diversity and d0_only). Pairing by seed helps compare_cx somewhat and trained-template conflict hardly at all.
- MDD at k=16, seed noise only, point (upper-95 sd): trained-template conflict about 1.5 to 3.6 (4 to 10); compare_cx raw conflict about 5.5 to 9.6 (16 to 28). compare_cx is too noisy to be a confirmatory primary at k=16; as an exploratory secondary it is usable only for large effects.

## 3. Seeds, LoRA init and data order
- Code order (checked by `tests/test_noise.py`): `seed_all(seed)` runs before `load_model(for_training=True)`, which builds the LoRA adapters, and `train_steps` shuffles with `random.Random(seed)`. So arms of one seed get the **same LoRA init** (by construction; not checked on GPU, no init hash was saved) and the **same shuffle permutation**, but each arm trains on its own rows at each position.
- Measured on the Stage 8 selections: examples at the same training step in two arms of one seed: matched_random vs sift_d030 80 of 400 (the shared compare_shape base only; 11 to 16 further shared examples sit at different steps); loss_hard_mining, diversity, plain_random vs sift_d030 likewise 80; d0_only vs sift_d030 328 (82%), sift_d030 vs sift_d100 232 (58%). So data order is NOT shared between random-type arms and SIFT arms beyond the base set; dropout draws depend on tensor shapes and are probably not aligned either (not verified).
- Also: identical seed and identical selection reproduce Stage 6c scores only approximately (18 of 30 values identical, mean absolute difference 0.136 points), so GPU nondeterminism exists.
- **Proposal for FUTURE studies only (no past run changes):** (1) key the training order by example id (position = hash(seed, example id)) so an example chosen by two arms is seen at the same relative time (common random numbers); (2) separate init seed, order seed, dropout seed; (3) save a SHA-256 of the LoRA A matrices at init in each run file and check it is equal across arms of a seed; (4) set `torch.use_deterministic_algorithms` where the T4 job allows and record it. Cost: no extra GPU; effect on pairing untested.

## 4. Recommendation for v6 (not adopted; the owner decides)
- Keep **raw conflict accuracy** as the pre-registered metric: it has the best dz of what can be measured today, the trained-template version has the lowest paired sd (about 1.1 for sift_d030 minus loss_hard_mining, 4 df, upper-95 about 3.2), and it needs no threshold fitted on the same run.
- AUC and calibrated accuracy: at most **pre-declared exploratory secondaries** (owner rule: a metric tested only on the edit-image proxy may not be primary). They can only be validated if the v6 jobs save margins for ALL eval items, which they will by default (`--save-logprobs` ON).
- For held-out compare_cx on test scenes: exploratory, raw conflict accuracy, margins saved so AUC and calibrated accuracy can be computed afterwards on the real conflict items.
