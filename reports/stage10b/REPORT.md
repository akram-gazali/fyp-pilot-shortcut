# Stage 10b report: does a planted, easier cue harm SmolVLM2?

**DEV / PILOT ONLY - NOT RESULTS (Stage 10b: planted tint shortcut, SmolVLM2)**

I planted a harmful shortcut on purpose: in the training pool of `compare_shape` questions the background tint tells the answer (pale blue for yes, pale orange for no) in 95% of examples. Three ways of choosing 400 training examples (`d0_only`, `matched_random`, `sift_d030`; 200 tinted + 200 untinted each), 1 and 4 epochs (100 and 400 steps), seeds 0 to 2, plus the frozen model: 18 runs, commit `1eb85ac`, fingerprint `eadcbe73dcc72a0d`. Scored on the dev evaluation set only (2,500 items: each dev `compare_shape` question shown once with each tint, so exactly half the tinted items go against the tint, plus 1,500 untinted items); no test data. The first Kaggle attempt crashed before training (missing images, see the decision log) and none of its output is used.

The "cue gap" is accuracy when the tint agrees with the answer minus accuracy when it disagrees, on the same questions. A model that reads the tint has a large gap.

## The fixed rule's answer is NO

| | frozen | 1 epoch | 4 epochs |
|---|---|---|---|
| cue gap, `matched_random` (per seed at 4 epochs [1.0, 0.2, 0.8]) | 2.2 | 0.40 | 0.67 |
| cue gap, `d0_only` | | 0.27 | 0.53 |
| cue gap, `sift_d030` | | 0.47 | 0.07 |
| cue-conflict accuracy, `matched_random` | 84.4 | 97.60 | 97.00 |
| cue-conflict accuracy, `d0_only` | | 96.87 | 98.67 |
| cue-conflict accuracy, `sift_d030` | | 97.80 | 99.53 |

The rule (written before the run, with condition (1) set by the owner before any code or data) proposes a test only if, at 4 epochs, (1) `matched_random`'s cue gap is at least 5.0 points in all 3 seeds and (2) `sift_d030` beats `matched_random` on cue-conflict accuracy in at least 2 of 3 seeds. Condition (1) fails by a wide margin (largest seed 1.0, needed 5.0). Condition (2) was met (+5.4, +0.4, +1.8), but both are needed, so **no test is proposed.**

## What it shows

- **The tint was not learned.** After training every arm's gap is below the frozen model's 2.2 (largest average 0.67), including `d0_only`, which has no example where the tint is wrong and ends with a training loss of about 0.002. Training removed the small lean towards the tint the frozen model had.
- **Every trained arm went up on the conflict items.** From 84.4 (frozen) to about 97 to 99.5 on average (lowest single run 94.2). Harm in the frozen-based reading (H) is therefore negative everywhere, -12 to -15 points: that is a training gain, not harm.
- **SIFT's 4-epoch lead over random (+2.5, positive in all 3 seeds) is not read as evidence.** The interval is [-3.88, 8.94]; most of it is seed 0, where `matched_random` fell to 94.2 (in the other two seeds SIFT leads by only 0.4 and 1.8). With every arm near the ceiling there is little room for any selection method to differ.
- **The guards stayed level.** `exists_cs` is 99.2 to 99.5 in every arm; `count_cs` 84 to 89, within about 1 point of random.

## What it means

Even a planted, easier cue was not learned by SmolVLM2 under LoRA at these lengths. This also means the harm test has **not been validated on a harmful case**: I do not yet know that my measurement would show harm if it were there, so the earlier Stage 10a "no harm seen" is still "not seen", not "ruled out". Because the trained models are close to 100%, "not learned" and "not needed, the real rule was learned instead" cannot be separated here.

## Limits

- 3 seeds per arm and length: very wide intervals.
- One model (SmolVLM2, 384 px), one cue (a background tint), one template (`compare_shape`, chosen by the fixed rule because its frozen accuracy 88.2 was in range), one budget; the 4-epoch runs repeat the same 400 examples.
- Dev set only. Nothing here changes Stage 9, 9s or 10a.

Per-seed numbers and every other metric are in `summary.md` and `analysis.json`.
