# Stage 9s report: SmolVLM2 selector run

**DEV / PILOT ONLY - NOT RESULTS (Stage 9s: SmolVLM2 exploratory selector run)**

Four ways of choosing 400 training examples, 3 seeds each (0 to 2), on a second model (SmolVLM2-2.2B), plus the frozen model. Commit `dc0a738`, fingerprint `4614dddf684f8120`. Scored on the dev evaluation set (2486 items); the test set was not touched. There is no pass/fail rule: effect sizes with 95% intervals only, and with 3 seeds the intervals are very wide (2 degrees of freedom).

## Trained-template conflict accuracy (count_cs + exists_cs), in points

| arm | mean (per seed) | minus `matched_random` [95% interval] | seeds better / same / worse |
|---|---|---|---|
| frozen model (one run, no training) | 66.67 | | |
| `matched_random` | 88.49 (90.24, 87.14, 88.10) | | |
| `sift_d030` | 89.29 (89.05, 89.05, 89.76) | +0.79 [-3.49, 5.07] | 2 / 0 / 1 |
| `loss_hard_mining` (SmolVLM2's own loss) | 79.52 (81.90, 79.05, 77.62) | -8.97 [-12.23, -5.71] | 0 / 0 / 3 |
| `loss_hard_mining_qwen` (Qwen's loss, the Stage 8b set) | 85.63 (84.52, 85.24, 87.14) | -2.86 [-9.12, 3.40] | 0 / 0 / 3 |

## What it shows

- **Training helps a lot.** The frozen model scores 66.67; every trained arm scores higher.
- **`sift_d030` is no different from random here.** +0.79 with an interval from -3.49 to 5.07, so it crosses 0. Two of three seeds are above random. This is not evidence of a gain.
- **Choosing hard examples by SmolVLM2's own loss hurt.** It is 8.97 points below random, worse in all 3 seeds, and the whole interval is below 0. It also lowered plain accuracy on the question templates it was trained on (90.38 against 93.89 for random, -3.51 [-6.33, -0.69]), so its "seen-plain" guard flag failed. The other two selectors kept that guard.
- **`sift_d030` against own-loss hard mining.** Paired by seed the differences are 7.15, 10.00 and 12.14, mean 9.76 (paired sd 2.50), 95% t(2) interval [3.544, 15.983]. This is exploratory and was computed afterwards with the repo's `siftvqa.variance.compare` from the saved per-seed values; it is not in `analysis.json`. It is driven mostly by how far own-loss hard mining fell, not by `sift_d030` rising above random.
- **`loss_hard_mining_qwen`** sits between the two, below random in all 3 seeds, with an interval that crosses 0.

## `compare_cx` (held-out template) is unusable on this model

Every `compare_cx` conflict item has the intended answer "no". The frozen SmolVLM2 leans towards "no": it says "yes" correctly on only 54.69% of the non-conflict items whose answer is yes, so its conflict accuracy there is 99.12 without any skill. Trained arms score 95 to 98 on `compare_cx` conflict items, and the differences between arms are within the noise. Read it only together with the non-conflict "yes" accuracy (79 to 83 after training, with sd 8 to 13). It tells us nothing about transfer.

## Limits

- 3 seeds per arm, so every interval is wide; the figures are for planning only.
- SmolVLM2 ran at 384 px and the Qwen runs at 224 px, so accuracy levels are not comparable between the two models.
- Dev set only; one training budget (400 examples, 1 epoch); synthetic scenes.
- The own-loss selector uses this model's frozen losses on the pool, so it is a different training set from the Qwen-loss one.
- Nothing here changes the Stage 9 result or any claim.
