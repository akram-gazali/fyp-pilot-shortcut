# Stage 9 report: the confirmatory test study

**TEST STUDY - PROTOCOL v6 (versions 6, 6.1, 6.2)**

72 training runs (3 ways of choosing examples x 24 seeds, 21-44) plus the frozen model, all on commit `917df5d` with fingerprint `29781ae675260af7`, scored on 2000 new test scenes (`test_ext2`). Full numbers: [summary.md](summary.md) and [analysis.json](analysis.json). Differences are in accuracy points with 95% confidence intervals, paired by seed.

**The study met its pre-set success rule. The gain is small and is not "practically meaningful".**

## Success rule: `sift_d030` minus `loss_hard_mining`

| condition (all four needed) | result | met |
|---|---|---|
| Mean gain on trained-template conflict items (1,703 items) is at least 1.0 | 1.505 | yes |
| Its 95% interval excludes 0 | [0.196, 2.813] | yes |
| Guard: plain accuracy on seen templates falls by no more than 2.0 | +1.90 [1.16, 2.65] | yes |
| Guard: trained-template non-conflict accuracy falls by no more than 1.0 | +4.07 [3.00, 5.14] | yes |

**Success: yes.** "Practically meaningful" needed the lower end of the interval to reach 2.0. It is 0.196, so: **no**.

## Accuracy per group (mean of 24 seeds)

| | conflict (primary) | non-conflict (trained templates) |
|---|---|---|
| `sift_d030` | 93.9 | 97.9 |
| `loss_hard_mining` | 92.4 | 93.8 |
| `matched_random` | 92.7 | 97.8 |
| frozen model (one run, no training) | 90.6 | 96.3 |

## What to keep in mind

- **Against random selection nothing is shown.** `sift_d030` minus `matched_random` is 1.22 [-0.80, 3.24], which crosses 0. This comparison was declared in advance as descriptive.
- **`loss_hard_mining` is no higher than `matched_random` on the primary** (92.4 and 92.7). So the pass is a gain over hard mining, not a shown gain over random selection.
- **Hard mining hurt the ordinary cases.** On non-conflict items it scored 93.8, below the frozen model's 96.3.
- **The effect comes from `count_cs`:** +2.04 [0.24, 3.85]. On `exists_cs` it is +0.11 [-0.09, 0.30]; all three arms are already at 99.7 to 99.9 there, so there is almost no room to differ.
- **Held-out template `compare_cx` (exploratory, no claim):** -3.49 [-8.42, 1.43]. The interval crosses 0.
- **The runs varied far more than planned.** The paired standard deviation was 3.10 points against 1.108 in planning, close to the upper bound of 3.185 that was also used in the power calculation. This is why the interval is wide.

## Limits

One model (Qwen2.5-VL-3B), one synthetic dataset and one training budget (400 examples, 1 epoch). Questions about the same scene are not independent. More seeds would not remove the noise that comes from the test items themselves. These `test_ext2` scenes have now been scored, so they cannot serve as unseen data for a later study.
