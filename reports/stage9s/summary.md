# Stage 9s: SmolVLM2 selector run (dev, exploratory)

**DEV / PILOT ONLY - NOT RESULTS (Stage 9s: SmolVLM2 exploratory selector run)**

1 epoch, lr 5e-05, batch 4; seeds [0, 1, 2]; paired against matched_random. Accuracy points. No pass/fail rule: effect sizes with 95% intervals only.

| metric | arm | per seed | mean (sd) | minus baseline [95% CI] | signs +/0/- |
|---|---|---|---|---|---|
| held-out conflict accuracy, compare_cx | matched_random | [100.0, 90.27, 96.02] | 95.43 (4.892) | | |
| held-out conflict accuracy, compare_cx | loss_hard_mining | [100.0, 97.35, 96.02] | 97.79 (2.026) | 2.36 [-7.795, 12.515] | 1/2/0 |
| held-out conflict accuracy, compare_cx | sift_d030 | [99.56, 90.27, 96.9] | 95.577 (4.784) | 0.147 [-1.523, 1.816] | 1/1/1 |
| held-out conflict accuracy, compare_cx | loss_hard_mining_qwen | [99.12, 91.59, 97.35] | 96.02 (3.937) | 0.59 [-2.573, 3.753] | 2/0/1 |
| plain accuracy, all compare_cx questions | matched_random | [82.25, 92.8, 90.47] | 88.507 (5.542) | | |
| plain accuracy, all compare_cx questions | loss_hard_mining | [83.67, 91.28, 94.32] | 89.757 (5.486) | 1.25 [-5.43, 7.93] | 2/0/1 |
| plain accuracy, all compare_cx questions | sift_d030 | [83.98, 93.31, 91.78] | 89.69 (5.004) | 1.183 [-0.356, 2.723] | 3/0/0 |
| plain accuracy, all compare_cx questions | loss_hard_mining_qwen | [88.03, 93.61, 90.06] | 90.567 (2.824) | 2.06 [-6.086, 10.206] | 2/0/1 |
| compare_cx non-conflict items, intended yes (guard) | matched_random | [64.29, 90.41, 82.86] | 79.187 (13.442) | | |
| compare_cx non-conflict items, intended yes (guard) | loss_hard_mining | [67.14, 83.67, 90.61] | 80.473 (12.057) | 1.287 [-17.024, 19.597] | 2/0/1 |
| compare_cx non-conflict items, intended yes (guard) | sift_d030 | [67.96, 91.43, 85.1] | 81.497 (12.143) | 2.31 [-0.985, 5.605] | 3/0/0 |
| compare_cx non-conflict items, intended yes (guard) | loss_hard_mining_qwen | [76.33, 91.43, 81.43] | 83.063 (7.681) | 3.877 [-13.948, 21.702] | 2/0/1 |
| compare_cx non-conflict items, intended no | matched_random | [100.0, 99.26, 99.63] | 99.63 (0.37) | | |
| compare_cx non-conflict items, intended no | loss_hard_mining | [100.0, 100.0, 99.63] | 99.877 (0.214) | 0.247 [-0.815, 1.308] | 1/2/0 |
| compare_cx non-conflict items, intended no | sift_d030 | [100.0, 99.26, 99.63] | 99.63 (0.37) | 0.0 [0.0, 0.0] | 0/3/0 |
| compare_cx non-conflict items, intended no | loss_hard_mining_qwen | [100.0, 99.26, 99.63] | 99.63 (0.37) | 0.0 [0.0, 0.0] | 0/3/0 |
| conflict accuracy, count_cs (trained template, frozen shortcuts) | matched_random | [87.13, 82.84, 84.16] | 84.71 (2.197) | | |
| conflict accuracy, count_cs (trained template, frozen shortcuts) | loss_hard_mining | [75.58, 71.29, 69.64] | 72.17 (3.066) | -12.54 [-16.8, -8.28] | 0/0/3 |
| conflict accuracy, count_cs (trained template, frozen shortcuts) | sift_d030 | [85.48, 85.48, 86.47] | 85.81 (0.572) | 1.1 [-4.831, 7.031] | 2/0/1 |
| conflict accuracy, count_cs (trained template, frozen shortcuts) | loss_hard_mining_qwen | [79.21, 80.2, 82.84] | 80.75 (1.876) | -3.96 [-12.636, 4.716] | 0/0/3 |
| conflict accuracy, count_cs and exists_cs (trained templates) | matched_random | [90.24, 87.14, 88.1] | 88.493 (1.587) | | |
| conflict accuracy, count_cs and exists_cs (trained templates) | loss_hard_mining | [81.9, 79.05, 77.62] | 79.523 (2.179) | -8.97 [-12.234, -5.706] | 0/0/3 |
| conflict accuracy, count_cs and exists_cs (trained templates) | sift_d030 | [89.05, 89.05, 89.76] | 89.287 (0.41) | 0.793 [-3.485, 5.072] | 2/0/1 |
| conflict accuracy, count_cs and exists_cs (trained templates) | loss_hard_mining_qwen | [84.52, 85.24, 87.14] | 85.633 (1.354) | -2.86 [-9.123, 3.403] | 0/0/3 |
| plain accuracy, seen templates (guard) | matched_random | [94.07, 94.0, 93.6] | 93.89 (0.254) | | |
| plain accuracy, seen templates (guard) | loss_hard_mining | [91.87, 89.87, 89.4] | 90.38 (1.312) | -3.51 [-6.33, -0.69] | 0/0/3 |
| plain accuracy, seen templates (guard) | sift_d030 | [93.8, 94.87, 94.33] | 94.333 (0.535) | 0.443 [-1.101, 1.988] | 2/0/1 |
| plain accuracy, seen templates (guard) | loss_hard_mining_qwen | [92.87, 93.13, 93.07] | 93.023 (0.136) | -0.867 [-1.699, -0.034] | 0/0/3 |

## Guard flags (descriptive, not criteria)

| arm | flags |
|---|---|
| loss_hard_mining | {'seen_plain_within_guard': False, 'non_conflict_yes_within_guard[compare_cx]': True} |
| sift_d030 | {'seen_plain_within_guard': True, 'non_conflict_yes_within_guard[compare_cx]': True} |
| loss_hard_mining_qwen | {'seen_plain_within_guard': True, 'non_conflict_yes_within_guard[compare_cx]': True} |

Frozen model on this evaluation: `{'trained_conflict_count_cs': 54.79, 'trained_conflict_all': 66.67, 'plain_seen': 83.93, 'heldout_conflict[compare_cx]': 99.12, 'heldout_plain[compare_cx]': 77.18, 'non_conflict_yes[compare_cx]': 54.69, 'non_conflict_no[compare_cx]': 99.63}`

## Training
| arm | realised d=1 % (all) per seed | final loss per seed |
|---|---|---|
| matched_random | [5.0, 6.75, 4.5] | [0.038, 0.0968, 0.0482] |
| loss_hard_mining | [13.25, 13.75, 12.75] | [0.0303, 0.0475, 0.1325] |
| sift_d030 | [18.0, 18.0, 18.0] | [0.0664, 0.0579, 0.0809] |
| loss_hard_mining_qwen | [23.5, 23.75, 21.5] | [0.0352, 0.1016, 0.1348] |

## Caveats
- 3 seeds per arm (2 df): intervals are very wide; exploratory, no pass/fail
- loss_hard_mining uses SmolVLM2's own frozen pool losses; loss_hard_mining_qwen uses Qwen's (the Stage 8b set)
- resolution 384 px (Qwen runs used 224): no cross-model comparison of accuracy levels
- compare_cx conflict items are all intended 'no' and frozen SmolVLM2 has a 'no' bias (Stage 8c report): read it with non-conflict yes
