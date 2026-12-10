# Stage 8b: selector comparison on compare_cx (dev, exploratory)

**DEV / PILOT ONLY - NOT RESULTS (Stage 8b selector comparison; PROTOCOL.md version 5 draft, exploratory)**

1 epoch, lr 5e-05, batch 4; seeds [0, 1, 2, 3, 4]; paired against matched_random. Accuracy points. No pass/fail rule: effect sizes with 95% intervals only.

| metric | arm | per seed | mean (sd) | minus baseline [95% CI] | signs +/0/- |
|---|---|---|---|---|---|
| held-out conflict accuracy, compare_cx | plain_random | [90.27, 72.12, 89.38, 71.68, 48.67] | 74.424 (16.962) | -5.486 [-16.699, 5.727] | 1/0/4 |
| held-out conflict accuracy, compare_cx | matched_random | [84.51, 73.89, 96.46, 76.99, 67.7] | 79.91 (11.056) | | |
| held-out conflict accuracy, compare_cx | loss_hard_mining | [80.53, 82.3, 98.23, 89.38, 89.82] | 88.052 (7.038) | 8.142 [-4.289, 20.573] | 4/0/1 |
| held-out conflict accuracy, compare_cx | diversity | [93.81, 69.47, 92.48, 51.33, 56.64] | 72.746 (19.76) | -7.164 [-22.941, 8.613] | 1/0/4 |
| held-out conflict accuracy, compare_cx | d0_only | [92.04, 86.28, 87.17, 74.34, 91.15] | 86.196 (7.075) | 6.286 [-9.611, 22.183] | 3/0/2 |
| held-out conflict accuracy, compare_cx | sift_d030 | [95.13, 86.28, 95.13, 77.88, 83.19] | 87.522 (7.567) | 7.612 [-1.576, 16.8] | 4/0/1 |
| held-out conflict accuracy, compare_cx | sift_d100 | [96.9, 86.73, 93.81, 79.2, 90.71] | 89.47 (6.866) | 9.56 [-2.898, 22.018] | 4/0/1 |
| plain accuracy, all compare_cx questions | plain_random | [97.67, 93.51, 97.36, 93.41, 87.53] | 93.896 (4.097) | -1.276 [-4.045, 1.493] | 1/0/4 |
| plain accuracy, all compare_cx questions | matched_random | [96.25, 93.81, 99.09, 94.52, 92.19] | 95.172 (2.631) | | |
| plain accuracy, all compare_cx questions | loss_hard_mining | [95.54, 95.94, 99.59, 97.46, 97.67] | 97.24 (1.607) | 2.068 [-0.882, 5.018] | 4/0/1 |
| plain accuracy, all compare_cx questions | diversity | [98.48, 92.6, 98.17, 88.34, 89.76] | 93.47 (4.691) | -1.702 [-5.472, 2.068] | 1/0/4 |
| plain accuracy, all compare_cx questions | d0_only | [98.07, 96.65, 96.96, 94.02, 97.77] | 96.694 (1.603) | 1.522 [-2.188, 5.232] | 3/0/2 |
| plain accuracy, all compare_cx questions | sift_d030 | [98.78, 96.55, 98.78, 94.83, 95.84] | 96.956 (1.774) | 1.784 [-0.322, 3.89] | 4/0/1 |
| plain accuracy, all compare_cx questions | sift_d100 | [99.19, 96.86, 98.48, 95.03, 97.57] | 97.426 (1.605) | 2.254 [-0.665, 5.173] | 4/0/1 |
| compare_cx non-conflict items, intended yes (guard) | plain_random | [99.8, 99.8, 99.59, 99.8, 98.78] | 99.554 (0.442) | 0.004 [-0.356, 0.364] | 3/0/2 |
| compare_cx non-conflict items, intended yes (guard) | matched_random | [99.59, 99.59, 99.8, 99.59, 99.18] | 99.55 (0.226) | | |
| compare_cx non-conflict items, intended yes (guard) | loss_hard_mining | [100.0, 100.0, 100.0, 99.8, 100.0] | 99.96 (0.089) | 0.41 [0.098, 0.722] | 5/0/0 |
| compare_cx non-conflict items, intended yes (guard) | diversity | [99.8, 99.39, 99.8, 99.59, 99.59] | 99.634 (0.172) | 0.084 [-0.205, 0.373] | 2/2/1 |
| compare_cx non-conflict items, intended yes (guard) | d0_only | [99.8, 99.59, 99.8, 99.8, 99.59] | 99.716 (0.115) | 0.166 [-0.048, 0.38] | 3/2/0 |
| compare_cx non-conflict items, intended yes (guard) | sift_d030 | [99.8, 99.39, 99.8, 99.8, 99.39] | 99.636 (0.225) | 0.086 [-0.142, 0.314] | 3/1/1 |
| compare_cx non-conflict items, intended yes (guard) | sift_d100 | [99.8, 99.8, 99.8, 99.8, 99.39] | 99.718 (0.183) | 0.168 [0.051, 0.285] | 4/1/0 |
| compare_cx non-conflict items, intended no | plain_random | [100.0, 100.0, 100.0, 100.0, 99.63] | 99.926 (0.165) | -0.074 [-0.279, 0.131] | 0/4/1 |
| compare_cx non-conflict items, intended no | matched_random | [100.0, 100.0, 100.0, 100.0, 100.0] | 100.0 (0.0) | | |
| compare_cx non-conflict items, intended no | loss_hard_mining | [100.0, 100.0, 100.0, 100.0, 100.0] | 100.0 (0.0) | 0.0 [0.0, 0.0] | 0/5/0 |
| compare_cx non-conflict items, intended no | diversity | [100.0, 99.63, 100.0, 98.89, 99.63] | 99.63 (0.453) | -0.37 [-0.933, 0.193] | 0/2/3 |
| compare_cx non-conflict items, intended no | d0_only | [100.0, 100.0, 100.0, 100.0, 100.0] | 100.0 (0.0) | 0.0 [0.0, 0.0] | 0/5/0 |
| compare_cx non-conflict items, intended no | sift_d030 | [100.0, 100.0, 100.0, 100.0, 100.0] | 100.0 (0.0) | 0.0 [0.0, 0.0] | 0/5/0 |
| compare_cx non-conflict items, intended no | sift_d100 | [100.0, 100.0, 100.0, 99.63, 100.0] | 99.926 (0.165) | -0.074 [-0.279, 0.131] | 0/4/1 |
| conflict accuracy, count_cs (trained template, frozen shortcuts) | plain_random | [79.87, 89.77, 92.08, 88.45, 87.79] | 87.592 (4.618) | -1.122 [-4.33, 2.086] | 1/0/4 |
| conflict accuracy, count_cs (trained template, frozen shortcuts) | matched_random | [84.82, 91.09, 92.74, 89.44, 85.48] | 88.714 (3.464) | | |
| conflict accuracy, count_cs (trained template, frozen shortcuts) | loss_hard_mining | [89.77, 88.12, 88.12, 87.79, 87.79] | 88.318 (0.828) | -0.396 [-5.281, 4.489] | 2/0/3 |
| conflict accuracy, count_cs (trained template, frozen shortcuts) | diversity | [90.76, 88.78, 90.43, 89.11, 79.54] | 87.724 (4.652) | -0.99 [-6.417, 4.437] | 1/0/4 |
| conflict accuracy, count_cs (trained template, frozen shortcuts) | d0_only | [90.1, 85.48, 90.43, 82.51, 93.73] | 88.45 (4.434) | -0.264 [-8.602, 8.074] | 2/0/3 |
| conflict accuracy, count_cs (trained template, frozen shortcuts) | sift_d030 | [92.08, 89.44, 92.74, 91.42, 92.74] | 91.684 (1.369) | 2.97 [-2.147, 8.087] | 3/1/1 |
| conflict accuracy, count_cs (trained template, frozen shortcuts) | sift_d100 | [94.06, 91.75, 94.39, 93.73, 90.1] | 92.806 (1.828) | 4.092 [-0.052, 8.236] | 5/0/0 |
| conflict accuracy, count_cs and exists_cs (trained templates) | plain_random | [85.48, 92.38, 94.29, 91.43, 91.19] | 90.954 (3.294) | -0.808 [-3.231, 1.615] | 1/0/4 |
| conflict accuracy, count_cs and exists_cs (trained templates) | matched_random | [89.05, 93.57, 94.76, 92.14, 89.29] | 91.762 (2.543) | | |
| conflict accuracy, count_cs and exists_cs (trained templates) | loss_hard_mining | [92.62, 91.43, 91.43, 91.19, 91.19] | 91.572 (0.598) | -0.19 [-3.742, 3.362] | 2/0/3 |
| conflict accuracy, count_cs and exists_cs (trained templates) | diversity | [93.33, 91.43, 93.1, 91.9, 85.24] | 91.0 (3.317) | -0.762 [-4.649, 3.125] | 1/0/4 |
| conflict accuracy, count_cs and exists_cs (trained templates) | d0_only | [92.62, 89.52, 93.1, 87.38, 95.48] | 91.62 (3.181) | -0.142 [-6.121, 5.837] | 2/0/3 |
| conflict accuracy, count_cs and exists_cs (trained templates) | sift_d030 | [94.29, 92.38, 94.76, 93.81, 94.76] | 94.0 (0.987) | 2.238 [-1.514, 5.99] | 3/1/1 |
| conflict accuracy, count_cs and exists_cs (trained templates) | sift_d100 | [95.71, 94.05, 95.95, 95.48, 92.86] | 94.81 (1.317) | 3.048 [0.042, 6.054] | 5/0/0 |
| plain accuracy, seen templates (guard) | plain_random | [94.0, 96.87, 97.33, 96.67, 95.8] | 96.134 (1.316) | -0.558 [-1.712, 0.596] | 1/0/4 |
| plain accuracy, seen templates (guard) | matched_random | [96.2, 97.2, 97.53, 96.8, 95.73] | 96.692 (0.731) | | |
| plain accuracy, seen templates (guard) | loss_hard_mining | [96.27, 94.67, 95.27, 96.07, 95.73] | 95.602 (0.644) | -1.09 [-2.624, 0.444] | 1/1/3 |
| plain accuracy, seen templates (guard) | diversity | [97.27, 96.87, 97.13, 96.73, 95.07] | 96.614 (0.889) | -0.078 [-0.916, 0.76] | 1/0/4 |
| plain accuracy, seen templates (guard) | d0_only | [97.07, 96.27, 97.4, 95.73, 98.33] | 96.96 (1.009) | 0.268 [-1.613, 2.149] | 2/0/3 |
| plain accuracy, seen templates (guard) | sift_d030 | [97.4, 96.67, 97.73, 97.73, 97.87] | 97.48 (0.485) | 0.788 [-0.469, 2.045] | 4/0/1 |
| plain accuracy, seen templates (guard) | sift_d100 | [97.87, 96.6, 98.13, 98.0, 96.93] | 97.506 (0.693) | 0.814 [-0.275, 1.903] | 4/0/1 |

## Guard flags (descriptive, not criteria)

| arm | flags |
|---|---|
| plain_random | {'seen_plain_within_guard': True, 'non_conflict_yes_within_guard[compare_cx]': True} |
| loss_hard_mining | {'seen_plain_within_guard': True, 'non_conflict_yes_within_guard[compare_cx]': True} |
| diversity | {'seen_plain_within_guard': True, 'non_conflict_yes_within_guard[compare_cx]': True} |
| d0_only | {'seen_plain_within_guard': True, 'non_conflict_yes_within_guard[compare_cx]': True} |
| sift_d030 | {'seen_plain_within_guard': True, 'non_conflict_yes_within_guard[compare_cx]': True} |
| sift_d100 | {'seen_plain_within_guard': True, 'non_conflict_yes_within_guard[compare_cx]': True} |

Frozen model on this evaluation: `{'trained_conflict_count_cs': 84.16, 'trained_conflict_all': 88.33, 'plain_seen': 93.67, 'heldout_conflict[compare_cx]': 67.7, 'heldout_plain[compare_cx]': 91.68, 'non_conflict_yes[compare_cx]': 98.16, 'non_conflict_no[compare_cx]': 100.0}`

## Training
| arm | realised d=1 % (all) per seed | final loss per seed |
|---|---|---|
| plain_random | [4.5, 4.75, 4.0, 5.75, 4.5] | [0.0193, 0.0264, 0.0356, 0.0029, 0.0647] |
| matched_random | [5.0, 6.75, 4.5, 6.0, 4.75] | [0.0025, 0.0647, 0.0284, 0.002, 0.0216] |
| loss_hard_mining | [23.5, 23.75, 21.5, 23.25, 24.25] | [0.0065, 0.0287, 0.1629, 0.0668, 0.0619] |
| diversity | [8.0, 8.75, 8.0, 7.25, 8.75] | [0.0132, 0.02, 0.0242, 0.0056, 0.0108] |
| d0_only | [0.0, 0.0, 0.0, 0.0, 0.0] | [0.0111, 0.0926, 0.052, 0.0044, 0.0181] |
| sift_d030 | [18.0, 18.0, 18.0, 18.0, 18.0] | [0.0084, 0.0357, 0.0193, 0.0079, 0.0343] |
| sift_d100 | [60.0, 60.0, 60.0, 60.0, 60.0] | [0.0181, 0.0154, 0.0206, 0.0135, 0.0183] |

## What each arm selected (d=1 rate and overlap with sift_d030)

| arm | d=1 % all | d=1 % count_cs | d=1 % exists_cs | identical to sift_d030 (share of all) | arm's d=1 examples also in sift_d030 |
|---|---|---|---|---|---|
| plain_random | 4.7 | 5.25 | 6.5 | 0.2195 | 0.0762 |
| matched_random | 5.4 | 8.37 | 5.12 | 0.2275 | 0.148 |
| loss_hard_mining | 23.25 | 53.12 | 5.0 | 0.236 | 0.1033 |
| diversity | 8.15 | 14.5 | 5.88 | 0.2275 | 0.1341 |
| d0_only | 0.0 | 0.0 | 0.0 | 0.82 | None |
| sift_d030 | 18.0 | 30.0 | 15.0 | 1.0 | 1.0 |
| sift_d100 | 60.0 | 100.0 | 50.0 | 0.58 | 0.3 |

Reading: the share of the arm's d=1 examples that are also in sift_d030 shows whether loss_hard_mining or diversity recover SIFT's d=1 examples; d0_only shows the overlap that the shared base and the common label and bucket slots give on their own.

## Repeatability
Seeds 0-4 of sift_d030, matched_random and sift_d100 are the same training sets as Stage 6b/6c (the build asserts it). Scored again here: mean absolute difference 0.136 points over 30 values (18 identical).

## Caveats
- 5 seeds per arm: paired sd has 4 df; read the intervals, not the p-like sign counts
- exploratory dev study: no pass/fail rule, no success claim, no multiplicity correction across arms and metrics
- qualification of the held-out template and the measurement use the same 500 dev eval scenes; any confirmatory study must check headroom on dev scenes and measure on test scenes
- held-out conflict items are all intended 'no': a bias toward 'no' would look like a gain (see the non-conflict yes guard)
- two compare_cx questions per eval scene: items on one scene are not independent
- one held-out template qualified: nothing here says whether another template would behave the same
