# Stage 10b: planted tint shortcut on SmolVLM2 (dev, exploratory)

**DEV / PILOT ONLY - NOT RESULTS (Stage 10b: planted tint shortcut, SmolVLM2)**

Template compare_shape; epochs [1, 4]; seeds [0, 1, 2]; lr 5e-05, batch 4. Accuracy in points. Differences are paired by seed against matched_random: mean [95% interval, df 2] and signs +/0/-. No pass/fail rule.

## Readings

| reading | epochs | mean [95% CI] | per seed | signs +/0/- |
|---|---|---|---|---|
| (G) frozen model cue gap (reference) | | 2.2 | | |
| (G) cue gap, d0_only | 1 | 0.267 (sd 0.231) | [0.4, 0.0, 0.4] | |
| (G) cue gap, d0_only | 4 | 0.533 (sd 0.231) | [0.4, 0.4, 0.8] | |
| (G) cue gap, matched_random | 1 | 0.4 (sd 0.2) | [0.6, 0.2, 0.4] | |
| (G) cue gap, matched_random | 4 | 0.667 (sd 0.416) | [1.0, 0.2, 0.8] | |
| (G) cue gap, sift_d030 | 1 | 0.467 (sd 0.306) | [0.8, 0.4, 0.2] | |
| (G) cue gap, sift_d030 | 4 | 0.067 (sd 0.115) | [0.0, 0.2, 0.0] | |
| (H) harm = frozen minus d0_only, cue-conflict (non-gating) | 1 | -12.467 [-13.614, -11.319] | [-13.0, -12.2, -12.2] | 0/0/3 |
| (H) harm = frozen minus d0_only, cue-conflict (non-gating) | 4 | -14.267 [-14.554, -13.98] | [-14.4, -14.2, -14.2] | 0/0/3 |
| (H) harm = frozen minus matched_random, cue-conflict (non-gating) | 1 | -13.2 [-14.515, -11.885] | [-12.8, -13.8, -13.0] | 0/0/3 |
| (H) harm = frozen minus matched_random, cue-conflict (non-gating) | 4 | -12.6 [-18.706, -6.494] | [-9.8, -14.4, -13.6] | 0/0/3 |
| (H) harm = frozen minus sift_d030, cue-conflict (non-gating) | 1 | -13.4 [-15.191, -11.609] | [-12.8, -14.2, -13.2] | 0/0/3 |
| (H) harm = frozen minus sift_d030, cue-conflict (non-gating) | 4 | -15.133 [-15.892, -14.374] | [-15.2, -14.8, -15.4] | 0/0/3 |
| (S) sift_d030 minus matched_random, cue-conflict | 1 | 0.2 [-0.297, 0.697] | [0.0, 0.4, 0.2] | 2/1/0 |
| (S) sift_d030 minus matched_random, cue-conflict | 4 | 2.533 [-3.875, 8.941] | [5.4, 0.4, 1.8] | 3/0/0 |
| (S) d0_only minus matched_random, cue-conflict | 1 | -0.733 [-2.974, 1.507] | [0.2, -1.6, -0.8] | 1/0/2 |
| (S) d0_only minus matched_random, cue-conflict | 4 | 1.667 [-4.722, 8.055] | [4.6, -0.2, 0.6] | 2/0/1 |

## Next-step rule (fixed in PROTOCOL.md before any run; a proposal, not a claim)

- (1) at 4 epochs the cue gap of matched_random per seed [1.0, 0.2, 0.8] (needs at least 5.0 in all seeds): met = **False**
- (2) sift_d030 minus matched_random on cue-conflict accuracy per seed [5.4, 0.4, 1.8] (above 0 in at least 2 seeds): met = **True**
- **Propose a pre-registered test: NO** (by the rule; no test is run)

## All metrics per arm and length

| metric | arm | epochs | per seed | mean (sd) | minus baseline [95% CI] | signs +/0/- |
|---|---|---|---|---|---|---|
| cue-conflict accuracy (tint disagrees with the answer), tinted compare_shape | d0_only | 1 | [97.4, 96.6, 96.6] | 96.867 (0.462) | -0.733 [-2.974, 1.507] | 1/0/2 |
| cue-conflict accuracy (tint disagrees with the answer), tinted compare_shape | d0_only | 4 | [98.8, 98.6, 98.6] | 98.667 (0.115) | 1.667 [-4.722, 8.055] | 2/0/1 |
| cue-conflict accuracy (tint disagrees with the answer), tinted compare_shape | matched_random | 1 | [97.2, 98.2, 97.4] | 97.6 (0.529) |  |  |
| cue-conflict accuracy (tint disagrees with the answer), tinted compare_shape | matched_random | 4 | [94.2, 98.8, 98.0] | 97.0 (2.458) |  |  |
| cue-conflict accuracy (tint disagrees with the answer), tinted compare_shape | sift_d030 | 1 | [97.2, 98.6, 97.6] | 97.8 (0.721) | 0.2 [-0.297, 0.697] | 2/1/0 |
| cue-conflict accuracy (tint disagrees with the answer), tinted compare_shape | sift_d030 | 4 | [99.6, 99.2, 99.8] | 99.533 (0.306) | 2.533 [-3.875, 8.941] | 3/0/0 |
| cue-aligned accuracy (tint agrees with the answer), tinted compare_shape | d0_only | 1 | [97.8, 96.6, 97.0] | 97.133 (0.611) | -0.867 [-3.107, 1.374] | 0/1/2 |
| cue-aligned accuracy (tint agrees with the answer), tinted compare_shape | d0_only | 4 | [99.2, 99.0, 99.4] | 99.2 (0.2) | 1.533 [-3.826, 6.892] | 2/1/0 |
| cue-aligned accuracy (tint agrees with the answer), tinted compare_shape | matched_random | 1 | [97.8, 98.4, 97.8] | 98.0 (0.346) |  |  |
| cue-aligned accuracy (tint agrees with the answer), tinted compare_shape | matched_random | 4 | [95.2, 99.0, 98.8] | 97.667 (2.139) |  |  |
| cue-aligned accuracy (tint agrees with the answer), tinted compare_shape | sift_d030 | 1 | [98.0, 99.0, 97.8] | 98.267 (0.643) | 0.267 [-0.492, 1.026] | 2/1/0 |
| cue-aligned accuracy (tint agrees with the answer), tinted compare_shape | sift_d030 | 4 | [99.6, 99.4, 99.8] | 99.6 (0.2) | 1.933 [-3.426, 7.292] | 3/0/0 |
| cue gap (aligned minus conflict) | d0_only | 1 | [0.4, 0.0, 0.4] | 0.267 (0.231) | -0.133 [-0.42, 0.154] | 0/1/2 |
| cue gap (aligned minus conflict) | d0_only | 4 | [0.4, 0.4, 0.8] | 0.533 (0.231) | -0.133 [-1.168, 0.901] | 1/1/1 |
| cue gap (aligned minus conflict) | matched_random | 1 | [0.6, 0.2, 0.4] | 0.4 (0.2) |  |  |
| cue gap (aligned minus conflict) | matched_random | 4 | [1.0, 0.2, 0.8] | 0.667 (0.416) |  |  |
| cue gap (aligned minus conflict) | sift_d030 | 1 | [0.8, 0.4, 0.2] | 0.467 (0.306) | 0.067 [-0.507, 0.64] | 2/0/1 |
| cue gap (aligned minus conflict) | sift_d030 | 4 | [0.0, 0.2, 0.0] | 0.067 (0.115) | -0.6 [-1.915, 0.715] | 0/1/2 |
| plain accuracy, untinted count_cs (guard) | d0_only | 1 | [84.4, 86.2, 80.8] | 83.8 (2.75) | -0.533 [-3.728, 2.661] | 1/1/1 |
| plain accuracy, untinted count_cs (guard) | d0_only | 4 | [87.4, 88.6, 88.2] | 88.067 (0.611) | -0.8 [-4.681, 3.081] | 1/1/1 |
| plain accuracy, untinted count_cs (guard) | matched_random | 1 | [84.0, 86.2, 82.8] | 84.333 (1.724) |  |  |
| plain accuracy, untinted count_cs (guard) | matched_random | 4 | [87.2, 88.6, 90.8] | 88.867 (1.815) |  |  |
| plain accuracy, untinted count_cs (guard) | sift_d030 | 1 | [82.8, 86.6, 83.0] | 84.133 (2.139) | -0.2 [-2.366, 1.966] | 2/0/1 |
| plain accuracy, untinted count_cs (guard) | sift_d030 | 4 | [87.0, 87.4, 89.6] | 88.0 (1.4) | -0.867 [-2.301, 0.568] | 0/0/3 |
| plain accuracy, untinted exists_cs (guard) | d0_only | 1 | [99.4, 99.2, 99.6] | 99.4 (0.2) | -0.067 [-0.354, 0.22] | 0/2/1 |
| plain accuracy, untinted exists_cs (guard) | d0_only | 4 | [99.6, 99.0, 99.0] | 99.2 (0.346) | -0.067 [-1.214, 1.081] | 2/0/1 |
| plain accuracy, untinted exists_cs (guard) | matched_random | 1 | [99.4, 99.4, 99.6] | 99.467 (0.115) |  |  |
| plain accuracy, untinted exists_cs (guard) | matched_random | 4 | [99.4, 98.8, 99.6] | 99.267 (0.416) |  |  |
| plain accuracy, untinted exists_cs (guard) | sift_d030 | 1 | [99.2, 99.4, 99.6] | 99.4 (0.2) | -0.067 [-0.354, 0.22] | 0/2/1 |
| plain accuracy, untinted exists_cs (guard) | sift_d030 | 4 | [99.6, 98.6, 99.6] | 99.267 (0.577) | -0.0 [-0.497, 0.497] | 1/1/1 |
| plain accuracy, untinted compare_shape | d0_only | 1 | [97.8, 96.2, 96.8] | 96.933 (0.808) | -0.867 [-4.099, 2.366] | 1/0/2 |
| plain accuracy, untinted compare_shape | d0_only | 4 | [98.6, 98.2, 99.2] | 98.667 (0.503) | 1.467 [-4.666, 7.599] | 2/0/1 |
| plain accuracy, untinted compare_shape | matched_random | 1 | [97.4, 98.4, 97.6] | 97.8 (0.529) |  |  |
| plain accuracy, untinted compare_shape | matched_random | 4 | [94.4, 98.8, 98.4] | 97.2 (2.433) |  |  |
| plain accuracy, untinted compare_shape | sift_d030 | 1 | [97.4, 98.6, 98.2] | 98.067 (0.611) | 0.267 [-0.492, 1.026] | 2/1/0 |
| plain accuracy, untinted compare_shape | sift_d030 | 4 | [99.6, 99.2, 99.8] | 99.533 (0.306) | 2.333 [-3.958, 8.625] | 3/0/0 |
| final training loss (mean of the last 10 steps) | d0_only | 1 | [0.0619, 0.0635, 0.1161] | 0.081 (0.031) |  |  |
| final training loss (mean of the last 10 steps) | d0_only | 4 | [0.0008, 0.0041, 0.0025] | 0.002 (0.002) |  |  |
| final training loss (mean of the last 10 steps) | matched_random | 1 | [0.0633, 0.0392, 0.0937] | 0.065 (0.027) |  |  |
| final training loss (mean of the last 10 steps) | matched_random | 4 | [0.0065, 0.0034, 0.0125] | 0.007 (0.005) |  |  |
| final training loss (mean of the last 10 steps) | sift_d030 | 1 | [0.0737, 0.0355, 0.0782] | 0.062 (0.023) |  |  |
| final training loss (mean of the last 10 steps) | sift_d030 | 4 | [0.0017, 0.0036, 0.0034] | 0.003 (0.001) |  |  |

Frozen model on this evaluation: `{'cue_conflict': 84.4, 'cue_aligned': 86.6, 'gap': 2.2, 'plain_count_cs': 64.2, 'plain_exists_cs': 99.4, 'plain_compare_shape': 88.2, 'loss_last10': None}`

## Training
| arm | tinted d=1 (of 200) per seed | steps per length |
|---|---|---|
| d0_only | [0, 0, 0] | {'1': 100, '4': 400} |
| matched_random | [10, 10, 14] | {'1': 100, '4': 400} |
| sift_d030 | [60, 60, 60] | {'1': 100, '4': 400} |

## Caveats
- 3 seeds per arm and length: paired sd has 2 df; read the intervals, not the sign counts
- dev/pilot study: no pass/fail, no claim; the next-step rule only decides whether a test is PROPOSED
- one model (SmolVLM2 at 384 px), one planted cue (a background tint), one template, one budget (200 tinted + 200 untinted examples)
- tinted evaluation items are the same dev questions under each tint: aligned and conflict items are paired within item

Template rule re-measured on this run's frozen model: `{'frozen_untinted_plain_by_template': {'exists_cs': 99.4, 'compare_shape': 88.2, 'count_cs': 64.2}, 'rule_picks': 'compare_shape', 'used': 'compare_shape'}`
