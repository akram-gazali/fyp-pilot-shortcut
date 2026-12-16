# Stage 10a: training-length sweep on SmolVLM2 (dev, exploratory)

**DEV / PILOT ONLY - NOT RESULTS (Stage 10a: training-length sweep, SmolVLM2)**

Epochs [1, 4]; seeds [0, 1, 2]; lr 5e-05, batch 4. Accuracy in points. Differences are paired by seed against matched_random: mean [95% interval, df 2] and signs +/0/-. No pass/fail rule.

## Readings (trained-template conflict accuracy)

| reading | epochs | mean [95% CI] | per seed | signs +/0/- |
|---|---|---|---|---|
| (a) d0_only minus matched_random | 1 | 1.11 [-3.48, 5.7] | [-0.95, 2.62, 1.66] | 2/0/1 |
| (a) d0_only minus matched_random | 4 | 2.533 [-3.298, 8.365] | [0.95, 5.23, 1.42] | 3/0/0 |
| (b) sift_d030 minus matched_random | 1 | 0.793 [-3.485, 5.072] | [-1.19, 1.91, 1.66] | 2/0/1 |
| (b) sift_d030 minus matched_random | 4 | 1.82 [-9.749, 13.389] | [-3.34, 5.71, 3.09] | 2/0/1 |
| (c) change in (b), 4 minus 1 epochs | | 1.027 [-6.415, 8.468] | [-2.15, 3.8, 1.43] | 2/0/1 |

## Next-step rule (fixed in PROTOCOL.md before the run; a proposal, not a claim)

- (a) at 4 epochs: mean 2.533, per seed [0.95, 5.23, 1.42]: condition met = **False**
- (b) larger at 4 than at 1 epochs, per seed [False, True, True]: condition met = **True**
- **Propose a pre-registered SIFT-versus-random test: NO** (this setup does not produce shortcut learning at these lengths, by the rule; no test is run)

## All metrics per arm and length

| metric | arm | epochs | per seed | mean (sd) | minus baseline [95% CI] | signs +/0/- |
|---|---|---|---|---|---|---|
| conflict accuracy, count_cs and exists_cs (trained templates) | d0_only | 1 | [89.29, 89.76, 89.76] | 89.603 (0.271) | 1.11 [-3.48, 5.7] | 2/0/1 |
| conflict accuracy, count_cs and exists_cs (trained templates) | d0_only | 4 | [91.19, 90.71, 90.71] | 90.87 (0.277) | 2.533 [-3.298, 8.365] | 3/0/0 |
| conflict accuracy, count_cs and exists_cs (trained templates) | matched_random | 1 | [90.24, 87.14, 88.1] | 88.493 (1.587) |  |  |
| conflict accuracy, count_cs and exists_cs (trained templates) | matched_random | 4 | [90.24, 85.48, 89.29] | 88.337 (2.519) |  |  |
| conflict accuracy, count_cs and exists_cs (trained templates) | sift_d030 | 1 | [89.05, 89.05, 89.76] | 89.287 (0.41) | 0.793 [-3.485, 5.072] | 2/0/1 |
| conflict accuracy, count_cs and exists_cs (trained templates) | sift_d030 | 4 | [86.9, 91.19, 92.38] | 90.157 (2.882) | 1.82 [-9.749, 13.389] | 2/0/1 |
| accuracy on trained-template items where the shortcut agrees with the truth | d0_only | 1 | [95.86, 96.9, 96.72] | 96.493 (0.556) | 0.173 [-2.634, 2.981] | 1/1/1 |
| accuracy on trained-template items where the shortcut agrees with the truth | d0_only | 4 | [98.28, 99.31, 97.76] | 98.45 (0.789) | 0.0 [-3.658, 3.658] | 1/0/2 |
| accuracy on trained-template items where the shortcut agrees with the truth | matched_random | 1 | [96.72, 96.9, 95.34] | 96.32 (0.853) |  |  |
| accuracy on trained-template items where the shortcut agrees with the truth | matched_random | 4 | [98.45, 97.76, 99.14] | 98.45 (0.69) |  |  |
| accuracy on trained-template items where the shortcut agrees with the truth | sift_d030 | 1 | [95.86, 97.76, 95.69] | 96.437 (1.149) | 0.117 [-2.078, 2.311] | 2/0/1 |
| accuracy on trained-template items where the shortcut agrees with the truth | sift_d030 | 4 | [98.97, 99.14, 97.76] | 98.623 (0.752) | 0.173 [-3.335, 3.682] | 2/0/1 |
| plain accuracy, seen templates | d0_only | 1 | [93.87, 94.67, 94.67] | 94.403 (0.462) | 0.513 [-1.1, 2.126] | 2/0/1 |
| plain accuracy, seen templates | d0_only | 4 | [96.53, 96.4, 96.13] | 96.353 (0.204) | 0.6 [-2.134, 3.334] | 1/1/1 |
| plain accuracy, seen templates | matched_random | 1 | [94.07, 94.0, 93.6] | 93.89 (0.254) |  |  |
| plain accuracy, seen templates | matched_random | 4 | [96.53, 94.53, 96.2] | 95.753 (1.072) |  |  |
| plain accuracy, seen templates | sift_d030 | 1 | [93.8, 94.87, 94.33] | 94.333 (0.535) | 0.443 [-1.101, 1.988] | 2/0/1 |
| plain accuracy, seen templates | sift_d030 | 4 | [95.47, 96.67, 96.87] | 96.337 (0.757) | 0.583 [-3.396, 4.563] | 2/0/1 |
| compare_cx conflict accuracy (reported, not read) | d0_only | 1 | [99.56, 89.38, 95.13] | 94.69 (5.104) | -0.74 [-1.385, -0.095] | 0/0/3 |
| compare_cx conflict accuracy (reported, not read) | d0_only | 4 | [92.92, 91.15, 96.46] | 93.51 (2.704) | 0.293 [-4.661, 5.247] | 2/0/1 |
| compare_cx conflict accuracy (reported, not read) | matched_random | 1 | [100.0, 90.27, 96.02] | 95.43 (4.892) |  |  |
| compare_cx conflict accuracy (reported, not read) | matched_random | 4 | [94.69, 88.94, 96.02] | 93.217 (3.763) |  |  |
| compare_cx conflict accuracy (reported, not read) | sift_d030 | 1 | [99.56, 90.27, 96.9] | 95.577 (4.784) | 0.147 [-1.523, 1.816] | 1/1/1 |
| compare_cx conflict accuracy (reported, not read) | sift_d030 | 4 | [94.25, 89.38, 93.81] | 92.48 (2.694) | -0.737 [-4.09, 2.616] | 1/0/2 |
| compare_cx non-conflict items, intended yes (reported, not read) | d0_only | 1 | [67.96, 92.24, 81.84] | 80.68 (12.181) | 1.493 [-4.377, 7.364] | 2/0/1 |
| compare_cx non-conflict items, intended yes (reported, not read) | d0_only | 4 | [98.78, 97.14, 98.57] | 98.163 (0.892) | -1.02 [-4.076, 2.036] | 1/0/2 |
| compare_cx non-conflict items, intended yes (reported, not read) | matched_random | 1 | [64.29, 90.41, 82.86] | 79.187 (13.442) |  |  |
| compare_cx non-conflict items, intended yes (reported, not read) | matched_random | 4 | [98.57, 99.39, 99.59] | 99.183 (0.54) |  |  |
| compare_cx non-conflict items, intended yes (reported, not read) | sift_d030 | 1 | [67.96, 91.43, 85.1] | 81.497 (12.143) | 2.31 [-0.985, 5.605] | 3/0/0 |
| compare_cx non-conflict items, intended yes (reported, not read) | sift_d030 | 4 | [98.98, 97.76, 99.18] | 98.64 (0.769) | -0.543 [-3.094, 2.007] | 1/0/2 |
| final training loss (mean of the last 10 steps) | d0_only | 1 | [0.0595, 0.056, 0.0789] | 0.065 (0.012) |  |  |
| final training loss (mean of the last 10 steps) | d0_only | 4 | [0.017, 0.0009, 0.0051] | 0.008 (0.008) |  |  |
| final training loss (mean of the last 10 steps) | matched_random | 1 | [0.038, 0.0968, 0.0482] | 0.061 (0.031) |  |  |
| final training loss (mean of the last 10 steps) | matched_random | 4 | [0.0033, 0.0419, 0.0008] | 0.015 (0.023) |  |  |
| final training loss (mean of the last 10 steps) | sift_d030 | 1 | [0.0664, 0.0579, 0.0809] | 0.068 (0.012) |  |  |
| final training loss (mean of the last 10 steps) | sift_d030 | 4 | [0.0119, 0.0025, 0.0016] | 0.005 (0.006) |  |  |

Frozen model on this evaluation: `{'trained_conflict': 66.67, 'trained_non_conflict': 92.76, 'plain_seen': 83.93, 'loss_last10': None, 'heldout_conflict': 99.12, 'non_conflict_yes': 54.69}`

## Training
| arm | realised d=1 % (all) per seed | steps per length |
|---|---|---|
| d0_only | [0.0, 0.0, 0.0] | {'1': 100, '4': 400} |
| matched_random | [5.0, 6.75, 4.5] | {'1': 100, '4': 400} |
| sift_d030 | [18.0, 18.0, 18.0] | {'1': 100, '4': 400} |

## Caveats
- 3 seeds per arm and length: paired sd has 2 df; read the intervals, not the sign counts
- dev/pilot study: no pass/fail, no claim; the next-step rule only decides whether a test is PROPOSED
- one model (SmolVLM2 at 384 px), one pool, one budget (400 examples), constant learning rate; 4 epochs repeat the same 400 examples
- compare_cx is reported, not read: conflict items are all intended 'no' and the frozen model leans towards 'no'
