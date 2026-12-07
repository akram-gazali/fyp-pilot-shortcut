# Stage 6c: dev check of option (a), held-out conflict accuracy

**DEV / PILOT ONLY - NOT RESULTS**

1 epoch, lr 5e-05, batch 4; seeds [0, 1, 2, 3, 4]; baseline matched_random. Accuracy points.

| metric | arm | per seed | mean (sd) | minus baseline [95% CI] | signs +/0/- |
|---|---|---|---|---|---|
| held-out conflict accuracy (PRIMARY under option a) | matched_random | [84.51, 74.34, 96.46, 76.55, 67.7] | 79.912 (11.028) | | |
| held-out conflict accuracy (PRIMARY under option a) | sa_d030 | [95.13, 86.28, 94.69, 77.43, 84.96] | 87.698 (7.4) | 7.786 [-2.108, 17.68] | 4/0/1 |
| held-out conflict accuracy (PRIMARY under option a) | shortcut_aware | [96.9, 86.73, 93.81, 79.2, 90.71] | 89.47 (6.866) | 9.558 [-2.759, 21.875] | 4/0/1 |
| joint score, held-out (paired) | matched_random | [62.18, 67.0, 74.04, 66.75, 73.18] | 68.63 (4.944) | | |
| joint score, held-out (paired) | sa_d030 | [71.82, 69.96, 71.32, 70.7, 79.73] | 72.706 (3.988) | 4.076 [-1.631, 9.783] | 4/0/1 |
| joint score, held-out (paired) | shortcut_aware | [72.19, 70.33, 67.12, 73.79, 86.53] | 73.992 (7.435) | 5.362 [-4.318, 15.042] | 4/0/1 |
| conflict accuracy, count and exists (frozen shortcuts) | matched_random | [89.29, 93.57, 94.52, 92.38, 89.29] | 91.81 (2.422) | | |
| conflict accuracy, count and exists (frozen shortcuts) | sa_d030 | [94.29, 92.38, 95.0, 94.05, 94.76] | 94.096 (1.03) | 2.286 [-1.292, 5.864] | 4/0/1 |
| conflict accuracy, count and exists (frozen shortcuts) | shortcut_aware | [95.95, 93.81, 95.95, 95.48, 92.86] | 94.81 (1.401) | 3.0 [-0.029, 6.029] | 5/0/0 |
| plain accuracy, all held-out questions | matched_random | [96.25, 93.91, 99.09, 94.42, 92.09] | 95.152 (2.654) | | |
| plain accuracy, all held-out questions | sa_d030 | [98.78, 96.55, 98.68, 94.73, 96.25] | 96.998 (1.725) | 1.846 [-0.468, 4.16] | 4/0/1 |
| plain accuracy, all held-out questions | shortcut_aware | [99.19, 96.86, 98.48, 95.03, 97.57] | 97.426 (1.605) | 2.274 [-0.655, 5.203] | 4/0/1 |
| plain accuracy, seen templates (guard) | matched_random | [96.27, 97.2, 97.47, 96.93, 95.73] | 96.72 (0.711) | | |
| plain accuracy, seen templates (guard) | sa_d030 | [97.4, 96.67, 97.8, 97.8, 97.87] | 97.508 (0.504) | 0.788 [-0.438, 2.014] | 4/0/1 |
| plain accuracy, seen templates (guard) | shortcut_aware | [97.93, 96.53, 98.13, 98.0, 96.93] | 97.504 (0.724) | 0.784 [-0.318, 1.886] | 4/0/1 |
| held-out non-conflict items, intended yes | matched_random | [99.59, 99.59, 99.8, 99.59, 98.98] | 99.51 (0.31) | | |
| held-out non-conflict items, intended yes | sa_d030 | [99.8, 99.39, 99.8, 99.8, 99.39] | 99.636 (0.225) | 0.126 [-0.163, 0.415] | 3/1/1 |
| held-out non-conflict items, intended yes | shortcut_aware | [99.8, 99.8, 99.8, 99.8, 99.39] | 99.718 (0.183) | 0.208 [0.028, 0.388] | 4/1/0 |
| held-out non-conflict items, intended no | matched_random | [100.0, 100.0, 100.0, 100.0, 100.0] | 100.0 (0.0) | | |
| held-out non-conflict items, intended no | sa_d030 | [100.0, 100.0, 100.0, 100.0, 100.0] | 100.0 (0.0) | 0.0 [0.0, 0.0] | 0/5/0 |
| held-out non-conflict items, intended no | shortcut_aware | [100.0, 100.0, 100.0, 99.63, 100.0] | 99.926 (0.165) | -0.074 [-0.279, 0.131] | 0/4/1 |

## Paired detectable difference for the primary
MDD in points (80% power, alpha 0.05); items and test scenes for a 3-point margin. `paired` uses the sd of same-seed differences; `upper95` its upper 95% bound.

| arm | sd paired [95%] | psi | n | k | MDD paired | MDD paired upper95 |
|---|---|---|---|---|---|---|
| sa_d030 | 7.97 [4.775, 22.911] | 0.1168 | dev_n=226 | 5 | 11.64 | None |
| sa_d030 | 7.97 [4.775, 22.911] | 0.1168 | dev_n=226 | 8 | 9.97 | None |
| sa_d030 | 7.97 [4.775, 22.911] | 0.1168 | test_n=119 (what-if rate, ASSUMED) | 5 | None | None |
| sa_d030 | 7.97 [4.775, 22.911] | 0.1168 | test_n=119 (what-if rate, ASSUMED) | 8 | 11.43 | None |
| shortcut_aware | 9.922 [5.944, 28.523] | 0.1363 | dev_n=226 | 5 | None | None |
| shortcut_aware | 9.922 [5.944, 28.523] | 0.1363 | dev_n=226 | 8 | 11.79 | None |
| shortcut_aware | 9.922 [5.944, 28.523] | 0.1363 | test_n=119 (what-if rate, ASSUMED) | 5 | None | None |
| shortcut_aware | 9.922 [5.944, 28.523] | 0.1363 | test_n=119 (what-if rate, ASSUMED) | 8 | 13.23 | None |

| arm | k | conflict items (test scenes), paired sd | paired sd upper95 |
|---|---|---|---|
| sa_d030 | 5 | not reachable | not reachable |
| sa_d030 | 8 | not reachable | not reachable |
| shortcut_aware | 5 | not reachable | not reachable |
| shortcut_aware | 8 | not reachable | not reachable |

## Dev reading rule (PROTOCOL.md version 4 draft)
| arm | mean >= 3 | interval excludes 0 | seen guard | non-conflict yes guard | supported on dev |
|---|---|---|---|---|---|
| sa_d030 | True | False | True | True | **False** |
| shortcut_aware | True | False | True | True | **False** |

Frozen model on this evaluation: `{'primary_heldout_conflict': 67.7, 'joint_heldout': 60.2, 'conflict_overall': 88.33, 'plain_heldout': 91.68, 'plain_seen': 93.67, 'non_conflict_yes': 98.16, 'non_conflict_no': 100.0}`

## Training
| arm | d=1 % per seed | final loss per seed |
|---|---|---|
| matched_random | [6.25, 8.44, 5.62, 7.5, 5.94] | [0.0025, 0.0647, 0.0282, 0.002, 0.0217] |
| sa_d030 | [22.5, 22.5, 22.5, 22.5, 22.5] | [0.0084, 0.0356, 0.0191, 0.008, 0.0343] |
| shortcut_aware | [75.0, 75.0, 75.0, 75.0, 75.0] | [0.0177, 0.0154, 0.0205, 0.0132, 0.0183] |

## Descriptive: AUC of yes vs no margin
| arm | relevant edits | originals |
|---|---|---|
| matched_random | [0.94763, 0.97795, 0.98856, 0.9714, 0.97115] | [0.9989878209348255, 0.9987409479921001, 0.999814845292956, 0.9986257406188281, 0.9955315997366688] |
| sa_d030 | [0.9745, 0.96191, 0.97246, 0.97769, 0.97754] | [0.9996173469387755, 0.9991894338380514, 0.9998107307439105, 0.9990742264647795, 0.9988767281105991] |
| shortcut_aware | [0.9816, 0.97863, 0.97792, 0.98301, 0.9877] | [0.9998271889400921, 0.999563857801185, 0.9999135944700461, 0.9989219881500987, 0.9987779789335088] |

Repeatability against the identical Stage 6b runs (seen accuracy and overall conflict accuracy): mean absolute difference 0.038 points; 20 of 30 values identical.

## Caveats
- 5 seeds per arm: the paired sd has 4 df (interval about 0.6x to 2.9x); read intervals
- conflict items are all intended 'no': a bias toward 'no' would look like a gain (see the non-conflict yes guard)
- test items per scene is the what-if rate measured on dev-scene compare_cs questions; the test file was not read
- dev held-out compare_cx has the structure of compare_cs, not its signature; transfer to compare_cs is assumed
- two compare_cx questions per eval scene: items on one scene are not independent
