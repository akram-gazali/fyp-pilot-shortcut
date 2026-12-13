# TEST STUDY (PROTOCOL v6)

**TEST STUDY - PROTOCOL v6 - RESULTS (read with the success rule in PROTOCOL.md)**

72 runs and the frozen run, commit `917df5d`, fingerprint `29781ae675260af7`. Seeds [21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44]; 1703 trained-template conflict items; accuracy points.

## Success rule (primary)

| condition | met |
|---|---|
| primary_mean_at_least_margin | True |
| primary_interval_excludes_zero | True |
| seen_guard_passed | True |
| non_conflict_guard_passed | True |
| success | True |

## Reference of 2.0 points (pre-declared; does not gate success)

Effect minus reference: -0.495; CI minus reference: [-1.804, 0.813]. Practically meaningful (success and CI lower bound >= 2.0): **False**.

## Primary comparison: sift_d030 minus loss_hard_mining

| metric | mean [95% CI] | paired sd | signs +/0/- |
|---|---|---|---|
| conflict accuracy, trained templates (count_cs + exists_cs) (PRIMARY) | 1.505 [0.196, 2.813] | 3.097 | 20/0/4 |
| conflict accuracy, count_cs | 2.042 [0.238, 3.846] | 4.271 | 19/1/4 |
| conflict accuracy, exists_cs | 0.105 [-0.092, 0.303] | 0.467 | 9/11/4 |
| non-conflict accuracy, trained templates (guard) | 4.07 [3.001, 5.14] | 2.533 | 24/0/0 |
| plain accuracy, seen templates (guard) | 1.901 [1.156, 2.646] | 1.765 | 21/0/3 |
| held-out compare_cx conflict accuracy (secondary 2, exploratory) | -3.491 [-8.416, 1.434] | 11.661 | 9/0/15 |
| compare_cx non-conflict, intended yes | -0.251 [-0.348, -0.153] | 0.231 | 1/1/22 |
| compare_cx non-conflict, intended no | -0.233 [-0.693, 0.227] | 1.09 | 6/10/8 |

MDD from the observed paired sd: 1.85 points. Items: {'n_items': 1703, 'discordant_share_mean': 0.0838, 'first_only_correct_share_mean': 0.0494, 'second_only_correct_share_mean': 0.0344}

## Secondary 1: replication (descriptive): sift_d030 minus matched_random

| metric | mean [95% CI] | paired sd | signs +/0/- |
|---|---|---|---|
| conflict accuracy, trained templates (count_cs + exists_cs) (PRIMARY) | 1.22 [-0.802, 3.243] | 4.79 | 16/0/8 |
| conflict accuracy, count_cs | 1.628 [-1.15, 4.406] | 6.578 | 15/1/8 |
| conflict accuracy, exists_cs | 0.158 [0.026, 0.291] | 0.313 | 14/4/6 |
| non-conflict accuracy, trained templates (guard) | 0.042 [-0.733, 0.817] | 1.835 | 9/1/14 |
| plain accuracy, seen templates (guard) | 0.426 [-0.4, 1.252] | 1.956 | 16/0/8 |
| held-out compare_cx conflict accuracy (secondary 2, exploratory) | 1.691 [-1.984, 5.365] | 8.7 | 13/0/11 |
| compare_cx non-conflict, intended yes | 0.158 [0.059, 0.257] | 0.235 | 17/2/5 |
| compare_cx non-conflict, intended no | -0.0 [-0.255, 0.254] | 0.603 | 6/12/6 |

MDD from the observed paired sd: 2.862 points. Items: {'n_items': 1703, 'discordant_share_mean': 0.0763, 'first_only_correct_share_mean': 0.0443, 'second_only_correct_share_mean': 0.0321}

## Per arm

| metric | arm | mean (sd) | per seed |
|---|---|---|---|
| conflict accuracy, trained templates (count_cs + exists_cs) (PRIMARY) | sift_d030 | 93.896 (2.076) | [93.89, 95.48, 93.07, 94.72, 93.54, 89.96, 96.01, 95.54, 92.89, 95.13, 97.06, 95.13, 95.77, 92.48, 94.83, 93.72, 93.31, 95.42, 93.83, 92.43, 91.78, 95.13, 87.55, 94.83] |
| conflict accuracy, trained templates (count_cs + exists_cs) (PRIMARY) | loss_hard_mining | 92.391 (2.31) | [92.19, 90.55, 92.19, 93.83, 93.48, 93.25, 94.72, 92.25, 90.78, 94.48, 94.3, 86.44, 95.07, 91.9, 94.66, 92.19, 95.3, 90.25, 87.49, 90.78, 93.6, 90.14, 93.01, 94.54] |
| conflict accuracy, trained templates (count_cs + exists_cs) (PRIMARY) | matched_random | 92.675 (4.301) | [92.66, 88.43, 94.25, 93.01, 94.25, 86.73, 93.66, 94.6, 94.77, 94.3, 95.83, 89.61, 94.89, 92.43, 93.36, 95.07, 95.36, 95.36, 93.19, 94.72, 93.78, 93.54, 95.01, 75.4] |
| conflict accuracy, count_cs | sift_d030 | 91.598 (2.863) | [91.54, 93.74, 90.49, 92.68, 91.06, 86.1, 94.63, 93.82, 90.16, 93.25, 96.02, 93.25, 94.23, 89.59, 92.93, 91.3, 90.73, 93.66, 91.46, 89.59, 89.02, 93.33, 82.85, 92.93] |
| conflict accuracy, count_cs | loss_hard_mining | 89.556 (3.222) | [89.19, 86.91, 89.19, 91.46, 91.06, 90.65, 92.68, 89.35, 87.89, 92.44, 92.6, 81.22, 93.25, 88.86, 92.68, 89.27, 93.58, 86.5, 82.68, 87.24, 91.22, 86.42, 90.41, 92.6] |
| conflict accuracy, count_cs | matched_random | 89.97 (5.9) | [90.16, 84.07, 92.03, 90.33, 92.2, 81.71, 91.46, 92.6, 92.93, 92.2, 94.23, 85.69, 92.93, 89.59, 90.81, 93.25, 93.82, 93.58, 90.65, 92.76, 91.71, 91.14, 93.09, 66.34] |
| conflict accuracy, exists_cs | sift_d030 | 99.868 (0.232) | [100.0, 100.0, 99.79, 100.0, 100.0, 100.0, 99.58, 100.0, 100.0, 100.0, 99.79, 100.0, 99.79, 100.0, 99.79, 100.0, 100.0, 100.0, 100.0, 99.79, 98.94, 99.79, 99.79, 99.79] |
| conflict accuracy, exists_cs | loss_hard_mining | 99.763 (0.405) | [100.0, 100.0, 100.0, 100.0, 99.79, 100.0, 100.0, 99.79, 98.31, 99.79, 98.73, 100.0, 99.79, 99.79, 99.79, 99.79, 99.79, 100.0, 100.0, 100.0, 99.79, 99.79, 99.79, 99.58] |
| conflict accuracy, exists_cs | matched_random | 99.71 (0.305) | [99.15, 99.79, 100.0, 100.0, 99.58, 99.79, 99.37, 99.79, 99.58, 99.79, 100.0, 99.79, 100.0, 99.79, 100.0, 99.79, 99.37, 100.0, 99.79, 99.79, 99.15, 99.79, 100.0, 98.94] |
| non-conflict accuracy, trained templates (guard) | sift_d030 | 97.883 (1.047) | [98.65, 97.78, 98.17, 97.0, 97.82, 95.25, 98.74, 97.61, 98.61, 98.13, 99.04, 98.22, 98.69, 98.22, 98.39, 97.78, 98.87, 98.04, 98.0, 97.69, 96.47, 98.3, 94.91, 98.82] |
| non-conflict accuracy, trained templates (guard) | loss_hard_mining | 93.813 (2.405) | [91.42, 93.21, 92.86, 94.3, 94.56, 94.43, 95.73, 94.69, 93.34, 95.17, 97.26, 89.55, 98.04, 95.47, 97.43, 92.25, 95.99, 91.82, 88.33, 91.08, 94.78, 91.64, 93.91, 94.25] |
| non-conflict accuracy, trained templates (guard) | matched_random | 97.841 (1.738) | [98.39, 98.17, 99.0, 97.3, 98.13, 93.64, 98.82, 98.39, 97.87, 97.65, 98.65, 96.56, 98.69, 98.26, 99.09, 98.56, 98.56, 98.74, 98.48, 99.35, 98.17, 98.08, 98.04, 91.6] |
| plain accuracy, seen templates (guard) | sift_d030 | 96.918 (0.948) | [97.28, 97.35, 97.03, 96.87, 96.65, 94.48, 97.95, 97.3, 96.85, 97.55, 98.23, 97.45, 97.82, 96.75, 97.22, 96.7, 96.87, 97.38, 97.18, 96.33, 95.8, 97.5, 94.2, 97.28] |
| plain accuracy, seen templates (guard) | loss_hard_mining | 95.017 (1.499) | [94.13, 94.28, 94.73, 95.67, 95.62, 95.57, 96.48, 95.23, 94.18, 96.17, 96.6, 91.82, 97.48, 95.63, 97.1, 94.28, 96.43, 93.67, 91.68, 93.32, 95.82, 93.6, 95.38, 95.53] |
| plain accuracy, seen templates (guard) | matched_random | 96.491 (1.859) | [96.75, 95.27, 97.6, 96.4, 97.03, 92.77, 97.32, 97.28, 97.23, 96.88, 97.8, 95.27, 97.65, 96.68, 96.92, 97.45, 97.1, 97.32, 96.85, 97.6, 96.85, 96.85, 97.57, 89.35] |
| held-out compare_cx conflict accuracy (secondary 2, exploratory) | sift_d030 | 81.068 (14.044) | [95.52, 93.18, 71.08, 93.28, 81.06, 95.42, 73.52, 86.05, 83.91, 81.98, 74.64, 96.23, 88.9, 87.78, 80.04, 74.34, 94.09, 73.63, 83.71, 93.28, 67.11, 42.06, 86.66, 48.17] |
| held-out compare_cx conflict accuracy (secondary 2, exploratory) | loss_hard_mining | 84.56 (13.705) | [98.37, 98.07, 87.98, 92.87, 89.61, 98.17, 92.87, 91.14, 73.63, 96.64, 65.38, 89.31, 77.19, 72.4, 81.57, 71.18, 89.92, 86.25, 89.71, 94.91, 84.11, 75.46, 94.5, 38.19] |
| held-out compare_cx conflict accuracy (secondary 2, exploratory) | matched_random | 79.377 (13.431) | [87.98, 82.48, 70.37, 95.82, 73.12, 88.39, 80.55, 89.21, 83.6, 97.35, 80.14, 88.39, 75.56, 81.98, 88.49, 70.77, 86.25, 48.68, 84.62, 94.09, 69.14, 45.72, 83.2, 59.16] |
| compare_cx non-conflict, intended yes | sift_d030 | 99.551 (0.229) | [99.6, 99.65, 99.6, 99.45, 99.85, 99.6, 99.45, 99.19, 99.7, 99.65, 99.7, 99.7, 99.45, 99.55, 98.79, 99.45, 99.7, 99.9, 99.35, 99.6, 99.55, 99.55, 99.4, 99.8] |
| compare_cx non-conflict, intended yes | loss_hard_mining | 99.802 (0.089) | [99.75, 99.7, 99.85, 99.85, 99.9, 99.6, 99.8, 99.8, 100.0, 99.8, 99.85, 99.75, 99.75, 99.85, 99.75, 99.85, 99.8, 99.65, 99.7, 99.85, 99.85, 99.8, 99.8, 99.95] |
| compare_cx non-conflict, intended yes | matched_random | 99.393 (0.295) | [99.3, 99.75, 99.55, 98.79, 99.7, 99.24, 99.6, 99.04, 99.65, 98.99, 99.35, 99.14, 99.4, 99.7, 98.74, 99.45, 99.65, 99.65, 99.09, 99.7, 99.4, 99.55, 99.45, 99.55] |
| compare_cx non-conflict, intended no | sift_d030 | 99.54 (1.154) | [100.0, 100.0, 99.38, 100.0, 100.0, 100.0, 99.17, 100.0, 99.9, 99.9, 99.79, 100.0, 100.0, 100.0, 100.0, 99.79, 100.0, 99.9, 99.9, 100.0, 98.97, 94.73, 99.9, 97.62] |
| compare_cx non-conflict, intended no | loss_hard_mining | 99.773 (0.77) | [100.0, 100.0, 99.9, 99.9, 100.0, 100.0, 100.0, 100.0, 99.79, 100.0, 99.79, 100.0, 99.79, 99.9, 99.9, 99.9, 100.0, 99.9, 100.0, 100.0, 99.9, 99.69, 100.0, 96.18] |
| compare_cx non-conflict, intended no | matched_random | 99.54 (0.927) | [100.0, 99.9, 99.69, 100.0, 99.59, 99.9, 99.69, 100.0, 99.9, 100.0, 99.9, 100.0, 99.79, 100.0, 100.0, 99.59, 100.0, 97.73, 99.9, 100.0, 99.48, 96.38, 99.9, 97.62] |

Frozen model: `{'trained_conflict_all': 90.6, 'trained_conflict_count_cs': 87.15, 'trained_conflict_exists_cs': 99.58, 'trained_consistent': 96.3, 'plain_seen': 93.97, 'cx_conflict': 75.97, 'cx_non_conflict_yes': 97.73, 'cx_non_conflict_no': 99.69}`

## Caveats
- 24 seeds; planning sd came from 5 dev seeds; item noise does not shrink with more seeds
- compare_cx conflict items are all intended 'no': a bias toward 'no' would look like a gain (read it with non-conflict yes)
- items on one scene are not independent
- the secondaries carry no pass/fail and no multiplicity claim
