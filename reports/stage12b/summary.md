# Stage 12B: pair-training pilot (SmolVLM2)

**DEV / PILOT ONLY - NOT RESULTS (Stage 12B: pair-training pilot)**

3 seeds: no significance is claimed. Mean and range over seeds.

| Arm | joint | bm_raw | bm_cal | auc_tie | cc_joint | fewer_b1 | fewer_b3 | retention |
|---|---|---|---|---|---|---|---|---|
| matched_random | 51.3 (47.5 to 54.6) | 62.6 (56.7 to 67.5) | 71.0 (67.9 to 72.9) | 79.7 (79.4 to 80.4) | 49.6 (44.0 to 56.0) | 60.0 (53.3 to 71.1) | 97.2 (93.3 to 100.0) | 92.8 (92.3 to 93.5) |
| group_balanced | 35.3 (27.1 to 41.6) | 71.1 (69.2 to 74.6) | 73.6 (72.1 to 76.2) | 83.6 (82.9 to 84.0) | 57.2 (50.7 to 61.3) | 63.7 (58.9 to 72.2) | 97.8 (95.0 to 100.0) | 91.9 (91.5 to 92.5) |
| matched_unpaired | 40.9 (39.2 to 43.7) | 75.0 (72.1 to 78.8) | 76.1 (74.6 to 77.5) | 84.6 (84.1 to 85.0) | 60.4 (58.7 to 62.7) | 65.9 (62.2 to 67.8) | 95.0 (93.3 to 96.7) | 92.7 (92.7 to 92.8) |
| sift_pairs | 35.9 (11.4 to 49.6) | 69.0 (57.5 to 76.7) | 72.9 (70.4 to 75.0) | 84.5 (81.4 to 87.5) | 55.0 (48.0 to 59.0) | 64.4 (55.6 to 73.3) | 95.0 (91.7 to 96.7) | 91.7 (90.8 to 92.5) |

Frozen: joint 28.1, bm_raw 67.5, bm_cal 64.6, auc_tie 76.1, cc_joint 58.0, fewer_b1 84.4, fewer_b3 81.7, retention 87.0

Retention: counts are scored after the space but trained on bare digits, so a change from the frozen model is not evidence of lost counting skill. Gate (4) compares two trained arms.

## Gate

- 1_pairing_helps: False
- 2_more_than_a_cut_off_shift: True
- 3_transfer_holds: False
- 4_retention: True

Outcome(s):
- group_balanced ≈ sift_pairs, both above recalibrated random: coverage of the cases matters, not pairing (12D may test group_balanced against matched_random)

## Distractors (secondary): w_more raw error %, with / without the flag, mean over seeds

| Arm | Flag | B2_eq | B3_lt | B4_lt0 | B5_zero |
|---|---|---|---|---|---|
| matched_random | flag_drop_color | 67.8 / 70.6 | 41.1 / 10.0 | 11.1 / 0.0 | 15.6 / 0.0 |
| matched_random | flag_drop_shape | 70.0 / 68.3 | 34.4 / 16.7 | 11.1 / 0.0 | 15.6 / 0.0 |
| group_balanced | flag_drop_color | 26.7 / 30.0 | 12.2 / 0.0 | 1.1 / 0.0 | 0.0 / 0.0 |
| group_balanced | flag_drop_shape | 34.4 / 22.2 | 10.0 / 2.2 | 1.1 / 0.0 | 0.0 / 0.0 |
| matched_unpaired | flag_drop_color | 18.3 / 17.2 | 6.7 / 0.0 | 1.1 / 0.0 | 0.0 / 1.1 |
| matched_unpaired | flag_drop_shape | 27.8 / 7.8 | 5.6 / 1.1 | 1.1 / 0.0 | 1.1 / 0.0 |
| sift_pairs | flag_drop_color | 23.3 / 22.8 | 15.6 / 0.0 | 2.2 / 0.0 | 2.2 / 0.0 |
| sift_pairs | flag_drop_shape | 28.9 / 17.2 | 12.2 / 3.3 | 2.2 / 0.0 | 2.2 / 0.0 |

## Cautions

1. 3 seeds only. No significance is claimed.
2. `sift_pairs` seed 103 collapsed towards "no": it answers "yes" to 27 of 390 `compare_cs` questions (90 are "yes"), with raw B1_near 15.0, raw B2 100 and joint 11.4. Seeds 101 and 102 have joint 46.9 and 49.6, so this seed pulls the arm's mean down (35.9).
3. `matched_random` has the highest joint score (51.3), and 300 of the 390 relevant `compare_cs` edits have the answer "yes", so a lean towards "yes" raises the joint score.
4. Condition (2) passed on `AUC_tie` only (84.5 against 79.7 + 3.0). The recalibrated B1_near/B2 mean did not reach +5 (72.9 against 71.0).
5. Condition (3) failed by 0.2 points on `compare_cc`: `sift_pairs` 55.0 against `group_balanced` 57.2 - 2.
6. Gains on B2 come with losses on B1_near. Raw means over seeds against `matched_random` (B1_near 94.4, B2 30.8): `group_balanced` 70.6 / 71.7, `matched_unpaired` 67.8 / 82.2, `sift_pairs` 61.1 / 76.9.

Conditions (1) and (3) are false, so Stage 12C is not built. Stage 12D is not started.
