# Stage 12A: frozen five-case diagnostic

**TEST STUDY (Stage 12A)**

Known limitation: the distractor design limits c2 to 2 or 3 in B3 and to 1 to 3 in B4.

Decision: H1, H2, H3 or H5 on at least one model: Stage 12B runs.

Decision under the original H2/H3 rule (reported beside, decides nothing): H1, H2, H3 or H5 on at least one model: Stage 12B runs.

## smolvlm2

Outcome **H5**. 

Original rule (before the 2026-12-30 amendment): H2.  Calibrated `w_same` balanced accuracy 50.8% (the `w_same` clauses of H2 and H3 count from 70%).

Calibration (dev): w_more λ=1.0, τ=0.5; w_fewer λ=0.0, τ=0.0; w_scope λ=0.0, τ=-1.05; w_same λ=0.0, τ=-1.6; w_order λ=0.5, τ=-0.25

| Wording | Mode | B1_gt | B2_eq | B3_lt | B4_lt0 | B5_zero | B2 k=1 | k=2 | k=3 | worst |
|---|---|---|---|---|---|---|---|---|---|---|
| w_more | raw | 71.0 | 70.0 | 98.0 | 100.0 | 98.0 | 73.5 | 60.6 | 75.8 | 70.0 |
| w_more | cal | 92.0 | 49.0 | 87.0 | 97.0 | 90.0 | 61.8 | 33.3 | 51.5 | 49.0 |
| w_more | blind | 0.0 | 100.0 | 100.0 | 100.0 | 100.0 | | | | |
| w_fewer | raw | 91.0 | 46.0 | 82.0 | 86.0 | 37.0 | 50.0 | 51.5 | 36.4 | 37.0 |
| w_fewer | cal | 91.0 | 46.0 | 82.0 | 86.0 | 37.0 | 50.0 | 51.5 | 36.4 | 37.0 |
| w_fewer | blind | 65.0 | 71.0 | 36.0 | 38.0 | 55.0 | | | | |
| w_scope | raw | 11.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 11.0 |
| w_scope | cal | 86.0 | 48.0 | 87.0 | 97.0 | 95.0 | 61.8 | 36.4 | 45.5 | 48.0 |
| w_scope | blind | 0.0 | 100.0 | 100.0 | 100.0 | 100.0 | | | | |
| w_same | raw | 99.0 | 1.0 | 100.0 | 100.0 | 0.0 | 0.0 | 3.0 | 0.0 | 0.0 |
| w_same | cal | 0.0 | 94.0 | 38.0 | 45.0 | 54.0 | 82.4 | 100.0 | 100.0 | 0.0 |
| w_same | blind | 100.0 | 0.0 | 100.0 | 100.0 | 0.0 | | | | |
| w_order | raw | 56.0 | 84.0 | 98.0 | 94.0 | 56.0 | 73.5 | 81.8 | 97.0 | 56.0 |
| w_order | cal | 88.0 | 57.0 | 81.0 | 84.0 | 11.0 | 52.9 | 42.4 | 75.8 | 11.0 |
| w_order | blind | 0.0 | 100.0 | 100.0 | 100.0 | 100.0 | | | | |

| w_more | Joint | Invariant flip | Covariant flip | Unconditional covariant | AUC_tie | AUC_lt |
|---|---|---|---|---|---|---|
| raw | 34.0 (n=500) | 7.6 (n=500) | 42.1 (n=437) | 36.8 (n=500) | 73.9 | 95.6 |
| cal | 42.4 (n=500) | 8.0 (n=500) | 55.7 (n=415) | 46.2 (n=500) | 70.9 | 95.2 |

Attribution (calibrated decides; raw beside):

| Rule | p (Holm), calibrated | Supported | p (Holm), raw | Supported raw |
|---|---|---|---|---|
| ties_mean_yes | 1.18e-09 | True | 1.28e-07 | True |
| more_or_equal | 0.16 | False | 0.995 | False |
| existence | 0.16 | False | 0.995 | False |
| drop_color | 0.00123 | True | 0.193 | False |
| drop_shape | 0.000375 | True | 0.193 | False |

drop_color: skipped strata (case:objects): B1_gt:3 (no flagged), B1_gt:4 (no flagged), B1_gt:5 (no flagged), B1_gt:6 (no flagged), B1_gt:7 (no flagged), B1_gt:8 (no flagged), B3_lt:3 (no flagged), B3_lt:4 (no flagged), B4_lt0:3 (no error variation), B4_lt0:5 (no error variation), B4_lt0:7 (no error variation), B4_lt0:8 (no error variation), B5_zero:3 (no error variation), B5_zero:4 (no error variation)

drop_shape: skipped strata (case:objects): B1_gt:3 (no flagged), B1_gt:4 (no flagged), B1_gt:5 (no flagged), B1_gt:6 (no flagged), B1_gt:7 (no flagged), B1_gt:8 (no flagged), B3_lt:3 (no error variation), B3_lt:4 (no error variation), B4_lt0:3 (no error variation), B4_lt0:5 (no error variation), B4_lt0:7 (no error variation), B4_lt0:8 (no error variation), B5_zero:3 (no error variation), B5_zero:4 (no error variation)

Counts (accuracy, %):

| Scoring | B1_gt c1 / c2 | B2_eq c1 / c2 | B3_lt c1 / c2 | B4_lt0 c1 / c2 | B5_zero c1 / c2 | k1 c1 / c2 | k2 c1 / c2 | k3 c1 / c2 | Self-consistency (calibrated) |
|---|---|---|---|---|---|---|---|---|---|
| after the space (decides) | 45.0 / 63.0 | 68.0 / 37.0 | 81.0 / 17.0 | 86.0 / 64.0 | 84.0 / 99.0 | 73.5 / 79.4 | 57.6 / 12.1 | 72.7 / 18.2 | 79.8 |
| bare digit (secondary) | 22.0 / 38.0 | 45.0 / 21.0 | 78.0 / 15.0 | 84.0 / 32.0 | 85.0 / 99.0 | 64.7 / 26.5 | 57.6 / 15.2 | 12.1 / 21.2 | 75.0 |

count_then_answer (n=200): accuracy 37.0; unparseable 6, of which cut off 0.

## qwen

Outcome **H5**. 

Original rule (before the 2026-12-30 amendment): H5.  Calibrated `w_same` balanced accuracy 60.3% (the `w_same` clauses of H2 and H3 count from 70%).

Calibration (dev): w_more λ=0.0, τ=0.0; w_fewer λ=0.0, τ=0.5; w_scope λ=0.0, τ=-0.2; w_same λ=1.0, τ=-0.25; w_order λ=0.5, τ=0.3

| Wording | Mode | B1_gt | B2_eq | B3_lt | B4_lt0 | B5_zero | B2 k=1 | k=2 | k=3 | worst |
|---|---|---|---|---|---|---|---|---|---|---|
| w_more | raw | 85.0 | 62.0 | 90.0 | 95.0 | 85.0 | 79.4 | 48.5 | 57.6 | 62.0 |
| w_more | cal | 85.0 | 62.0 | 90.0 | 95.0 | 85.0 | 79.4 | 48.5 | 57.6 | 62.0 |
| w_more | blind | 0.0 | 100.0 | 100.0 | 100.0 | 100.0 | | | | |
| w_fewer | raw | 97.0 | 74.0 | 77.0 | 84.0 | 52.0 | 55.9 | 81.8 | 84.8 | 52.0 |
| w_fewer | cal | 99.0 | 83.0 | 70.0 | 75.0 | 73.0 | 64.7 | 93.9 | 90.9 | 70.0 |
| w_fewer | blind | 5.0 | 11.0 | 93.0 | 93.0 | 6.0 | | | | |
| w_scope | raw | 81.0 | 74.0 | 93.0 | 96.0 | 86.0 | 88.2 | 63.6 | 69.7 | 74.0 |
| w_scope | cal | 85.0 | 66.0 | 91.0 | 95.0 | 85.0 | 82.4 | 54.5 | 60.6 | 66.0 |
| w_scope | blind | 0.0 | 100.0 | 100.0 | 100.0 | 100.0 | | | | |
| w_same | raw | 100.0 | 1.0 | 100.0 | 95.0 | 25.0 | 2.9 | 0.0 | 0.0 | 1.0 |
| w_same | cal | 97.0 | 12.0 | 88.0 | 75.0 | 56.0 | 29.4 | 3.0 | 3.0 | 12.0 |
| w_same | blind | 100.0 | 0.0 | 100.0 | 100.0 | 0.0 | | | | |
| w_order | raw | 72.0 | 77.0 | 93.0 | 95.0 | 83.0 | 82.4 | 60.6 | 87.9 | 72.0 |
| w_order | cal | 71.0 | 80.0 | 94.0 | 95.0 | 85.0 | 82.4 | 66.7 | 90.9 | 71.0 |
| w_order | blind | 0.0 | 100.0 | 100.0 | 100.0 | 100.0 | | | | |

| w_more | Joint | Invariant flip | Covariant flip | Unconditional covariant | AUC_tie | AUC_lt |
|---|---|---|---|---|---|---|
| raw | 55.0 (n=500) | 8.2 (n=500) | 69.5 (n=417) | 58.0 (n=500) | 81.0 | 95.4 |
| cal | 55.0 (n=500) | 8.2 (n=500) | 69.5 (n=417) | 58.0 (n=500) | 81.0 | 95.4 |

Attribution (calibrated decides; raw beside):

| Rule | p (Holm), calibrated | Supported | p (Holm), raw | Supported raw |
|---|---|---|---|---|
| ties_mean_yes | 0.00147 | True | 0.00147 | True |
| more_or_equal | 0.0952 | False | 0.0952 | False |
| existence | 1 | False | 1 | False |
| drop_color | 1 | False | 1 | False |
| drop_shape | 3.21e-05 | True | 3.21e-05 | True |

drop_color: skipped strata (case:objects): B1_gt:3 (no flagged), B1_gt:4 (no flagged), B1_gt:5 (no flagged), B1_gt:6 (no flagged), B1_gt:7 (no flagged), B1_gt:8 (no flagged), B3_lt:3 (no flagged), B3_lt:4 (no flagged), B4_lt0:3 (no error variation), B4_lt0:4 (no error variation), B4_lt0:7 (no error variation)

drop_shape: skipped strata (case:objects): B1_gt:3 (no flagged), B1_gt:4 (no flagged), B1_gt:5 (no flagged), B1_gt:6 (no flagged), B1_gt:7 (no flagged), B1_gt:8 (no flagged), B3_lt:3 (no error variation), B3_lt:4 (no error variation), B4_lt0:3 (no error variation), B4_lt0:4 (no error variation), B4_lt0:7 (no error variation)

Counts (accuracy, %):

| Scoring | B1_gt c1 / c2 | B2_eq c1 / c2 | B3_lt c1 / c2 | B4_lt0 c1 / c2 | B5_zero c1 / c2 | k1 c1 / c2 | k2 c1 / c2 | k3 c1 / c2 | Self-consistency (calibrated) |
|---|---|---|---|---|---|---|---|---|---|
| digit (decides) | 66.0 / 81.0 | 83.0 / 70.0 | 99.0 / 57.0 | 81.0 / 81.0 | 76.0 / 90.0 | 91.2 / 82.4 | 90.9 / 60.6 | 66.7 / 66.7 | 87.2 |

count_then_answer (n=200): accuracy 56.5; unparseable 9, of which cut off 8.

## Pass rules

Headroom: True ({'smolvlm2': True, 'qwen': True}).

Calibration helps, smolvlm2: True (by joint True, by worst case False, invariant flip change +0.4).
Calibration helps, qwen: False (by joint False, by worst case False, invariant flip change +0.0).

## Cautions (added by hand, 2026-12-30; not produced by the analysis script)

1. **SmolVLM2's calibration gain has a cost.** Joint score rises from 34.0 to 42.4, but B2 (tie) accuracy falls from 70 to 49. "Calibration helps" passes on the joint score only.
2. **Accuracy does not fall steadily with k.** Raw `w_more` on B2 at k = 1 / 2 / 3: SmolVLM2 73.5 / 60.6 / 75.8, Qwen 79.4 / 48.5 / 57.6. Do not read these as a counting-limit curve.
3. **Most SmolVLM2 `count_then_answer` outputs give no counts** (171 of 200 give neither; many are just "Yes."), so its accuracy there (37.0) says little about counting then comparing. Qwen gives neither count on 79 of 200, and 8 of its 9 unparseable outputs were cut off at 96 tokens.
4. **Order limitation, both models:** swapping the order changes the raw answer on at least 15% of scenes in B1, B2 and B5.
5. **Scope limitation, both models:** the scoped wording moves raw B2 accuracy by at least 10 points (SmolVLM2 +30, Qwen +12). Calibrated, the shift is -1 and +4.
