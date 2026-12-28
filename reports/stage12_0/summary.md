# Stage 12.0: where the Stage 7 relevant edits fail

**DEV / PILOT ONLY - NOT RESULTS (Stage 12.0, post hoc).** EXPLORATORY: used to motivate Stage 12A, never as a result.

Relevant edits of the `compare_cs` test questions. 'Yes' when log p(yes) - log p(no) > 0. Trained = mean (min to max) of the 32 Stage 7 runs. `AUC_tie`: c1 - c2 = 1 against c1 = c2 > 0, 0 to 100, 50 = chance.

Reproduction check: the protocol's 1,038 `test_ext` numbers reproduce exactly.

## 1,038 `test_ext` sets

477 of 1038 relevant edits are `multi` (more than one object changed).

| Edit lands on | n | Frozen | Trained |
|---|---|---|---|
| B1_near | 432 | 77.1 | 98.9 (92.6 to 100.0) |
| B1_far | 2 | 100.0 | 100.0 (100.0 to 100.0) |
| B2_eq | 482 | 58.1 | 46.8 (19.5 to 78.0) |
| B3_lt | 26 | 84.6 | 83.0 (69.2 to 100.0) |
| B4_lt0 | 6 | 100.0 | 99.5 (83.3 to 100.0) |
| B5_zero | 90 | 90.0 | 90.1 (70.0 to 100.0) |

| Tie (k, k) | n | Frozen | Trained | Frozen single (n) | Frozen multi (n) | Trained single | Trained multi |
|---|---|---|---|---|---|---|---|
| (1,1) | 261 | 78.2 | 65.5 (30.6 to 91.2) | 82.9 (140) | 72.7 (121) | 68.8 (35.7 to 92.1) | 61.7 (24.8 to 90.1) |
| (2,2) | 157 | 36.9 | 26.9 (5.1 to 67.5) | 33.3 (30) | 37.8 (127) | 28.5 (3.3 to 66.7) | 26.6 (4.7 to 68.5) |
| (3,3) | 59 | 23.7 | 17.5 (5.1 to 49.1) | 22.2 (9) | 24.0 (50) | 23.3 (11.1 to 44.4) | 16.5 (4.0 to 50.0) |
| (4,4) | 5 | 80.0 | 36.9 (0.0 to 100.0) | 100.0 (3) | 50.0 (2) | 44.8 (0.0 to 100.0) | 25.0 (0.0 to 100.0) |

| Case | Frozen single (n) | Frozen multi (n) | Trained single | Trained multi |
|---|---|---|---|---|
| B1_near | 75.5 (273) | 79.9 (159) | 99.2 (94.1 to 100.0) | 98.5 (89.9 to 100.0) |
| B1_far | - (0) | 100.0 (2) | - | 100.0 (100.0 to 100.0) |
| B2_eq | 72.0 (182) | 49.7 (300) | 59.5 (29.1 to 85.2) | 39.0 (13.7 to 74.3) |
| B3_lt | 90.9 (11) | 80.0 (15) | 85.8 (72.7 to 100.0) | 81.0 (66.7 to 100.0) |
| B4_lt0 | 100.0 (6) | - (0) | 99.5 (83.3 to 100.0) | - |
| B5_zero | 89.9 (89) | 100.0 (1) | 90.0 (69.7 to 100.0) | 100.0 (100.0 to 100.0) |

- `AUC_tie` (432 against 482): frozen 74.3; trained 95.7 (87.7 to 99.2).
- Correlation across the 32 runs between the median tie margin and tie accuracy: -0.983.

## All 1,393 sets

646 of 1393 relevant edits are `multi` (more than one object changed).

| Edit lands on | n | Frozen | Trained |
|---|---|---|---|
| B1_near | 569 | 77.2 | 98.8 (92.4 to 100.0) |
| B1_far | 4 | 100.0 | 100.0 (100.0 to 100.0) |
| B2_eq | 640 | 56.9 | 45.8 (19.7 to 76.4) |
| B3_lt | 32 | 81.2 | 80.2 (62.5 to 96.9) |
| B4_lt0 | 9 | 100.0 | 99.7 (88.9 to 100.0) |
| B5_zero | 139 | 87.0 | 89.3 (69.8 to 100.0) |

| Tie (k, k) | n | Frozen | Trained | Frozen single (n) | Frozen multi (n) | Trained single | Trained multi |
|---|---|---|---|---|---|---|---|
| (1,1) | 339 | 76.4 | 65.0 (30.4 to 90.0) | 81.8 (176) | 70.5 (163) | 69.4 (38.1 to 92.6) | 60.4 (22.1 to 89.0) |
| (2,2) | 213 | 37.6 | 26.6 (5.2 to 63.9) | 31.7 (41) | 39.0 (172) | 23.1 (2.4 to 61.0) | 27.4 (5.2 to 64.5) |
| (3,3) | 83 | 25.3 | 17.0 (4.8 to 53.0) | 30.8 (13) | 24.3 (70) | 20.9 (7.7 to 53.9) | 16.2 (4.3 to 52.9) |
| (4,4) | 5 | 80.0 | 36.9 (0.0 to 100.0) | 100.0 (3) | 50.0 (2) | 44.8 (0.0 to 100.0) | 25.0 (0.0 to 100.0) |

| Case | Frozen single (n) | Frozen multi (n) | Trained single | Trained multi |
|---|---|---|---|---|
| B1_near | 75.3 (356) | 80.3 (213) | 99.1 (93.8 to 100.0) | 98.5 (90.1 to 100.0) |
| B1_far | - (0) | 100.0 (4) | - | 100.0 (100.0 to 100.0) |
| B2_eq | 70.4 (233) | 49.1 (407) | 58.2 (30.0 to 83.3) | 38.7 (13.8 to 72.5) |
| B3_lt | 90.9 (11) | 76.2 (21) | 85.8 (72.7 to 100.0) | 77.2 (57.1 to 95.2) |
| B4_lt0 | 100.0 (9) | - (0) | 99.7 (88.9 to 100.0) | - |
| B5_zero | 87.0 (138) | 100.0 (1) | 89.2 (69.6 to 100.0) | 100.0 (100.0 to 100.0) |

- `AUC_tie` (569 against 640): frozen 73.6; trained 95.4 (87.0 to 99.2).
- Correlation across the 32 runs between the median tie margin and tie accuracy: -0.979.

## Limits
- Post hoc, on edits that models had already been scored on.
- The (4,4) row has 5 sets.
- A case also differs in edit kind, object count and the counts themselves; nothing here controls for that.
