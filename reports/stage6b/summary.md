# Stage 6b: noise reduction and d=1 dose sweep

**DEV / PILOT ONLY - NOT RESULTS**

1 epoch(s), lr 5e-05, batch 4; seeds [0, 1, 2, 3, 4]; baseline matched_random. Accuracy points.

| metric | arm | per seed | mean (sd) | minus baseline [95% CI] |
|---|---|---|---|---|
| joint score, held-out (primary analogue) | matched_random | [74.94, 79.47, 79.24, 81.15, 85.68] | 80.096 (3.873) |  |
| joint score, held-out (primary analogue) | sa_d030 | [76.37, 77.33, 74.7, 82.82, 85.92] | 79.428 (4.737) | -0.668 [-3.944, 2.608] |
| joint score, held-out (primary analogue) | sa_d050 | [74.46, 78.28, 74.22, 81.62, 84.49] | 78.614 (4.479) | -1.482 [-4.079, 1.115] |
| joint score, held-out (primary analogue) | shortcut_aware | [73.03, 76.13, 72.08, 81.15, 88.07] | 78.092 (6.605) | -2.004 [-6.467, 2.459] |
| plain accuracy, held-out | matched_random | [98.4, 98.4, 99.4, 98.4, 97.6] | 98.44 (0.639) |  |
| plain accuracy, held-out | sa_d030 | [98.4, 98.4, 98.4, 98.2, 98.2] | 98.32 (0.11) | -0.12 [-0.835, 0.595] |
| plain accuracy, held-out | sa_d050 | [98.4, 98.4, 98.4, 98.2, 98.2] | 98.32 (0.11) | -0.12 [-0.835, 0.595] |
| plain accuracy, held-out | shortcut_aware | [98.6, 98.4, 99.2, 97.8, 98.4] | 98.48 (0.502) | 0.04 [-0.603, 0.683] |
| plain accuracy, seen (guard) | matched_random | [96.33, 97.2, 97.53, 96.87, 95.73] | 96.732 (0.714) |  |
| plain accuracy, seen (guard) | sa_d030 | [97.47, 96.73, 97.8, 97.8, 97.87] | 97.534 (0.476) | 0.802 [-0.412, 2.016] |
| plain accuracy, seen (guard) | sa_d050 | [97.73, 95.6, 97.8, 98.0, 98.27] | 97.48 (1.072) | 0.748 [-1.168, 2.664] |
| plain accuracy, seen (guard) | shortcut_aware | [97.87, 96.53, 98.07, 98.0, 96.93] | 97.48 (0.703) | 0.748 [-0.333, 1.829] |
| accuracy on conflict items (count, exists) | matched_random | [89.52, 93.57, 94.76, 92.38, 89.29] | 91.904 (2.433) |  |
| accuracy on conflict items (count, exists) | sa_d030 | [94.29, 92.38, 95.0, 94.05, 94.76] | 94.096 (1.03) | 2.192 [-1.369, 5.753] |
| accuracy on conflict items (count, exists) | sa_d050 | [95.24, 92.14, 94.76, 94.52, 95.48] | 94.428 (1.334) | 2.524 [-1.677, 6.725] |
| accuracy on conflict items (count, exists) | shortcut_aware | [95.71, 93.81, 95.95, 95.48, 92.86] | 94.762 (1.355) | 2.858 [-0.007, 5.723] |
| accuracy on consistent items (count, exists) | matched_random | [99.14, 98.62, 98.45, 98.62, 97.76] | 98.518 (0.497) |  |
| accuracy on consistent items (count, exists) | sa_d030 | [98.97, 98.1, 98.97, 99.14, 98.79] | 98.794 (0.407) | 0.276 [-0.489, 1.041] |
| accuracy on consistent items (count, exists) | sa_d050 | [98.97, 94.83, 98.97, 99.14, 99.14] | 98.21 (1.891) | -0.308 [-2.819, 2.203] |
| accuracy on consistent items (count, exists) | shortcut_aware | [98.62, 96.72, 98.79, 98.62, 98.28] | 98.206 (0.851) | -0.312 [-1.519, 0.895] |

## Seed sd of the joint held-out score
Pooled over arms: 5.028 points, 95% interval [3.745, 7.652] (df 16). Ceiling 2.1: pooled sd above the ceiling: the study uses 8 seeds and reports the effect size with its CI as is (no metric or design change after results).
Stage 6 (3 seeds), for reference: {'points': 4.024, 'df': 4, 'ci95': [2.411, 11.57]}

| arm | sd | 95% interval |
|---|---|---|
| matched_random | 3.873 | [2.32, 11.134] |
| sa_d030 | 4.737 | [2.838, 13.618] |
| sa_d050 | 4.479 | [2.683, 12.876] |
| shortcut_aware | 6.605 | [3.958, 18.989] |

Minimum detectable difference: `{'note': 'joint held-out, n=355 pairs, 80% power, pooled sd point estimate, discordance of shortcut_aware; null = not reachable', 'k=5': None, 'k=8': None}`

## Dose-selection rule (fixed in PROTOCOL.md v3)
| arm | dose | mean joint held-out | seen diff | conflict diff | qualifies |
|---|---|---|---|---|---|
| sa_d030 | 0.3 | 79.428 | 0.802 | 2.192 | True |
| sa_d050 | 0.5 | 78.614 | 0.748 | 2.524 | True |
| shortcut_aware | 1.0 | 78.092 | 0.748 | 2.858 | True |

**dose carried forward: sa_d030**

## Training
| arm | d=1 % (count, exists) per seed | final loss per seed |
|---|---|---|
| matched_random | [6.25, 8.44, 5.62, 7.5, 5.94] | [0.0025, 0.0649, 0.0286, 0.002, 0.0216] |
| sa_d030 | [22.5, 22.5, 22.5, 22.5, 22.5] | [0.0084, 0.0346, 0.019, 0.008, 0.0342] |
| sa_d050 | [37.5, 37.5, 37.5, 37.5, 37.5] | [0.0255, 0.0552, 0.0116, 0.0223, 0.0263] |
| shortcut_aware | [75.0, 75.0, 75.0, 75.0, 75.0] | [0.0182, 0.0157, 0.0206, 0.0134, 0.0183] |

Frozen model on dev (Stage 6 run): `{'joint_heldout': 73.75, 'plain_heldout': 97.6, 'plain_seen': 93.8, 'conflict': 88.57, 'consistent': 97.24}`

## Diagnostics (descriptive, per seed)
| arm | relevant edit, true yes | relevant edit, true no | AUC yes vs no | count conflict, true 3+ (correct/under/over of n) |
|---|---|---|---|---|
| matched_random | ['203/207', '203/207', '205/207', '203/207', '200/207'] | ['121/212', '140/212', '132/212', '147/212', '175/212'] | [0.95341, 0.97848, 0.987, 0.97786, 0.9775] | 54/5/10 of 69, 49/17/3 of 69, 56/5/8 of 69, 51/15/3 of 69, 35/6/28 of 69 |
| sa_d030 | ['205/207', '202/207', '204/207', '203/207', '200/207'] | ['125/212', '132/212', '119/212', '155/212', '171/212'] | [0.97612, 0.9633, 0.97248, 0.98399, 0.97861] | 53/13/3 of 69, 50/6/13 of 69, 57/8/4 of 69, 54/11/4 of 69, 51/10/8 of 69 |
| sa_d050 | ['205/207', '202/207', '204/207', '203/207', '202/207'] | ['117/212', '136/212', '117/212', '150/212', '163/212'] | [0.9679, 0.97702, 0.97343, 0.98531, 0.97886] | 52/13/4 of 69, 39/30/0 of 69, 57/7/5 of 69, 55/7/7 of 69, 55/7/7 of 69 |
| shortcut_aware | ['207/207', '203/207', '206/207', '203/207', '201/207'] | ['109/212', '126/212', '103/212', '151/212', '178/212'] | [0.98014, 0.97689, 0.97636, 0.98212, 0.98037] | 52/16/1 of 69, 47/21/1 of 69, 59/10/0 of 69, 56/9/4 of 69, 44/16/9 of 69 |

## Caveats
- 5 seeds per arm: read intervals, not point estimates
- three dose comparisons without multiplicity correction
- epochs and lr changed together relative to Stage 6
- dev held-out is compare_cc, not the test held-out compare_cs: carry-over is ASSUMED
