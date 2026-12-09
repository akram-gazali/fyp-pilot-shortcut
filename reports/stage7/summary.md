# TEST STUDY (PROTOCOL v4.1/4.2): held-out conflict accuracy on compare_cs, sa_d030 vs matched_random

**TEST STUDY - PROTOCOL v4.1/4.2 - RESULTS (read with the success rule in PROTOCOL.md)**

1 epoch, lr 5e-05, batch 4; seeds [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]; baseline matched_random. Accuracy points.

| metric | arm | per seed | mean (sd) | minus baseline [95% CI] | signs +/0/- |
|---|---|---|---|---|---|
| held-out conflict accuracy (PRIMARY) | matched_random | [93.29, 93.06, 96.99, 96.3, 94.68, 94.91, 95.14, 97.69, 96.06, 91.9, 93.98, 95.6, 95.6, 94.21, 94.68, 97.92] | 95.126 (1.657) | | |
| held-out conflict accuracy (PRIMARY) | sa_d030 | [96.3, 97.92, 97.92, 97.92, 96.99, 95.6, 96.76, 95.83, 96.06, 96.53, 91.44, 95.37, 94.68, 96.99, 96.53, 97.22] | 96.254 (1.588) | 1.128 [-0.007, 2.264] | 10/1/5 |
| joint score, held-out (paired) | matched_random | [61.81, 72.36, 69.06, 73.94, 69.06, 65.4, 59.94, 71.57, 62.6, 77.24, 65.61, 68.92, 70.64, 73.08, 75.38, 80.98] | 69.849 (5.782) | | |
| joint score, held-out (paired) | sa_d030 | [69.78, 82.2, 72.22, 74.37, 72.15, 66.98, 64.39, 64.25, 69.63, 81.19, 55.49, 67.34, 68.13, 75.59, 70.21, 79.83] | 70.859 (6.898) | 1.01 [-1.909, 3.929] | 10/0/6 |
| conflict accuracy, count and exists (frozen shortcuts) | matched_random | [95.86, 92.46, 92.12, 94.38, 91.09, 92.97, 88.03, 94.33, 90.36, 87.63, 93.19, 95.24, 93.82, 89.22, 90.47, 93.14] | 92.144 (2.474) | | |
| conflict accuracy, count and exists (frozen shortcuts) | sa_d030 | [94.67, 92.8, 95.63, 95.75, 94.44, 93.65, 90.64, 95.41, 95.18, 94.9, 93.65, 91.95, 94.38, 94.16, 95.75, 92.85] | 94.113 (1.462) | 1.969 [0.505, 3.432] | 13/0/3 |
| plain accuracy, all held-out questions | matched_random | [98.5, 98.3, 98.8, 98.75, 98.3, 98.8, 98.85, 99.2, 98.95, 97.9, 98.6, 99.0, 98.65, 98.4, 98.6, 97.8] | 98.588 (0.38) | | |
| plain accuracy, all held-out questions | sa_d030 | [99.1, 99.5, 99.4, 99.4, 98.95, 98.85, 99.0, 99.0, 99.05, 98.95, 98.05, 98.85, 98.75, 98.9, 99.05, 98.0] | 98.925 (0.41) | 0.338 [0.092, 0.583] | 13/0/3 |
| plain accuracy, seen templates (guard) | matched_random | [98.0, 96.88, 96.63, 97.32, 96.1, 96.93, 95.27, 97.28, 96.05, 95.83, 97.13, 97.98, 97.52, 94.9, 96.57, 96.52] | 96.682 (0.889) | | |
| plain accuracy, seen templates (guard) | sa_d030 | [97.73, 96.62, 97.97, 97.87, 97.3, 96.73, 96.47, 97.77, 97.27, 97.8, 97.23, 96.02, 97.5, 97.18, 97.53, 96.83] | 97.239 (0.567) | 0.557 [0.009, 1.105] | 11/0/5 |
| held-out non-conflict items, intended yes | matched_random | [100.0, 99.58, 98.96, 99.37, 99.16, 100.0, 100.0, 99.58, 99.9, 99.27, 100.0, 100.0, 99.27, 99.48, 99.48, 96.34] | 99.399 (0.886) | | |
| held-out non-conflict items, intended yes | sa_d030 | [100.0, 99.9, 99.69, 99.79, 99.27, 99.79, 99.58, 100.0, 99.9, 99.37, 100.0, 99.9, 100.0, 99.27, 99.69, 97.07] | 99.576 (0.715) | 0.177 [-0.012, 0.366] | 9/3/4 |
| held-out non-conflict items, intended no | matched_random | [99.84, 100.0, 99.84, 99.51, 99.51, 99.67, 99.67, 99.67, 99.51, 100.0, 99.67, 99.84, 99.84, 99.67, 100.0, 100.0] | 99.765 (0.18) | | |
| held-out non-conflict items, intended no | sa_d030 | [99.67, 100.0, 100.0, 99.84, 99.84, 99.67, 99.67, 99.67, 99.84, 100.0, 99.67, 99.67, 99.67, 99.67, 99.84, 100.0] | 99.795 (0.142) | 0.03 [-0.062, 0.122] | 4/8/4 |

## Paired detectable difference for the primary
MDD in points (80% power, alpha 0.05); items and test scenes for a 3-point margin. `paired` uses the sd of same-seed differences; `upper95` its upper 95% bound.

| arm | sd paired [95%] | psi | n | k | MDD paired | MDD paired upper95 |
|---|---|---|---|---|---|---|
| sa_d030 | 2.131 [1.574, 3.299] | 0.0243 | realised_conflict_n=432 | 5 | None | None |
| sa_d030 | 2.131 [1.574, 3.299] | 0.0243 | realised_conflict_n=432 | 8 | None | None |
| sa_d030 | 2.131 [1.574, 3.299] | 0.0243 | test_n=432 | 5 | None | None |
| sa_d030 | 2.131 [1.574, 3.299] | 0.0243 | test_n=432 | 8 | None | None |

| arm | k | conflict items (test scenes), paired sd | paired sd upper95 |
|---|---|---|---|
| sa_d030 | 5 | 1222 (5658) | not reachable |
| sa_d030 | 8 | 503 (2329) | not reachable |

## Success rule (PROTOCOL v4, unchanged in v4.1)
| arm | mean >= 3 | interval excludes 0 | seen guard | non-conflict yes guard | SUCCESS |
|---|---|---|---|---|---|
| sa_d030 | False | False | True | True | **False** |

Realised conflict items on the test: 432.

Frozen model on this evaluation: `{'primary_heldout_conflict': 95.83, 'joint_heldout': 61.38, 'conflict_overall': 89.28, 'plain_heldout': 95.15, 'plain_seen': 93.98, 'non_conflict_yes': 92.06, 'non_conflict_no': 99.51}`

## Training
| arm | d=1 % per seed | final loss per seed |
|---|---|---|
| matched_random | [7.19, 6.88, 4.38, 5.94, 6.88, 5.0, 6.56, 6.56, 7.81, 7.5, 6.56, 9.06, 8.12, 7.81, 9.38, 5.62] | [0.0357, 0.0099, 0.0051, 0.0045, 0.0225, 0.0165, 0.0458, 0.0115, 0.008, 0.0054, 0.0192, 0.0236, 0.0045, 0.0086, 0.0598, 0.0487] |
| sa_d030 | [22.5, 22.5, 22.5, 22.5, 22.5, 22.5, 22.5, 22.5, 22.5, 22.5, 22.5, 22.5, 22.5, 22.5, 22.5, 22.5] | [0.0105, 0.0102, 0.0429, 0.0708, 0.0357, 0.0133, 0.0336, 0.0019, 0.0105, 0.0076, 0.0628, 0.0214, 0.0062, 0.0041, 0.1305, 0.0536] |

## Descriptive: AUC of yes vs no margin
| arm | relevant edits | originals |
|---|---|---|
| matched_random | [0.97191, 0.98905, 0.89633, 0.97569, 0.93547, 0.95879, 0.97188, 0.94891, 0.94841, 0.97679, 0.96367, 0.97861, 0.95431, 0.98179, 0.99029, 0.95818] | [0.9997335072549144, 0.9993387773994115, 0.9991674606347136, 0.9995752145717431, 0.9990452346388472, 0.9994710219195292, 0.9997184794685373, 0.9995511701135399, 0.9994219311506977, 0.9985112472962507, 0.9995531738183902, 0.999731503550064, 0.999297701449981, 0.9994209292982725, 0.9994579978380025, 0.9987747344840611] |
| sa_d030 | [0.9719, 0.99327, 0.95214, 0.9632, 0.95181, 0.96333, 0.89729, 0.96732, 0.98617, 0.97911, 0.95657, 0.97103, 0.9843, 0.96279, 0.95667, 0.96064] | [0.9997575517131175, 0.9999198518059893, 0.9996974405676096, 0.9997575517131175, 0.9995151034262351, 0.9996393331269517, 0.9991965143550424, 0.9995752145717431, 0.9999048240196122, 0.9993808552012672, 0.9994409663467752, 0.9997054553870106, 0.9997395183694652, 0.9997224868782378, 0.9994159200361469, 0.9987717289267857] |

## Caveats
- 16 seeds per arm, 2 arms; conflict items are all intended 'no': a bias toward 'no' would look like a gain (non-conflict yes guard)
- the dose was chosen on dev (Stage 6b) with seeds 0-4; this study uses fresh seeds 5-20, but all seeds draw on one dev pool, so their d=1 examples overlap (see the manifest and PROTOCOL v4.2)
- the dev check (Stage 6c) did not meet its own reading rule; this study is the pre-registered test of the transfer
- items on one scene are not independent (one compare_cs question per scene)
