# Stage 6 variance study

**DEV / PILOT ONLY - NOT RESULTS**

Arms: A = shortcut_aware, B = matched_random; seeds [0, 1, 2]. All values in accuracy points.

| metric | A per seed | A mean (sd) | B per seed | B mean (sd) | A-B per seed | A-B mean [95% CI] |
|---|---|---|---|---|---|---|
| joint score, held-out (primary analogue) | [78.04, 82.1, 79.24] | 79.793 (2.086) | [71.12, 81.62, 77.57] | 76.77 (5.296) | [6.92, 0.48, 1.67] | 3.023 [-5.49, 11.536] |
| plain accuracy, held-out | [99.8, 98.6, 99.4] | 99.267 (0.611) | [98.2, 98.2, 98.8] | 98.4 (0.346) | [1.6, 0.4, 0.6] | 0.867 [-0.731, 2.464] |
| plain accuracy, seen (guard) | [96.0, 96.53, 97.33] | 96.62 (0.67) | [97.4, 97.8, 97.53] | 97.577 (0.204) | [-1.4, -1.27, -0.2] | -0.957 [-2.593, 0.679] |
| joint score, seen | [87.06, 85.87, 88.16] | 87.03 (1.145) | [87.69, 89.66, 87.77] | 88.373 (1.115) | [-0.63, -3.79, 0.39] | -1.343 [-6.758, 4.071] |
| accuracy on conflict items (count, exists) | [90.95, 90.24, 93.81] | 91.667 (1.89) | [93.81, 94.52, 94.76] | 94.363 (0.494) | [-2.86, -4.28, -0.95] | -2.697 [-6.848, 1.455] |
| accuracy on consistent items (count, exists) | [96.9, 98.45, 98.1] | 97.817 (0.813) | [98.62, 98.97, 98.28] | 98.623 (0.345) | [-1.72, -0.52, -0.18] | -0.807 [-2.817, 1.203] |

Seed sd of the joint held-out score (pooled): 4.024 points, 95% interval [2.411, 11.57] (df 4).
Measured discordance psi: 0.0621.

## Minimum detectable difference (points)
```
{'note': 'joint held-out, k=3 seeds, 80% power; null = not reachable at this size', 'current_test_n=355': {'sigma_point': None, 'sigma_upper95': None}, 'dev_n=419': {'sigma_point': None, 'sigma_upper95': None}}
```
## Test size for a 3-point margin

| seeds | sigma | sd (points) | paired items | test scenes | GPU-h, 4 arms (estimate) |
|---|---|---|---|---|---|
| 3 | point | 4.024 | unreachable | unreachable |  |
| 3 | upper95 | 11.57 | unreachable | unreachable |  |
| 5 | point | 4.024 | unreachable | unreachable |  |
| 5 | upper95 | 11.57 | unreachable | unreachable |  |
| 8 | point | 4.024 | unreachable | unreachable |  |
| 8 | upper95 | 11.57 | unreachable | unreachable |  |

Recommendation (rule fixed before the run): `{'reachable': False, 'note': 'seed noise at its point estimate exceeds the ceiling for every k in (3, 5, 8): no test size gives 80% power for a 3-point margin'}`

Seen guard: mean difference -0.957 points (within 2: True).
Frozen model on dev: `{'joint_heldout': 73.75, 'joint_seen': 77.43, 'plain_heldout': 97.6, 'plain_seen': 93.8, 'conflict': 88.57, 'consistent': 97.24}`

## Caveats
- 3 seeds give a very rough sd; read the interval, not the point estimate
- dev held-out is compare_cc, not the test held-out compare_cs: carry-over of sigma and psi is ASSUMED
- sigma over a fixed item set includes training and selection randomness
