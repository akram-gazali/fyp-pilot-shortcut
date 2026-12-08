# Test study plan (primary: sa_d030 minus matched_random, held-out conflict accuracy on compare_cs)

**DEV / PILOT ONLY - NOT RESULTS (planning numbers from the dev check)**

Paired sd of the primary on dev (5 seeds, 4 df): 7.97 points, 95% interval [4.775, 22.911]; psi 0.1168; test conflict items per scene 0.23870000000000002 (what-if rate on dev-scene compare_cs, ASSUMED to carry to test).

## Paired MDD in points (80% power, alpha 0.05; None = unreachable)

| paired sd | test scenes | conflict items | k=12 | k=16 | k=20 | seeds for MDD 8 |
|---|---|---|---|---|---|---|
| point | 500 | 119 | 10.55 | 10.07 | 9.78 | None |
| point | 1000 | 239 | 8.8 | 8.2 | 7.83 | 18 |
| point | 1500 | 358 | 8.11 | 7.45 | 7.03 | 13 |
| point | 2000 | 477 | 7.73 | 7.04 | 6.59 | 11 |
| upper95 | 500 | 119 | None | None | None | None |
| upper95 | 1000 | 239 | None | None | None | 149 |
| upper95 | 1500 | 358 | None | None | None | 104 |
| upper95 | 2000 | 477 | None | None | None | 90 |

Seed-noise floor (infinitely many test items), points: {"point": {"12": 6.45, "16": 5.58, "20": 4.99}, "upper95": {"12": 18.53, "16": 16.05, "20": 14.35}}

## GPU hours (timings measured on Stage 6c; eval item counts and 0.5 h setup ASSUMED)

| test scenes | hours per run | k=12 3 arms | k=16 3 arms | k=20 3 arms | k=16 2 arms |
|---|---|---|---|---|---|
| 500 | 0.103 | 4.3 | 5.5 | 6.8 | 3.9 |
| 1000 | 0.171 | 6.8 | 8.9 | 10.9 | 6.1 |
| 1500 | 0.238 | 9.3 | 12.2 | 15.0 | 8.4 |
| 2000 | 0.306 | 11.8 | 15.5 | 19.2 | 10.6 |

## PROTOCOL v4.1 (2000 test scenes, matched_random and sa_d030, k = 16)

Conflict items 477 (ASSUMED from the dev rate). Paired MDD: point sd 7.04, upper95 sd None, lower95 sd 5.47 points.
Power at a true effect of 7.8 points: {'point': 0.875, 'lower95': 0.981, 'upper95': 0.26}.
GPU hours: 0.306 per run (11352 eval items per run, ASSUMED); session 1 (seeds 5-12, frozen model) 6.2 h, session 2 (seeds 13-20) 5.9 h, total 12.1 h, each including 1.0 h CPU preparation (ASSUMED).
