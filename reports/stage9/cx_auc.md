# Stage 9 addendum: bias-free compare_cx

**EXPLORATORY - NOT A CLAIM (Stage 9 addendum)**

72 runs plus the frozen run, commit `917df5d`, fingerprint `29781ae675260af7`. 3936 compare_cx items (1986 intended yes, 1950 intended no; 982 conflict, 1986 non-conflict intended yes). Definitions: PROTOCOL.md, Stage 9 exploratory addendum. AUC x 100: 50 = chance. No pass/fail.

## Per arm (mean (sd) over 24 seeds)

| group | Measure A | Measure B | 'yes' predictions % |
|---|---|---|---|
| sift_d030 | 99.833 (0.119) | 99.687 (0.213) | 55.066 (3.758) |
| loss_hard_mining | 99.952 (0.033) | 99.906 (0.063) | 54.265 (3.594) |
| matched_random | 99.758 (0.117) | 99.551 (0.212) | 55.408 (3.624) |
| frozen (one run) | 98.7521 | 97.6397 | 55.3862 |
| true share of intended yes | | | 50.457 |

## Paired differences (points; 95% t interval, df 23)

| comparison | measure | mean [95% CI] | paired sd | signs +/0/- |
|---|---|---|---|---|
| sift_d030 minus loss_hard_mining | A | -0.119 [-0.165, -0.074] | 0.108 | 1/0/23 |
| sift_d030 minus loss_hard_mining | B | -0.219 [-0.299, -0.139] | 0.19 | 1/0/23 |
| sift_d030 minus matched_random | A | 0.075 [0.031, 0.119] | 0.104 | 20/0/4 |
| sift_d030 minus matched_random | B | 0.136 [0.056, 0.217] | 0.19 | 20/0/4 |

Margin check: items with |yes_minus_no| < 0.001 per run: total 85, largest in one run 7; no disagreement outside the band.

## Per seed

| measure | group | values, seeds 21-44 |
|---|---|---|
| auc_a | sift_d030 | [99.9516, 99.9393, 99.7844, 99.8944, 99.9404, 99.9597, 99.7126, 99.7565, 99.881, 99.8402, 99.8591, 99.9498, 99.8533, 99.9029, 99.564, 99.7362, 99.9516, 99.8922, 99.7906, 99.927, 99.75, 99.5027, 99.8302, 99.8116] |
| auc_a | loss_hard_mining | [99.9892, 99.99, 99.9592, 99.9786, 99.9775, 99.9876, 99.968, 99.958, 99.9803, 99.9781, 99.9361, 99.9314, 99.9058, 99.9262, 99.8803, 99.9373, 99.9691, 99.8936, 99.9543, 99.9843, 99.9581, 99.9248, 99.9738, 99.9041] |
| auc_a | matched_random | [99.8185, 99.8674, 99.777, 99.8458, 99.7972, 99.803, 99.7784, 99.7451, 99.8696, 99.9003, 99.7488, 99.7255, 99.7173, 99.8671, 99.6743, 99.689, 99.8911, 99.5092, 99.7241, 99.9523, 99.6286, 99.4785, 99.745, 99.6327] |
| auc_b | sift_d030 | [99.9056, 99.8822, 99.6111, 99.8011, 99.8818, 99.9201, 99.4763, 99.5436, 99.7692, 99.7052, 99.7296, 99.9005, 99.7143, 99.8111, 99.1771, 99.5078, 99.9062, 99.7883, 99.6017, 99.857, 99.5502, 99.1387, 99.676, 99.642] |
| auc_b | loss_hard_mining | [99.9786, 99.9801, 99.9192, 99.9577, 99.9554, 99.9753, 99.9365, 99.9167, 99.961, 99.9565, 99.8739, 99.8641, 99.82, 99.858, 99.7694, 99.8773, 99.9387, 99.7932, 99.9095, 99.9689, 99.9171, 99.8546, 99.948, 99.8156] |
| auc_b | matched_random | [99.6647, 99.7449, 99.5748, 99.7157, 99.6087, 99.6431, 99.6014, 99.5252, 99.747, 99.8097, 99.539, 99.4856, 99.4837, 99.7387, 99.407, 99.4249, 99.8058, 99.0944, 99.4773, 99.9072, 99.3082, 99.0532, 99.5246, 99.3412] |
| yes_share | sift_d030 | [51.372, 51.9817, 57.622, 51.8547, 55.1067, 51.3974, 56.9868, 53.5315, 54.3445, 54.8018, 56.6819, 51.2449, 52.9472, 53.2774, 54.8272, 56.6311, 51.7785, 57.0122, 54.2175, 51.9309, 58.689, 65.9807, 53.5061, 63.872] |
| yes_share | loss_hard_mining | [50.7368, 50.7876, 53.4045, 52.185, 52.998, 50.7114, 52.1341, 52.5661, 57.0884, 51.1941, 59.0701, 52.998, 56.0722, 57.2917, 54.9543, 57.5965, 52.8709, 53.7348, 52.8709, 51.6514, 54.3699, 56.5549, 51.7276, 66.7937] |
| yes_share | matched_random | [53.0996, 54.7256, 57.6982, 50.8892, 57.1138, 52.998, 55.1829, 52.6677, 54.3953, 50.6098, 55.1067, 52.9217, 56.3008, 54.8018, 52.6931, 57.5711, 53.7093, 63.6433, 53.8618, 51.7785, 57.9776, 64.6596, 54.3953, 61.001] |

## Reading (exploratory)

Every arm and the frozen model rank compare_cx answers almost perfectly (AUC 98.75 frozen, about 99.8 trained), so the lower plain conflict accuracy came from a lean towards 'yes', not a missing skill. compare_cx therefore had no real headroom and cannot test transfer. The reported paired differences (`sift_d030` against each other arm) are under 0.25 points; the largest gap between any two arm means is 0.36 (Measure B, `loss_hard_mining` against `matched_random`). Transfer remains untested.
