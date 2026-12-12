# PROTOCOL v6: planning numbers

**PROTOCOL v6 - planning numbers only; nothing run, no test scene scored (DEV / PILOT ONLY data used for planning)**

Selections for seeds 21-36 (CPU, nothing scored): realised d=1 % of the 400 examples, mean over seeds: {'sift_d030': 18.0, 'loss_hard_mining': 23.47, 'matched_random': 6.19}; two sift_d030 sets of different seeds share 0.051 of their examples on average; no supply shortfall.

Test scenes `test_ext2`: 2000 scenes, 9936 questions per run, 1703 trained-template conflict items (count_cs 1230, exists_cs 473), 982 compare_cx conflict items.

Power: normal approximation, SE = sqrt(paired_seed_sd^2/16 + psi/n_items) (points), psi (share of conflict items on which the two arms disagree) 0.03 and 0.06, both ASSUMED. MDD = (t975(15)+t80(15)) x SE. `power CI` = P(95% interval excludes 0). `power rule` = P(estimate >= max(2.0, t975 x SE)), i.e. both statistical conditions of the success rule (guards not included). With a true difference equal to the margin, `power rule` is at most 0.5.

| planning sd | sd | conflict items | psi | true diff | SE | MDD | power CI | power rule |
|---|---|---|---|---|---|---|---|---|
| Stage 8 point (sift_d030 - loss_hard_mining, df 4) | 1.108 | 1703 | 0.03 | 2.0 | 0.503 | 1.507 | 0.968 | 0.5 |
| Stage 8 point (sift_d030 - loss_hard_mining, df 4) | 1.108 | 1703 | 0.03 | 2.43 | 0.503 | 1.507 | 0.997 | 0.804 |
| Stage 8 point (sift_d030 - loss_hard_mining, df 4) | 1.108 | 1703 | 0.06 | 2.0 | 0.655 | 1.963 | 0.822 | 0.5 |
| Stage 8 point (sift_d030 - loss_hard_mining, df 4) | 1.108 | 1703 | 0.06 | 2.43 | 0.655 | 1.963 | 0.943 | 0.744 |
| Stage 8 upper-95 of that sd | 3.185 | 1703 | 0.03 | 2.0 | 0.9 | 2.698 | 0.536 | 0.5 |
| Stage 8 upper-95 of that sd | 3.185 | 1703 | 0.03 | 2.43 | 0.9 | 2.698 | 0.715 | 0.684 |
| Stage 8 upper-95 of that sd | 3.185 | 1703 | 0.06 | 2.0 | 0.993 | 2.976 | 0.453 | 0.453 |
| Stage 8 upper-95 of that sd | 3.185 | 1703 | 0.06 | 2.43 | 0.993 | 2.976 | 0.624 | 0.624 |

## GPU estimate (Stage 7 timings: 120 s training, 0.0866 s per eval item; 30 s model load per run and 0.25 h setup per session ASSUMED)

| test scenes | eval items per run | h per run | sessions (seeds: runs, hours) | total h |
|---|---|---|---|---|
| 2000 | 9936 | 0.281 | 21-25: 16 runs, 4.53 h; 26-30: 15 runs, 4.46 h; 31-36: 18 runs, 5.3 h | 14.29 |
