# PROTOCOL v6: planning numbers

**PROTOCOL v6 - planning numbers only; nothing run, no test scene scored (DEV / PILOT ONLY data used for planning)**

Selections for seeds 21-36 (CPU, nothing scored): realised d=1 % of the 400 examples, mean over seeds: {'sift_d030': 18.0, 'loss_hard_mining': 23.47, 'matched_random': 6.19}; two sift_d030 sets of different seeds share 0.051 of their examples on average; no supply shortfall.

Test scenes `test_ext2`: 2000 scenes, 9936 questions per run, 1703 trained-template conflict items (count_cs 1230, exists_cs 473), 982 compare_cx conflict items.

Power: normal approximation, SE = sqrt(paired_seed_sd^2/16 + psi/n_items) (points), psi (share of conflict items on which the two arms disagree) 0.03 and 0.06, both ASSUMED. `CI` = P(95% interval excludes 0). `rule` = P(estimate >= max(1.0, t975 x SE)): both statistical conditions. `success` = `rule` x P(both guards pass), once with the dev-observed guard differences and once pessimistic (true guard difference 0, upper-95 sd); guards taken as independent of the primary (ASSUMED). `meaningful` = P(CI lower bound >= 2.0) x P(guards, dev). At a true gain equal to the margin, `rule` is at most 0.5.

| true gain | planning sd | psi | SE | MDD | CI | rule | success (dev guards) | success (pessimistic guards) | meaningful |
|---|---|---|---|---|---|---|---|---|---|
| 1.0 | 1.108 | 0.03 | 0.503 | 1.507 | 0.443 | 0.443 | 0.443 | 0.39 | 0.0 |
| 1.0 | 1.108 | 0.06 | 0.655 | 1.963 | 0.273 | 0.273 | 0.273 | 0.24 | 0.0 |
| 1.0 | 3.185 | 0.03 | 0.9 | 2.698 | 0.154 | 0.154 | 0.154 | 0.135 | 0.001 |
| 1.0 | 3.185 | 0.06 | 0.993 | 2.976 | 0.13 | 0.13 | 0.13 | 0.115 | 0.001 |
| 1.5 | 1.108 | 0.03 | 0.503 | 1.507 | 0.803 | 0.803 | 0.803 | 0.707 | 0.001 |
| 1.5 | 1.108 | 0.06 | 0.655 | 1.963 | 0.563 | 0.563 | 0.563 | 0.496 | 0.002 |
| 1.5 | 3.185 | 0.03 | 0.9 | 2.698 | 0.321 | 0.321 | 0.321 | 0.283 | 0.004 |
| 1.5 | 3.185 | 0.06 | 0.993 | 2.976 | 0.267 | 0.267 | 0.267 | 0.235 | 0.004 |
| 2.0 | 1.108 | 0.03 | 0.503 | 1.507 | 0.968 | 0.968 | 0.968 | 0.851 | 0.017 |
| 2.0 | 1.108 | 0.06 | 0.655 | 1.963 | 0.822 | 0.822 | 0.822 | 0.723 | 0.017 |
| 2.0 | 3.185 | 0.03 | 0.9 | 2.698 | 0.536 | 0.536 | 0.536 | 0.472 | 0.017 |
| 2.0 | 3.185 | 0.06 | 0.993 | 2.976 | 0.453 | 0.453 | 0.453 | 0.399 | 0.017 |
| 2.43 | 1.108 | 0.03 | 0.503 | 1.507 | 0.997 | 0.997 | 0.997 | 0.877 | 0.101 |
| 2.43 | 1.108 | 0.06 | 0.655 | 1.963 | 0.943 | 0.943 | 0.943 | 0.83 | 0.07 |
| 2.43 | 3.185 | 0.03 | 0.9 | 2.698 | 0.715 | 0.715 | 0.715 | 0.629 | 0.049 |
| 2.43 | 3.185 | 0.06 | 0.993 | 2.976 | 0.624 | 0.624 | 0.624 | 0.549 | 0.045 |

Guards (Stage 8, sift_d030 minus loss_hard_mining, 5 dev seeds): `{'seen plain accuracy': {'limit': 2.0, 'dev_mean': 1.878, 'dev_sd': 0.507, 'upper_sd': 1.458, 'p_pass_dev': 1.0, 'p_pass_pessimistic': 1.0}, 'trained non-conflict accuracy': {'limit': 1.0, 'dev_mean': 3.416, 'dev_sd': 1.186, 'upper_sd': 3.41, 'p_pass_dev': 1.0, 'p_pass_pessimistic': 0.88}}`. P(both pass): dev 1.0, pessimistic 0.88.
Planning sd 1.108 is the Stage 8 point paired sd (df 4); 3.185 its upper-95 bound.

## GPU estimate (Stage 7 timings: 120 s training, 0.0866 s per eval item; 30 s model load per run and 0.25 h setup per session ASSUMED)

| test scenes | eval items per run | h per run | sessions (seeds: runs, hours) | total h |
|---|---|---|---|---|
| 2000 | 9936 | 0.281 | 21-25: 16 runs, 4.53 h; 26-30: 15 runs, 4.46 h; 31-36: 18 runs, 5.3 h | 14.29 |
