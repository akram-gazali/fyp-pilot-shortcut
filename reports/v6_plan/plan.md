# PROTOCOL v6 / 6.1 / 6.2: planning numbers

**PROTOCOL v6 - planning numbers only; nothing run, no test scene scored (DEV / PILOT ONLY data used for planning)**

Selections for seeds 21-44 (CPU, nothing scored): realised d=1 % of the 400 examples, mean over seeds: {'sift_d030': 18.0, 'loss_hard_mining': 23.38, 'matched_random': 5.9}; two sift_d030 sets of different seeds share 0.051 of their examples on average; no supply shortfall.

Test scenes `test_ext2`: 2000 scenes, 9936 questions per run, 1703 trained-template conflict items (count_cs 1230, exists_cs 473), 982 compare_cx conflict items.

Power: normal approximation, SE = sqrt(paired_seed_sd^2/k + psi/n_items) (points) for k seeds, psi (share of conflict items on which the two arms disagree) 0.03 and 0.06, both ASSUMED. Only the seed part shrinks with k: every seed is scored on the same items. (The dev sd already contains some item noise, so this counts part of it twice: conservative.) `success` = P(estimate >= max(1.0, t975 x SE)) x P(both guards pass), guards at their dev-observed differences; `pessimistic` uses guards with true difference 0 and the upper-95 sd; guards taken as independent of the primary (ASSUMED). `meaningful` = P(CI lower bound >= 2.0) x P(guards, dev). At a true gain equal to the margin, `success` is at most 0.5. Each cell: **16 seeds -> 24 seeds**.

| true gain | planning sd | psi | SE | MDD | success | success, pessimistic guards | meaningful |
|---|---|---|---|---|---|---|---|
| 1.0 | 1.108 | 0.03 | 0.503 -> 0.477 | 1.507 -> 1.396 | 0.443 -> 0.5 | 0.39 -> 0.463 | 0.0 -> 0.0 |
| 1.0 | 1.108 | 0.06 | 0.655 -> 0.635 | 1.963 -> 1.859 | 0.273 -> 0.31 | 0.24 -> 0.287 | 0.0 -> 0.0 |
| 1.0 | 3.185 | 0.03 | 0.9 -> 0.774 | 2.698 -> 2.265 | 0.154 -> 0.219 | 0.135 -> 0.202 | 0.001 -> 0.0 |
| 1.0 | 3.185 | 0.06 | 0.993 -> 0.88 | 2.976 -> 2.577 | 0.13 -> 0.175 | 0.115 -> 0.162 | 0.001 -> 0.001 |
| 1.5 | 1.108 | 0.03 | 0.503 -> 0.477 | 1.507 -> 1.396 | 0.803 -> 0.853 | 0.707 -> 0.789 | 0.001 -> 0.001 |
| 1.5 | 1.108 | 0.06 | 0.655 -> 0.635 | 1.963 -> 1.859 | 0.563 -> 0.615 | 0.496 -> 0.569 | 0.002 -> 0.002 |
| 1.5 | 3.185 | 0.03 | 0.9 -> 0.774 | 2.698 -> 2.265 | 0.321 -> 0.448 | 0.283 -> 0.414 | 0.004 -> 0.003 |
| 1.5 | 3.185 | 0.06 | 0.993 -> 0.88 | 2.976 -> 2.577 | 0.267 -> 0.358 | 0.235 -> 0.331 | 0.004 -> 0.004 |
| 2.0 | 1.108 | 0.03 | 0.503 -> 0.477 | 1.507 -> 1.396 | 0.968 -> 0.982 | 0.851 -> 0.908 | 0.017 -> 0.019 |
| 2.0 | 1.108 | 0.06 | 0.655 -> 0.635 | 1.963 -> 1.859 | 0.822 -> 0.86 | 0.723 -> 0.795 | 0.017 -> 0.019 |
| 2.0 | 3.185 | 0.03 | 0.9 -> 0.774 | 2.698 -> 2.265 | 0.536 -> 0.697 | 0.472 -> 0.645 | 0.017 -> 0.019 |
| 2.0 | 3.185 | 0.06 | 0.993 -> 0.88 | 2.976 -> 2.577 | 0.453 -> 0.58 | 0.399 -> 0.537 | 0.017 -> 0.019 |
| 2.43 | 1.108 | 0.03 | 0.503 -> 0.477 | 1.507 -> 1.396 | 0.997 -> 0.999 | 0.877 -> 0.924 | 0.101 -> 0.122 |
| 2.43 | 1.108 | 0.06 | 0.655 -> 0.635 | 1.963 -> 1.859 | 0.943 -> 0.961 | 0.83 -> 0.888 | 0.07 -> 0.082 |
| 2.43 | 3.185 | 0.03 | 0.9 -> 0.774 | 2.698 -> 2.265 | 0.715 -> 0.858 | 0.629 -> 0.794 | 0.049 -> 0.065 |
| 2.43 | 3.185 | 0.06 | 0.993 -> 0.88 | 2.976 -> 2.577 | 0.624 -> 0.755 | 0.549 -> 0.699 | 0.045 -> 0.057 |

Guards (Stage 8, sift_d030 minus loss_hard_mining, 5 dev seeds), 24 seeds: `{'seen plain accuracy': {'limit': 2.0, 'dev_mean': 1.878, 'dev_sd': 0.507, 'upper_sd': 1.458, 'p_pass_dev': 1.0, 'p_pass_pessimistic': 1.0}, 'trained non-conflict accuracy': {'limit': 1.0, 'dev_mean': 3.416, 'dev_sd': 1.186, 'upper_sd': 3.41, 'p_pass_dev': 1.0, 'p_pass_pessimistic': 0.925}}`. P(both pass): dev 1.0, pessimistic 0.925 (16 seeds: 1.0, 0.88).
Planning sd 1.108 is the Stage 8 point paired sd (df 4); 3.185 its upper-95 bound.

## GPU estimate

Measured (Stage 7): 121.5 s training, 0.0887 s per eval item, 0.28 h per run of 9936 items. ASSUMED: 0.25 h setup per session.

| session | seeds | training runs | frozen run | measured part h | assumed setup h | total h |
|---|---|---|---|---|---|---|
| 1 | 21-26 | 18 | yes | 5.29 | 0.25 | 5.54 |
| 2 | 27-32 | 18 |  | 5.05 | 0.25 | 5.3 |
| 3 | 33-38 | 18 |  | 5.05 | 0.25 | 5.3 |
| 4 | 39-44 | 18 |  | 5.05 | 0.25 | 5.3 |

Total: 21.44 h.
