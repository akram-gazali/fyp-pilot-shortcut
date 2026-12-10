# PROTOCOL v6 draft: planning numbers

**PROTOCOL v6 DRAFT - planning numbers only; nothing run, no test scene scored (DEV / PILOT ONLY data used for planning)**

Selections for seeds 21-36 (CPU, nothing scored): realised d=1 % of the 400 examples, mean over seeds: {'sift_d030': 18.0, 'loss_hard_mining': 23.47, 'matched_random': 6.19}; two sift_d030 sets of different seeds share 0.051 of their examples on average; no supply shortfall.

Power: normal approximation, SE = sqrt(paired_seed_sd^2/16 + psi/n_items) (points), psi (share of conflict items on which the two arms disagree) 0.03 and 0.06, both ASSUMED (per-item trained-template results were not saved); n_items = trained-template conflict items (about 0.88 per test scene, Stage 7: 1763 in 2000 scenes). MDD = (t975(15)+t80(15)) x SE; power = P(estimate exceeds the 95% critical value) at the stated true difference.

| planning sd | sd | conflict items | psi | true diff | SE | MDD | power |
|---|---|---|---|---|---|---|---|
| Stage 8 point (sift_d030 - loss_hard_mining, df 4) | 1.108 | 880 | 0.03 | 2.0 | 0.646 | 1.937 | 0.832 |
| Stage 8 point (sift_d030 - loss_hard_mining, df 4) | 1.108 | 880 | 0.03 | 2.43 | 0.646 | 1.937 | 0.948 |
| Stage 8 point (sift_d030 - loss_hard_mining, df 4) | 1.108 | 880 | 0.06 | 2.0 | 0.871 | 2.61 | 0.566 |
| Stage 8 point (sift_d030 - loss_hard_mining, df 4) | 1.108 | 880 | 0.06 | 2.43 | 0.871 | 2.61 | 0.745 |
| Stage 8 point (sift_d030 - loss_hard_mining, df 4) | 1.108 | 1760 | 0.03 | 2.0 | 0.497 | 1.49 | 0.971 |
| Stage 8 point (sift_d030 - loss_hard_mining, df 4) | 1.108 | 1760 | 0.03 | 2.43 | 0.497 | 1.49 | 0.997 |
| Stage 8 point (sift_d030 - loss_hard_mining, df 4) | 1.108 | 1760 | 0.06 | 2.0 | 0.646 | 1.937 | 0.832 |
| Stage 8 point (sift_d030 - loss_hard_mining, df 4) | 1.108 | 1760 | 0.06 | 2.43 | 0.646 | 1.937 | 0.948 |
| Stage 8 upper-95 of that sd | 3.185 | 880 | 0.03 | 2.0 | 0.987 | 2.959 | 0.458 |
| Stage 8 upper-95 of that sd | 3.185 | 880 | 0.03 | 2.43 | 0.987 | 2.959 | 0.629 |
| Stage 8 upper-95 of that sd | 3.185 | 880 | 0.06 | 2.0 | 1.147 | 3.438 | 0.349 |
| Stage 8 upper-95 of that sd | 3.185 | 880 | 0.06 | 2.43 | 1.147 | 3.438 | 0.495 |
| Stage 8 upper-95 of that sd | 3.185 | 1760 | 0.03 | 2.0 | 0.897 | 2.688 | 0.539 |
| Stage 8 upper-95 of that sd | 3.185 | 1760 | 0.03 | 2.43 | 0.897 | 2.688 | 0.718 |
| Stage 8 upper-95 of that sd | 3.185 | 1760 | 0.06 | 2.0 | 0.987 | 2.959 | 0.458 |
| Stage 8 upper-95 of that sd | 3.185 | 1760 | 0.06 | 2.43 | 0.987 | 2.959 | 0.629 |

## GPU estimate (Stage 7 timings: 120 s training, 0.0866 s per eval item; 30 s model load per run and 0.25 h setup per session ASSUMED)

| test scenes | eval items per run | h per run | sessions (seeds: runs, hours) | total h |
|---|---|---|---|---|
| 500 | 2500 | 0.102 | 21-25: 16 runs, 1.85 h; 26-30: 15 runs, 1.78 h; 31-36: 18 runs, 2.08 h | 5.71 |
| 1000 | 5000 | 0.162 | 21-25: 16 runs, 2.75 h; 26-30: 15 runs, 2.68 h; 31-36: 18 runs, 3.17 h | 8.6 |
| 2000 | 10000 | 0.282 | 21-25: 16 runs, 4.55 h; 26-30: 15 runs, 4.48 h; 31-36: 18 runs, 5.33 h | 14.36 |
