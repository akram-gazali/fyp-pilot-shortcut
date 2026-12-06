# Stage 6b follow-up (CPU)

**DEV / PILOT ONLY - NOT RESULTS**

## 1. Minimum detectable difference from the sd of seed-paired differences
MDD in points, 80% power, alpha 0.05, normal approximation. `paired` uses the sd of (arm - matched_random) over seeds; `independent` is the earlier rule (pooled sd of the two arms, doubled variance). psi = item discordance of the two arms.

### joint_heldout

| arm | mean diff | sd paired [95%] | sd independent | seed corr | psi | n | k | MDD paired (point) | MDD paired (upper sd) | MDD independent |
|---|---|---|---|---|---|---|---|---|---|---|
| sa_d030 | -0.668 | 2.639 [1.581, 7.586] | 4.327 | 0.831 | 0.0325 | dev_n=419 | 5 | None | None | None |
| sa_d030 | -0.668 | 2.639 [1.581, 7.586] | 4.327 | 0.831 | 0.0325 | dev_n=419 | 8 | None | None | None |
| sa_d030 | -0.668 | 2.639 [1.581, 7.586] | 4.327 | 0.831 | 0.0325 | test_n=355 | 5 | None | None | None |
| sa_d030 | -0.668 | 2.639 [1.581, 7.586] | 4.327 | 0.831 | 0.0325 | test_n=355 | 8 | None | None | None |
| sa_d050 | -1.482 | 2.092 [1.253, 6.013] | 4.187 | 0.884 | 0.0368 | dev_n=419 | 5 | None | None | None |
| sa_d050 | -1.482 | 2.092 [1.253, 6.013] | 4.187 | 0.884 | 0.0368 | dev_n=419 | 8 | 3.31 | None | None |
| sa_d050 | -1.482 | 2.092 [1.253, 6.013] | 4.187 | 0.884 | 0.0368 | test_n=355 | 5 | None | None | None |
| sa_d050 | -1.482 | 2.092 [1.253, 6.013] | 4.187 | 0.884 | 0.0368 | test_n=355 | 8 | 3.49 | None | None |
| shortcut_aware | -2.004 | 3.595 [2.154, 10.335] | 5.414 | 0.893 | 0.0506 | dev_n=419 | 5 | None | None | None |
| shortcut_aware | -2.004 | 3.595 [2.154, 10.335] | 5.414 | 0.893 | 0.0506 | dev_n=419 | 8 | 4.66 | None | None |
| shortcut_aware | -2.004 | 3.595 [2.154, 10.335] | 5.414 | 0.893 | 0.0506 | test_n=355 | 5 | None | None | None |
| shortcut_aware | -2.004 | 3.595 [2.154, 10.335] | 5.414 | 0.893 | 0.0506 | test_n=355 | 8 | 4.83 | None | None |

### conflict

| arm | mean diff | sd paired [95%] | sd independent | seed corr | psi | n | k | MDD paired (point) | MDD paired (upper sd) | MDD independent |
|---|---|---|---|---|---|---|---|---|---|---|
| sa_d030 | 2.192 | 2.868 [1.719, 8.246] | 1.868 | -0.249 | 0.0705 | dev_n=420 | 5 | 5.06 | None | 4.87 |
| sa_d030 | 2.192 | 2.868 [1.719, 8.246] | 1.868 | -0.249 | 0.0705 | dev_n=420 | 8 | 4.57 | None | 4.43 |
| sa_d030 | 2.192 | 2.868 [1.719, 8.246] | 1.868 | -0.249 | 0.0705 | test_n=449 (ASSUMED) | 5 | 4.98 | None | 4.78 |
| sa_d030 | 2.192 | 2.868 [1.719, 8.246] | 1.868 | -0.249 | 0.0705 | test_n=449 (ASSUMED) | 8 | 4.48 | None | 4.34 |
| sa_d050 | 2.524 | 3.384 [2.027, 9.728] | 1.962 | -0.578 | 0.0719 | dev_n=420 | 5 | 5.55 | None | 5.01 |
| sa_d050 | 2.524 | 3.384 [2.027, 9.728] | 1.962 | -0.578 | 0.0719 | dev_n=420 | 8 | 4.92 | None | 4.54 |
| sa_d050 | 2.524 | 3.384 [2.027, 9.728] | 1.962 | -0.578 | 0.0719 | test_n=449 (ASSUMED) | 5 | 5.48 | None | 4.92 |
| sa_d050 | 2.524 | 3.384 [2.027, 9.728] | 1.962 | -0.578 | 0.0719 | test_n=449 (ASSUMED) | 8 | 4.84 | None | 4.45 |
| shortcut_aware | 2.858 | 2.308 [1.383, 6.634] | 1.969 | 0.368 | 0.0695 | dev_n=420 | 5 | 4.58 | None | 4.97 |
| shortcut_aware | 2.858 | 2.308 [1.383, 6.634] | 1.969 | 0.368 | 0.0695 | dev_n=420 | 8 | 4.23 | None | 4.5 |
| shortcut_aware | 2.858 | 2.308 [1.383, 6.634] | 1.969 | 0.368 | 0.0695 | test_n=449 (ASSUMED) | 5 | 4.49 | None | 4.89 |
| shortcut_aware | 2.858 | 2.308 [1.383, 6.634] | 1.969 | 0.368 | 0.0695 | test_n=449 (ASSUMED) | 8 | 4.13 | None | 4.41 |

### Test size for the 3-point margin (items and scenes; 80% power; point sd / upper 95% sd; None = not reachable)

| metric | arm | k | paired sd: items (scenes) | paired sd upper95: items (scenes) | independent sd: items (scenes) |
|---|---|---|---|---|---|
| joint_heldout | sa_d030 | 5 | not reachable | not reachable | not reachable |
| joint_heldout | sa_d030 | 8 | 1143 (1610) | not reachable | not reachable |
| joint_heldout | sa_d050 | 5 | 1321 (1861) | not reachable | not reachable |
| joint_heldout | sa_d050 | 8 | 598 (843) | not reachable | not reachable |
| joint_heldout | shortcut_aware | 5 | not reachable | not reachable | not reachable |
| joint_heldout | shortcut_aware | 8 | not reachable | not reachable | not reachable |
| conflict | sa_d030 | 5 | not reachable | not reachable | not reachable |
| conflict | sa_d030 | 8 | 5889 (6558) | not reachable | 2538 (2827) |
| conflict | sa_d050 | 5 | not reachable | not reachable | not reachable |
| conflict | sa_d050 | 8 | not reachable | not reachable | 3853 (4291) |
| conflict | shortcut_aware | 5 | 8424 (9381) | not reachable | not reachable |
| conflict | shortcut_aware | 8 | 1427 (1590) | not reachable | 3875 (4316) |

## 2. Per-seed differences against matched random, with sign counts

| metric | arm | seed 0 | 1 | 2 | 3 | 4 | mean | + / 0 / - | sign-test p |
|---|---|---|---|---|---|---|---|---|---|
| joint_heldout | sa_d030 | 1.43 | -2.14 | -4.54 | 1.67 | 0.24 | -0.668 | 3/0/2 | 1.0 |
| joint_heldout | sa_d050 | -0.48 | -1.19 | -5.02 | 0.47 | -1.19 | -1.482 | 1/0/4 | 0.375 |
| joint_heldout | shortcut_aware | -1.91 | -3.34 | -7.16 | 0.0 | 2.39 | -2.004 | 1/1/3 | 0.625 |
| conflict | sa_d030 | 4.77 | -1.19 | 0.24 | 1.67 | 5.47 | 2.192 | 4/0/1 | 0.375 |
| conflict | sa_d050 | 5.72 | -1.43 | 0.0 | 2.14 | 6.19 | 2.524 | 3/1/1 | 0.625 |
| conflict | shortcut_aware | 6.19 | 0.24 | 1.19 | 3.1 | 3.57 | 2.858 | 5/0/0 | 0.0625 |
| conflict_count_cs | sa_d030 | 6.6 | -1.65 | 0.33 | 1.98 | 7.26 | 2.904 | 4/0/1 | 0.375 |
| conflict_count_cs | sa_d050 | 7.92 | -1.98 | 0.0 | 2.64 | 8.25 | 3.366 | 3/1/1 | 0.625 |
| conflict_count_cs | shortcut_aware | 8.58 | 0.33 | 1.65 | 3.96 | 4.62 | 3.828 | 5/0/0 | 0.0625 |
| conflict_exists_cs | sa_d030 | 0.0 | 0.0 | 0.0 | 0.85 | 0.85 | 0.34 | 2/3/0 | 0.5 |
| conflict_exists_cs | sa_d050 | 0.0 | 0.0 | 0.0 | 0.85 | 0.85 | 0.34 | 2/3/0 | 0.5 |
| conflict_exists_cs | shortcut_aware | 0.0 | 0.0 | 0.0 | 0.85 | 0.85 | 0.34 | 2/3/0 | 0.5 |
| consistent | sa_d030 | -0.17 | -0.52 | 0.52 | 0.52 | 1.03 | 0.276 | 3/0/2 | 1.0 |
| consistent | sa_d050 | -0.17 | -3.79 | 0.52 | 0.52 | 1.38 | -0.308 | 3/0/2 | 1.0 |
| consistent | shortcut_aware | -0.52 | -1.9 | 0.34 | 0.0 | 0.52 | -0.312 | 2/1/2 | 1.0 |

## 3. Which count shortcuts touch the held-out templates

Frozen shortcuts (`configs/shortcuts.yaml`): count_ignore_color and count_ignore_shape (count_cs), exists_ignore_color (exists_cs). They are attached by template name; a shortcut removes a filter from a colour+shape program.

| template | signature | count terms | terms with colour and shape | contains the count_cs program |
|---|---|---|---|---|
| count_cs | `count(fc(fs(S)))` | 1 | 1 | True |
| exists_cs | `exists(fc(fs(S)))` | 0 | 0 | False |
| compare_shape | `gt(count(fs(S)),count(fs(S)))` | 2 | 0 | False |
| compare_cs | `gt(count(fc(fs(S))),count(fs(S)))` | 2 | 1 | True |
| compare_cc | `gt(count(fc(S)),count(fc(S)))` | 2 | 0 | False |

Dev eval questions (500 scenes, one per template) and dev pool (0.95), by template:

| template | eval n | eval with a frozen shortcut | eval d=1 | pool n | pool with a frozen shortcut | pool d=1 |
|---|---|---|---|---|---|---|
| compare_cc | 500 | 0 | 0 | 0 | 0 | 0 |
| compare_shape | 500 | 0 | 0 | 1000 | 0 | 0 |
| count_cs | 500 | 500 | 303 | 9600 | 9600 | 480 |
| exists_cs | 500 | 500 | 117 | 4800 | 4800 | 240 |

What-if for the test held-out template compare_cs (generated on dev scenes, not the test file): apply a count shortcut to its left term (the count_cs program only). n = 3000; intended answers {'yes': 1445, 'no': 1555}.

- ignore colour changes the answer on 19.77% of questions, ignore shape on 5.2%, either on 23.87%, both on 1.1%.
- either changes the answer on 0.0% of intended-yes and 46.05% of intended-no questions.
- Expected in the 500 test questions: about 119 (what-if; no frozen shortcut is defined for compare_cs).

## GPU estimates for the PROTOCOL v4 options (extrapolated)

```
{
 "timing": {
  "sec_per_step": 1.2974,
  "sec_per_eval_item": 0.0976,
  "overhead_sec": 10.2277
 },
 "setup_hours_assumed": 0.25,
 "per_run_hours": {
  "dev_6b_eval": 0.12,
  "dev_option_a_eval": 0.13
 },
 "dev_confirmation_hours": {
  "a_matched_random_and_shortcut_aware_8_seeds": 2.33,
  "a_plus_dose_0.3_8_seeds": 3.37,
  "b_seeds_5_to_7_matched_random_and_shortcut_aware": 0.97,
  "c_none": 0.0
 },
 "test_study_hours": {
  "500_scenes": {
   "hours_per_run": 0.24,
   "k8_two_arms_16_runs": 4.03,
   "k8_four_arms_32_runs": 7.8
  },
  "1000_scenes": {
   "hours_per_run": 0.43,
   "k8_two_arms_16_runs": 7.18,
   "k8_four_arms_32_runs": 14.11
  },
  "1600_scenes": {
   "hours_per_run": 0.67,
   "k8_two_arms_16_runs": 10.96,
   "k8_four_arms_32_runs": 21.67
  },
  "2000_scenes": {
   "hours_per_run": 0.83,
   "k8_two_arms_16_runs": 13.48,
   "k8_four_arms_32_runs": 26.72
  }
 },
 "note": "extrapolated; training 400 examples x 1 epoch; eval items per test scene from the Stage 4 count; setup ASSUMED"
}
```

## Caveats
- 5 seeds: the paired sd has 4 df (95% interval about 0.6x to 2.9x of the estimate)
- pairing assumes the future study also uses the same seed for both arms (shared init, shared base, same order)
- test conflict item count 449 is ASSUMED from pool d=1 rates; the test file was not read
- dev held-out is compare_cc; transfer to compare_cs is not measured here
