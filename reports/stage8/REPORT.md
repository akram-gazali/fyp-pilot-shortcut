# Stage 8 official report: selector comparison (dev, exploratory)

**DEV / PILOT ONLY - NOT RESULTS (Stage 8 official report, PROTOCOL v5 exploratory; no pass/fail)**

Source: 35 training runs (7 arms x seeds 0-4) and one frozen run, Kaggle T4, commit 737ed6f, both sessions the same fingerprint. PROTOCOL v5: effect sizes with 95% t intervals (df 4), paired by seed against `matched_random`; no pass/fail rule, no multiplicity claim. Full tables: `summary.md`. Held-out template: `compare_cx` (the only one that qualified in 8a). Qualification and measurement use the same 500 dev scenes (limitation 1 of v5).

## Effect sizes against matched_random (points; mean [95% CI], signs +/0/-)

| arm | compare_cx conflict | trained-template conflict (count_cs + exists_cs) | count_cs conflict | seen plain (guard) |
|---|---|---|---|---|
| plain_random | -5.49 [-16.70, 5.73] (1/0/4) | -0.81 [-3.23, 1.61] (1/0/4) | -1.12 [-4.33, 2.09] (1/0/4) | -0.56 [-1.71, 0.60] (1/0/4) |
| matched_random (baseline) | 79.91 (sd 11.056) | 91.762 (sd 2.543) | 88.714 | 96.692 |
| loss_hard_mining | +8.14 [-4.29, 20.57] (4/0/1) | -0.19 [-3.74, 3.36] (2/0/3) | -0.40 [-5.28, 4.49] (2/0/3) | -1.09 [-2.62, 0.44] (1/1/3) |
| diversity | -7.16 [-22.94, 8.61] (1/0/4) | -0.76 [-4.65, 3.12] (1/0/4) | -0.99 [-6.42, 4.44] (1/0/4) | -0.08 [-0.92, 0.76] (1/0/4) |
| d0_only | +6.29 [-9.61, 22.18] (3/0/2) | -0.14 [-6.12, 5.84] (2/0/3) | -0.26 [-8.60, 8.07] (2/0/3) | +0.27 [-1.61, 2.15] (2/0/3) |
| sift_d030 | +7.61 [-1.58, 16.80] (4/0/1) | +2.24 [-1.51, 5.99] (3/1/1) | +2.97 [-2.15, 8.09] (3/1/1) | +0.79 [-0.47, 2.04] (4/0/1) |
| sift_d100 | +9.56 [-2.90, 22.02] (4/0/1) | +3.05 [0.04, 6.05] (5/0/0) | +4.09 [-0.05, 8.24] (5/0/0) | +0.81 [-0.28, 1.90] (4/0/1) |

## Check of the owner's hand computation (against `analysis.json`)

| claim | owner | code | agrees |
|---|---|---|---|
| trained-template conflict, sift_d100 minus matched_random: mean | 3.05 | 3.048 | yes |
|   ... CI low | 0.04 | 0.042 | yes |
|   ... CI high | 6.05 | 6.054 | yes |
| trained-template conflict, sift_d030 minus matched_random: mean | 2.24 | 2.238 | yes |
| trained-template conflict, loss_hard_mining minus matched_random: mean | -0.19 | -0.19 | yes |
| compare_cx matched_random lowest seed | 67.7 | 67.7 | yes |
| compare_cx matched_random highest seed | 96.5 | 96.46 | yes |
| compare_cx d0_only minus matched_random: mean | 6.3 | 6.286 | yes |
| loss_hard_mining d=1 share among shortcut-applicable examples (%) | 29 | 29.06 | yes |
| loss_hard_mining d=1 share all 400 (%) | None | 23.25 | n/a (no owner figure) |
| loss_hard_mining d=1 share of count_cs (%) | 54 | 53.12 | **NO** |

The 29% in the owner's note is the d=1 share among shortcut-applicable examples (count_cs and exists_cs, 320 per set); over all 400 examples it is the 'all' row above. The one disagreement is count_cs d=1 for loss_hard_mining: the code gives the value in the table (about 0.9 points below the owner's 54), so the report uses the code's number. On compare_cx, loss_hard_mining also scores a large gain (+8.14) with a low d=1 share, so a d=1 explanation does not fit that arm either.

## Control result to flag: d0_only on compare_cx

`d0_only` uses SIFT's labels and object buckets with every d=1 slot refilled by a d=0 example (0% d=1 in every seed). On `compare_cx` conflict accuracy it scores +6.29 against matched_random [-9.61, 22.18], against +7.61 for `sift_d030` and +9.56 for `sift_d100`. Paired sift_d030 minus d0_only: +1.33 [-6.019, 8.671]. So on `compare_cx` most of the gain over matched_random is also reached with no d=1 examples. Descriptive reading: matching SIFT's label and bucket quota (82% of d0_only's examples are identical to sift_d030's), not d=1 content, may account for much of the `compare_cx` gain here. On the trained templates d0_only shows no gain (-0.14), where the SIFT arms do. The `compare_cx` intervals are wide (matched_random alone ranges 67.7 to 96.46 across seeds), so this is a flag, not a finding.

## Other paired contrasts (not against the baseline; computed from the per-seed values)

| contrast | mean | 95% CI | paired sd |
|---|---|---|---|
| sift_d030 minus d0_only, compare_cx conflict | +1.33 | [-6.019, 8.671] | 5.916 |
| sift_d030 minus loss_hard_mining, compare_cx conflict | -0.53 | [-13.151, 12.091] | 10.166 |
| sift_d030 minus loss_hard_mining, trained-template conflict | +2.43 | [1.052, 3.804] | 1.108 |
| sift_d030 minus loss_hard_mining, count_cs conflict | +3.37 | [1.458, 5.274] | 1.537 |
| sift_d100 minus sift_d030, trained-template conflict | +0.81 | [-1.087, 2.707] | 1.528 |

## What each arm selected: d=1 rate and overlap with sift_d030

| arm | d=1 % all | d=1 % of shortcut-applicable | d=1 % count_cs | d=1 % exists_cs | identical to sift_d030 (share of all) | arm's d=1 examples also in sift_d030 |
|---|---|---|---|---|---|---|
| plain_random | 4.7 | 5.87 | 5.25 | 6.5 | 0.2195 | 0.0762 |
| matched_random | 5.4 | 6.75 | 8.37 | 5.12 | 0.2275 | 0.148 |
| loss_hard_mining | 23.25 | 29.06 | 53.12 | 5.0 | 0.236 | 0.1033 |
| diversity | 8.15 | 10.19 | 14.5 | 5.88 | 0.2275 | 0.1341 |
| d0_only | 0.0 | 0.0 | 0.0 | 0.0 | 0.82 | None |
| sift_d030 | 18.0 | 22.5 | 30.0 | 15.0 | 1.0 | 1.0 |
| sift_d100 | 60.0 | 75.0 | 100.0 | 50.0 | 0.58 | 0.3 |

`loss_hard_mining` reaches 53% d=1 on count_cs but only about 10% of its d=1 examples are ones sift_d030 also chose: it finds d=1 examples, not the same ones. Per-template overlap is in `selection_report.md`.

## Repeatability against Stage 6c

matched_random, sift_d030 and sift_d100 seeds 0-4 are the Stage 6b/6c training sets (asserted by the build). Scored again: mean absolute difference to Stage 6c 0.136 points over 30 values, 18 identical (selections are identical, so the differences come from training and scoring nondeterminism, not selection; cause not tested).

## Limitations

- 5 seeds per arm: paired sd has 4 df; read the intervals, not the p-like sign counts
- exploratory dev study: no pass/fail rule, no success claim, no multiplicity correction across arms and metrics
- qualification of the held-out template and the measurement use the same 500 dev eval scenes; any confirmatory study must check headroom on dev scenes and measure on test scenes
- held-out conflict items are all intended 'no': a bias toward 'no' would look like a gain (see the non-conflict yes guard)
- two compare_cx questions per eval scene: items on one scene are not independent
- one held-out template qualified: nothing here says whether another template would behave the same
