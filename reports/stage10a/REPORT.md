# Stage 10a report: does longer training teach SmolVLM2 the shortcut?

**DEV / PILOT ONLY - NOT RESULTS (Stage 10a: training-length sweep, SmolVLM2)**

Three ways of choosing 400 training examples (`d0_only`, `matched_random`, `sift_d030`), each trained for 1 epoch (100 steps) and for 4 epochs (400 steps), seeds 0 to 2, plus the frozen model. 18 runs, commit `546cef6`, fingerprint `29fd034a92b559dc`, scored on the dev evaluation set only (2486 items); no test data. Everything is paired by seed against `matched_random`. There is no pass/fail rule and no claim, and with 3 seeds (2 degrees of freedom) every interval is wide.

`d0_only` is the control with no conflict examples at all: it uses SIFT's labels and objects, but every example is one where the shortcut and the true program agree. If longer training taught the model the shortcut, `d0_only` should lose accuracy on conflict questions and the gap to random should grow with training.

## Trained-template conflict accuracy (count_cs + exists_cs), in points

| arm | 1 epoch | 4 epochs |
|---|---|---|
| frozen model (no training) | 66.67 | |
| `matched_random` | 88.49 | 88.34 |
| `d0_only` | 89.60 | 90.87 |
| `sift_d030` | 89.29 | 90.16 |

## The three readings

| reading | 1 epoch | 4 epochs |
|---|---|---|
| (a) shortcut harm: `d0_only` minus random | +1.11 [-3.48, 5.70], seeds -0.95, 2.62, 1.66 | +2.53 [-3.30, 8.37], seeds 0.95, 5.23, 1.42 |
| (b) `sift_d030` minus random | +0.79 [-3.49, 5.07], seeds -1.19, 1.91, 1.66 | +1.82 [-9.75, 13.39], seeds -3.34, 5.71, 3.09 |
| (c) change in (b), 4 minus 1 epochs | +1.03 [-6.42, 8.47], seeds -2.15, 3.80, 1.43 | |

## The fixed rule's answer is NO

The rule (written before the run) proposes a SIFT-versus-random test only if, at 4 epochs, (a) is at most -2.0 with all 3 seeds below 0, and (b) is larger at 4 than at 1 epoch in at least 2 of 3 seeds. Here (a) is +2.53 and positive in every seed, so the first condition fails. The second condition was met (seeds 1 and 2 grew, seed 0 did not), but both are needed, so **no test is proposed.**

## What it shows

- **The models fit the training examples almost perfectly.** The final training loss fell from about 0.06 to 0.07 at 1 epoch to 0.005 to 0.015 at 4 epochs in every arm.
- **Even so, `d0_only` did not lose conflict accuracy.** It had no conflict examples and was not below random on average at either length (+1.11 and +2.53). It is not shown to be above random either: both intervals cross 0, and at 1 epoch one seed is below. So no shortcut harm was seen at 1 or at 4 epochs.
- **That is "not seen", not "ruled out".** With 3 seeds the 4-epoch interval for (a) runs from -3.30 to 8.37, so a harm of about 3 points could still be there.
- **SIFT's edge over random does not clearly grow.** +0.79 at 1 epoch and +1.82 at 4 epochs, and the 4-epoch interval is very wide (-9.75 to 13.39) because one seed is -3.34. The change between lengths, (c), is +1.03 [-6.42, 8.47].
- **Other guards stay level.** Plain accuracy on the seen templates and accuracy on the non-conflict trained items are within about 1 point of random for both arms at both lengths; all intervals cross 0.

## One observation, not read and not used for any claim

`compare_cx` is reported but was not read in this stage. At 4 epochs the non-conflict "yes" accuracy is 98% to 99% in every arm, against about 80% at 1 epoch and 54.69% for the frozen model. The frozen model's lean towards "no" seems to disappear with longer training, which may be why `compare_cx` had no usable headroom at 1 epoch in Stage 9s. Whether it now could serve as a transfer test would need its own pre-declared stage.

## Limits

- 3 seeds per arm and length, so very wide intervals.
- One model (SmolVLM2 at 384 px), one biased pool, one budget (400 examples) and a constant learning rate. The 4-epoch runs repeat the same 400 examples; they are not 4 times more data.
- Dev set only. Nothing here changes the Stage 9 or Stage 9s results.
