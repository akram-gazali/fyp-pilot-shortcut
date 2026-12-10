# Noise diagnostic

**DEV / PILOT ONLY - NOT RESULTS (noise diagnostic, descriptive; proxy metrics on edit images)**

Per stage: seed sd of matched_random, then each arm minus matched_random paired by seed. dz = mean difference / paired sd (scale-free: the larger |dz|, the easier to detect). MDD16 = seed-noise-only minimum detectable paired difference at 16 seeds, 80% power, two-sided 5%, using that comparison's own paired sd (point and upper-95 bound); item sampling noise is not added. `proxy_*` metrics use held-out relevant-edit IMAGES, not the original conflict items (margins were never saved for those); calibrated = threshold fitted on non-conflict-linked edit items (balanced error), scored on edits of conflict items.

## Stage 6b (k=5)

matched_random seed sd: {'raw_trained_conflict': 2.433, 'proxy_edit_auc': 1.261}

| arm | metric | mean diff | paired sd | dz | paired sd / matched sd | MDD16 point | MDD16 upper95 |
|---|---|---|---|---|---|---|---|
| sift_d030 | raw_trained_conflict | 2.192 | 2.868 | 0.764 | 1.179 | 2.149 | 6.178 |
| sift_d030 | proxy_edit_auc | 0.005 | 1.578 | 0.003 | 1.251 | 1.182 | 3.399 |
| sift_d100 | raw_trained_conflict | 2.858 | 2.308 | 1.238 | 0.949 | 1.729 | 4.971 |
| sift_d100 | proxy_edit_auc | 0.433 | 1.381 | 0.313 | 1.095 | 1.035 | 2.975 |

## Stage 6c (k=5)

matched_random seed sd: {'raw_trained_conflict': 2.422, 'raw_heldout_conflict': 11.028, 'proxy_edit_auc': 1.502, 'proxy_edit_calibrated_acc_on_conflict_linked': 5.191, 'proxy_edit_raw_acc_on_conflict_linked': 0.93}

| arm | metric | mean diff | paired sd | dz | paired sd / matched sd | MDD16 point | MDD16 upper95 |
|---|---|---|---|---|---|---|---|
| sift_d030 | raw_trained_conflict | 2.286 | 2.882 | 0.793 | 1.19 | 2.159 | 6.208 |
| sift_d030 | raw_heldout_conflict | 7.786 | 7.97 | 0.977 | 0.723 | 5.972 | 17.167 |
| sift_d030 | proxy_edit_auc | 0.148 | 1.808 | 0.082 | 1.204 | 1.355 | 3.894 |
| sift_d030 | proxy_edit_calibrated_acc_on_conflict_linked | -1.256 | 6.305 | -0.199 | 1.215 | 4.724 | 13.581 |
| sift_d030 | proxy_edit_raw_acc_on_conflict_linked | 0.09 | 0.919 | 0.098 | 0.988 | 0.689 | 1.979 |
| sift_d100 | raw_trained_conflict | 3.0 | 2.44 | 1.23 | 1.007 | 1.828 | 5.256 |
| sift_d100 | raw_heldout_conflict | 9.558 | 9.922 | 0.963 | 0.9 | 7.434 | 21.371 |
| sift_d100 | proxy_edit_auc | 1.043 | 1.682 | 0.62 | 1.12 | 1.26 | 3.623 |
| sift_d100 | proxy_edit_calibrated_acc_on_conflict_linked | 1.614 | 5.516 | 0.293 | 1.063 | 4.133 | 11.881 |
| sift_d100 | proxy_edit_raw_acc_on_conflict_linked | 0.987 | 1.071 | 0.921 | 1.151 | 0.802 | 2.307 |

## Stage 7 (k=16)

matched_random seed sd: {'raw_trained_conflict': 2.474, 'raw_heldout_conflict': 1.657, 'proxy_edit_auc': 2.346, 'proxy_edit_calibrated_acc_on_conflict_linked': 5.788, 'proxy_edit_raw_acc_on_conflict_linked': 2.086}

| arm | metric | mean diff | paired sd | dz | paired sd / matched sd | MDD16 point | MDD16 upper95 |
|---|---|---|---|---|---|---|---|
| sift_d030 | raw_trained_conflict | 1.969 | 2.747 | 0.717 | 1.11 | 2.058 | 3.185 |
| sift_d030 | raw_heldout_conflict | 1.128 | 2.131 | 0.529 | 1.286 | 1.597 | 2.471 |
| sift_d030 | proxy_edit_auc | 0.109 | 2.988 | 0.037 | 1.274 | 2.239 | 3.465 |
| sift_d030 | proxy_edit_calibrated_acc_on_conflict_linked | 0.457 | 7.318 | 0.062 | 1.264 | 5.483 | 8.486 |
| sift_d030 | proxy_edit_raw_acc_on_conflict_linked | 0.346 | 1.323 | 0.262 | 0.634 | 0.991 | 1.534 |

## Stage 8 (k=5)

matched_random seed sd: {'raw_heldout_conflict': 11.056, 'raw_trained_conflict': 2.543}

Stage 8 saved no margins: raw accuracy only.

| arm | metric | mean diff | paired sd | dz | paired sd / matched sd | MDD16 point | MDD16 upper95 |
|---|---|---|---|---|---|---|---|
| plain_random | raw_heldout_conflict | -5.486 | 9.032 | -0.607 | 0.817 | 6.767 | 19.454 |
| plain_random | raw_trained_conflict | -0.808 | 1.951 | -0.414 | 0.767 | 1.462 | 4.202 |
| loss_hard_mining | raw_heldout_conflict | 8.142 | 10.013 | 0.813 | 0.906 | 7.502 | 21.567 |
| loss_hard_mining | raw_trained_conflict | -0.19 | 2.861 | -0.066 | 1.125 | 2.144 | 6.162 |
| diversity | raw_heldout_conflict | -7.164 | 12.708 | -0.564 | 1.149 | 9.521 | 27.372 |
| diversity | raw_trained_conflict | -0.762 | 3.131 | -0.243 | 1.231 | 2.346 | 6.744 |
| d0_only | raw_heldout_conflict | 6.286 | 12.805 | 0.491 | 1.158 | 9.594 | 27.581 |
| d0_only | raw_trained_conflict | -0.142 | 4.816 | -0.029 | 1.894 | 3.608 | 10.373 |
| sift_d030 | raw_heldout_conflict | 7.612 | 7.401 | 1.029 | 0.669 | 5.545 | 15.941 |
| sift_d030 | raw_trained_conflict | 2.238 | 3.022 | 0.74 | 1.189 | 2.264 | 6.509 |
| sift_d100 | raw_heldout_conflict | 9.56 | 10.035 | 0.953 | 0.908 | 7.519 | 21.615 |
| sift_d100 | raw_trained_conflict | 3.048 | 2.421 | 1.259 | 0.952 | 1.814 | 5.215 |
