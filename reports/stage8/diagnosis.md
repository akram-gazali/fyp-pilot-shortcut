# Stage 8a diagnosis: why compare_cx is harder for the frozen model

**DEV / PILOT ONLY - NOT RESULTS (Stage 8a diagnosis, descriptive; frozen model, dev eval scenes)**

L = count of the left term, R = count of the right term of `greater_than(L, R)` (executed on the dev eval scenes). Descriptive only; no test file and no new model run. Conflict items are those where a what-if shortcut answer differs from the intended one.

| template | n | acc % | intended yes % | pred yes % | acc intended-yes | acc intended-no | no by tie, n (acc) | no by L<R, n (acc) | acc conflict | acc non-conflict | errors that are 'yes' % | errors on ties % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| compare_cx | 986 | 91.7 | 49.7 | 56.2 | 98.2 | 85.3 | 344 (79.4) | 152 (98.7) | 67.7 | 98.8 | 89.0 | 86.6 |
| compare_cc | 970 | 96.3 | 49.7 | 51.3 | 97.9 | 94.7 | 342 (93.3) | 146 (97.9) | 94.2 | 98.1 | 72.2 | 63.9 |
| compare_cs | 954 | 95.0 | 49.1 | 47.6 | 93.4 | 96.5 | 220 (94.1) | 266 (98.5) | 91.9 | 95.8 | 35.4 | 27.1 |
| compare_cr | 995 | 96.3 | 49.3 | 51.5 | 98.4 | 94.2 | 425 (93.4) | 79 (98.7) | 95.1 | 96.5 | 78.4 | 75.7 |

## Accuracy by the gap between the two term counts

| template | tie (L=R) | |gap|=1 | |gap|=2 | |gap|>=3 |
|---|---|---|---|---|
| compare_cx | 79.4 (n=344) | 94.6 (n=186) | 100.0 (n=73) | 99.7 (n=383) |
| compare_cc | 93.3 (n=342) | 89.7 (n=117) | 98.6 (n=73) | 100.0 (n=438) |
| compare_cs | 94.1 (n=220) | 83.4 (n=205) | 98.8 (n=85) | 100.0 (n=444) |
| compare_cr | 93.4 (n=425) | 94.5 (n=109) | 94.4 (n=54) | 100.0 (n=407) |

## Accuracy by the larger term count

| template | max<=2 | max=3 | max>=4 |
|---|---|---|---|
| compare_cx | 86.4 (n=595) | 100.0 (n=112) | 99.6 (n=279) |
| compare_cc | 93.3 (n=522) | 99.1 (n=110) | 100.0 (n=338) |
| compare_cs | 90.5 (n=484) | 99.2 (n=125) | 99.7 (n=345) |
| compare_cr | 93.6 (n=582) | 100.0 (n=105) | 100.0 (n=308) |

## Ties (L = R, intended no) by the common count

| template | L=R=0 | L=R=1 | L=R=2 | L=R>=3 |
|---|---|---|---|---|
| compare_cx | 79.4 (n=344, says yes 20.6%) | - | - | - |
| compare_cc | 93.5 (n=341, says yes 6.5%) | - | 0.0 (n=1, says yes 100.0%) | - |
| compare_cs | 94.4 (n=213, says yes 5.6%) | 100.0 (n=5, says yes 0.0%) | 100.0 (n=1, says yes 0.0%) | 0.0 (n=1, says yes 100.0%) |
| compare_cr | 93.4 (n=423, says yes 6.6%) | 100.0 (n=2, says yes 0.0%) | - | - |

## Intended-no ties (L = R = 0) by which single attributes of the question appear in the scene

Accuracy (n). 'compound colour' = some object has the colour of the colour+shape term (but, since L = R = 0, no object has both); 'compound shape' likewise; 'colour term colour' = some object has the colour of the colour-only term; 'shape term shape' likewise for compare_cs's shape-only term.

**compare_cx**: compound colour: 21.7 (n=60); compound colour + compound shape: 41.2 (n=17); compound shape: 89.4 (n=132); no partial match: 100.0 (n=135)

**compare_cc**: colour term colour + colour term colour: 0.0 (n=1); no partial match: 93.5 (n=341)

**compare_cs**: compound colour: 71.4 (n=14); compound colour + compound shape: 60.0 (n=10); compound colour + compound shape + shape term shape: 85.7 (n=7); compound shape: 96.7 (n=122); no partial match: 100.0 (n=67)

**compare_cr**: colour term colour + compound colour + compound shape: 100.0 (n=2); compound colour: 86.6 (n=67); compound colour + compound shape: 100.0 (n=11); compound shape: 94.7 (n=169); no partial match: 94.3 (n=176)

