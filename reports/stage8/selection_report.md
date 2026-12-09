# Stage 8b: training selections (nothing scored)

**DEV / PILOT ONLY - NOT RESULTS (Stage 8b training selections, nothing scored; PROTOCOL.md version 5 draft)**

Arms x seeds from `pool_r95` and the frozen-model pool scores (sha256 `e379bb4e7e1450ff...`). Budget 400 per set.

## Realised d=1 rate (share of the 400 training examples with d=1, mean over seeds) and overlap with sift_d030

| arm | d=1 % all | d=1 % count_cs | d=1 % exists_cs | d=1 count_cs (n) | d=1 exists_cs (n) | identical to sift_d030 (share of all) | identical, count_cs | identical, exists_cs | identical, compare_shape | arm's d=1 examples also in sift_d030 |
|---|---|---|---|---|---|---|---|---|---|---|
| plain_random | 4.7 | 5.25 | 6.5 | 8.4 | 10.4 | 0.2195 | 0.015 | 0.0337 | 1.0 | 0.0762 |
| matched_random | 5.4 | 8.37 | 5.12 | 13.4 | 8.2 | 0.2275 | 0.0362 | 0.0325 | 1.0 | 0.148 |
| loss_hard_mining | 23.25 | 53.12 | 5.0 | 85 | 8 | 0.236 | 0.0588 | 0.0312 | 1.0 | 0.1033 |
| diversity | 8.15 | 14.5 | 5.88 | 23.2 | 9.4 | 0.2275 | 0.0312 | 0.0375 | 1.0 | 0.1341 |
| d0_only | 0.0 | 0.0 | 0.0 | 0 | 0 | 0.82 | 0.7 | 0.85 | 1.0 | None |
| sift_d030 | 18.0 | 30.0 | 15.0 | 48 | 24 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| sift_d100 | 60.0 | 100.0 | 50.0 | 160 | 80 | 0.58 | 0.3 | 0.65 | 1.0 | 0.3 |

Repeatability: seeds 0-4 of ['matched_random', 'sift_d030', 'sift_d100'] are identical to the committed Stage 6b/6c selections ({'matched_random': '= matched_random', 'sift_d030': '= sa_d030', 'sift_d100': '= shortcut_aware'}), asserted by the build.

## d=1 supply

```
{
 "count_cs": {
  "d1_available": 480
 },
 "exists_cs": {
  "d1_available": 240
 }
}
```
