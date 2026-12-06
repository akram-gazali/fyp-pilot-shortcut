# Stage 6c: dev held-out items touched by the what-if shortcuts (before any training)

**DEV / PILOT ONLY - NOT RESULTS**

Template `compare_cx` (`gt(count(fc(fs(S))),count(fc(S)))`), e.g. "Are there more orange circles than red objects?"; 500 dev eval scenes, 2 questions per scene. compare_cs signature: `gt(count(fc(fs(S))),count(fs(S)))`.

| item | count |
|---|---|
| held-out questions | 986 |
| with a valid paired edit | 809 |
| changed by ignore-colour | 162 |
| changed by ignore-shape | 81 |
| changed by either rule (**conflict items**) | 226 (22.92%) |
| changed by both rules | 17 |
| conflict items, intended answer | {'yes': 0, 'no': 226} |
| non-conflict items, intended answer | {'yes': 490, 'no': 270} |
| conflict items with a paired edit | 223 |

For reference, compare_cs on 3000 dev-scene questions: ignore colour 19.77%, ignore shape 5.2%, either 23.87%.

## GPU estimate (extrapolated)

```
{
 "timing_from_stage6b": {
  "sec_per_step": 1.2974,
  "sec_per_eval_item": 0.0976,
  "overhead_sec": 10.2277
 },
 "eval_items_per_run": 4104,
 "steps": 100,
 "hours_per_run": 0.15,
 "runs": 15,
 "runs_hours": 2.25,
 "frozen_hours": 0.1,
 "setup_hours_assumed": 0.25,
 "total_hours": 2.6,
 "note": "extrapolated from Stage 6b timings; setup and frozen load ASSUMED"
}
```
