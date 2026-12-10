# Stage 8c / D1: CLEVR CoGenT frozen headroom

**DEV / PILOT ONLY - NOT RESULTS (Stage 8c feasibility checks: CLEVR CoGenT headroom, SmolVLM2 fit)**

Frozen Qwen2.5-VL-3B-Instruct (frozen), choice scoring at 224 px. Rule (fixed before the run): frozen conflict accuracy <= 85.0% and >= 100 conflict items in the valB sample.

| split | family | items | conflict items | plain % | conflict % | non-conflict yes % | non-conflict no % | pred yes share | qualifies (valB) |
|---|---|---|---|---|---|---|---|---|---|
| valA | exist_f2 | 160 | 100 | 100.0 | 100.0 | 100.0 | 100.0 | 0.312 |  |
| valA | cmp_L1_R1 | 36 | 35 | 97.22 | 97.14 | None | 100.0 | 0.528 |  |
| valA | cmp_L2_R1 | 160 | 100 | 99.38 | 99.0 | 100.0 | 100.0 | 0.512 |  |
| valA | cmp_L1_R2 | 160 | 100 | 100.0 | 100.0 | 100.0 | 100.0 | 0.544 |  |
| valA | cmp_L2_R2 | 160 | 100 | 99.38 | 99.0 | 100.0 | 100.0 | 0.55 |  |
| valA | eq_compound | 160 | 100 | 98.12 | 97.0 | None | 100.0 | 0.019 |  |
| valB | exist_f2 | 300 | 200 | 100.0 | 100.0 | 100.0 | 100.0 | 0.273 | False |
| valB | cmp_L1_R1 | 54 | 54 | 98.15 | 98.15 | None | None | 0.519 | False |
| valB | cmp_L2_R1 | 281 | 181 | 100.0 | 100.0 | 100.0 | 100.0 | 0.548 | False |
| valB | cmp_L1_R2 | 254 | 154 | 99.21 | 98.7 | 100.0 | 100.0 | 0.52 | False |
| valB | cmp_L2_R2 | 300 | 200 | 99.0 | 98.5 | 100.0 | 100.0 | 0.55 | False |
| valB | eq_compound | 300 | 200 | 98.67 | 98.5 | None | 99.0 | 0.013 | False |

Plain accuracy is on a per-family stratified sample (conflict and non-conflict capped separately), not representative; the rule uses conflict accuracy only.
Sampling and executor check: {"valA": {"split": "valA", "family_questions": 6116, "executor_mismatch": 0, "items": 6116, "available_by_family": {"exist_f2": {"all": 1512, "conflict": 511}, "cmp_L1_R1": {"all": 36, "conflict": 35}, "cmp_L2_R1": {"all": 386, "conflict": 142}, "cmp_L1_R2": {"all": 362, "conflict": 157}, "cmp_L2_R2": {"all": 2347, "conflict": 1171}, "eq_compound": {"all": 1473, "conflict": 636}}, "sampled_items": 836, "sampled_images": 828}, "valB": {"split": "valB", "family_questions": 6418, "executor_mismatch": 0, "items": 6418, "available_by_family": {"exist_f2": {"all": 1521, "conflict": 504}, "cmp_L1_R1": {"all": 54, "conflict": 54}, "cmp_L2_R1": {"all": 456, "conflict": 181}, "cmp_L1_R2": {"all": 378, "conflict": 154}, "cmp_L2_R2": {"all": 2544, "conflict": 1268}, "eq_compound": {"all": 1465, "conflict": 643}}, "sampled_items": 1489, "sampled_images": 1445}}
