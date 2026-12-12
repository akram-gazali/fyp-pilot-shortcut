# Stage 8c / D3: SmolVLM2 frozen headroom on CLEVR CoGenT

**DEV / PILOT ONLY - NOT RESULTS (Stage 8c feasibility checks: CLEVR CoGenT headroom, SmolVLM2 fit)**

Frozen SmolVLM2-2.2B-Instruct (frozen, fp16), choice scoring at 384 px. Rule (fixed before the run): frozen conflict accuracy <= 85.0% and >= 100 conflict items in the valB sample.

| split | family | items | conflict items | plain % | conflict % | non-conflict yes % | non-conflict no % | pred yes share | qualifies (valB) |
|---|---|---|---|---|---|---|---|---|---|
| valA | exist_f2 | 160 | 100 | 97.5 | 99.0 | 94.0 | 100.0 | 0.3 |  |
| valA | cmp_L1_R1 | 36 | 35 | 80.56 | 82.86 | None | 0.0 | 0.583 |  |
| valA | cmp_L2_R1 | 160 | 100 | 96.88 | 95.0 | 100.0 | 100.0 | 0.5 |  |
| valA | cmp_L1_R2 | 160 | 100 | 91.88 | 87.0 | 100.0 | 100.0 | 0.487 |  |
| valA | cmp_L2_R2 | 160 | 100 | 86.88 | 81.0 | 91.67 | 100.0 | 0.45 |  |
| valA | eq_compound | 160 | 100 | 100.0 | 100.0 | None | 100.0 | 0.0 |  |
| valB | exist_f2 | 300 | 200 | 98.0 | 100.0 | 92.68 | 100.0 | 0.253 | False |
| valB | cmp_L1_R1 | 54 | 54 | 85.19 | 85.19 | None | None | 0.574 | False |
| valB | cmp_L2_R1 | 281 | 181 | 94.31 | 92.27 | 96.67 | 98.57 | 0.527 | False |
| valB | cmp_L1_R2 | 254 | 154 | 95.28 | 92.21 | 100.0 | 100.0 | 0.52 | False |
| valB | cmp_L2_R2 | 300 | 200 | 92.0 | 89.0 | 96.88 | 98.53 | 0.507 | False |
| valB | eq_compound | 300 | 200 | 100.0 | 100.0 | None | 100.0 | 0.0 | False |

**D3 (amendment 1): the Qwen D1 verdict is final; this cannot change it.**

Plain accuracy is on a per-family stratified sample (conflict and non-conflict capped separately), not representative; the rule uses conflict accuracy only.
Sampling and executor check: {"valA": {"split": "valA", "family_questions": 6116, "executor_mismatch": 0, "items": 6116, "available_by_family": {"exist_f2": {"all": 1512, "conflict": 511}, "cmp_L1_R1": {"all": 36, "conflict": 35}, "cmp_L2_R1": {"all": 386, "conflict": 142}, "cmp_L1_R2": {"all": 362, "conflict": 157}, "cmp_L2_R2": {"all": 2347, "conflict": 1171}, "eq_compound": {"all": 1473, "conflict": 636}}, "sampled_items": 836, "sampled_images": 828}, "valB": {"split": "valB", "family_questions": 6418, "executor_mismatch": 0, "items": 6418, "available_by_family": {"exist_f2": {"all": 1521, "conflict": 504}, "cmp_L1_R1": {"all": 54, "conflict": 54}, "cmp_L2_R1": {"all": 456, "conflict": 181}, "cmp_L1_R2": {"all": 378, "conflict": 154}, "cmp_L2_R2": {"all": 2544, "conflict": 1268}, "eq_compound": {"all": 1465, "conflict": 643}}, "sampled_items": 1489, "sampled_images": 1445}}
