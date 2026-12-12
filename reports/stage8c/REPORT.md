# Stage 8c report: CLEVR CoGenT headroom (D1, D3) and SmolVLM2 fit (D2)

**DEV / PILOT ONLY - NOT RESULTS (Stage 8c feasibility checks)**

Run on commit `6db0dc2` (Kaggle T4). Protocol: `PROTOCOL.md` Stage 8c, fixed before the run. Descriptive; nothing here is a result about SIFT.

## D1: verdict by the pre-set rule

**No CLEVR CoGenT family qualifies for the frozen Qwen2.5-VL-3B-Instruct.** Rule (fixed beforehand): valB frozen conflict accuracy <= 85.0% and >= 100 conflict items in the valB sample. valB conflict accuracy ranges from 98.15% to 100.0% over the six families. This is a **negative feasibility result**: CLEVR CoGenT, with these question families, leaves the frozen model no headroom. The six families were fixed before the run and are not changed or extended after seeing it.

| valB family | items | conflict items | conflict acc % | plain % | floor of 100 conflict items met | qualifies |
|---|---|---|---|---|---|---|
| exist_f2 | 300 | 200 | 100.0 | 100.0 | True | False |
| cmp_L1_R1 | 54 | 54 | 98.15 | 98.15 | False | False |
| cmp_L2_R1 | 281 | 181 | 100.0 | 100.0 | True | False |
| cmp_L1_R2 | 254 | 154 | 98.7 | 99.21 | True | False |
| cmp_L2_R2 | 300 | 200 | 98.5 | 99.0 | True | False |
| eq_compound | 300 | 200 | 98.5 | 98.67 | True | False |

valA (in-distribution reference), conflict accuracy %: exist_f2 100.0, cmp_L1_R1 97.14, cmp_L2_R1 99.0, cmp_L1_R2 100.0, cmp_L2_R2 99.0, eq_compound 97.0.

- Exact provider: the executor disagreed with the dataset answer on **0 of 12534** family questions (valA and valB).
- `cmp_L1_R1` has only 54 conflict items in all of valB, so it could not meet the floor whatever its accuracy.
- Plain accuracy is on a per-family stratified sample, not representative; the rule uses conflict accuracy only.
- Measured: 2325 items scored at 0.0743 s per item; D1 wall time 390.3 s; downloaded 48.7 MB of JSON and 753.5 MB of images (2279 files, URL, size and SHA-256 of each in `clevr_manifest.json`; the protocol estimate for images was about 440 MB). No CLEVR data is committed; CLEVR is CC BY 4.0 (see README).

## D2, first session: failed at load (setup, not the model)

- `load_frozen`: FAILED after 1.2 s; `ImportError: Package `num2words` is required to run SmolVLM processor. Install it with `pip install num2words`.`

The processor needs the `num2words` package, which was not installed. It failed before any weight download. Fixed by pinning `num2words==0.5.14` and an import preflight (PROTOCOL Stage 8c amendment 1).

## D2: SmolVLM2 fit check (second session): it fits

Run on commit `46f4ec1`, `HuggingFaceTB/SmolVLM2-2.2B-Instruct` revision `be92141c8d0ceb98596a923c308ac2bbb4a7c466`, 384 px. All stages ran. This says the model runs on a T4 with this adapter; it is not an accuracy criterion.

| measure | value |
|---|---|
| dtype; non-finite batches | fp16; 0 |
| LoRA training | 100 steps, 1.233 s per step, 18087936 trainable parameters, losses finite: True |
| loss, first 10 steps -> last 10 | 3.3305 -> 0.0676 |
| peak GPU memory | 5.27 GB |
| seconds per eval item (frozen; trained) | 0.0864; 0.1048 |

### Accuracy, frozen and after the single 100-step run

**The after-training column is a fit check only:** one arm (sift_d030), one seed, no baseline arm, so the gain says nothing about SIFT or about any selector.

| metric (%) | frozen | after 100 steps (fit check only) |
|---|---|---|
| trained-template conflict accuracy (count_cs + exists_cs) | 66.67 | 89.05 |
| count_cs conflict | 54.79 | 85.48 |
| exists_cs conflict | 97.44 | 98.29 |
| seen-template plain accuracy | 83.93 | 93.87 |
| compare_cx plain accuracy | 77.18 | 84.18 |

### compare_cx: the 99% conflict accuracy reflects a "no" bias

| compare_cx (986 items) | frozen | after 100 steps |
|---|---|---|
| conflict accuracy % (226 items, intended answers: 226 "no", 0 "yes") | 99.12 | 99.56 |
| non-conflict accuracy, intended "yes" % (490 items) | 54.69 | 68.37 |
| non-conflict accuracy, intended "no" % (270 items) | 99.63 | 100.0 |
| share of "no" answers, all items % (intended "no": 50.3) | 72.52 | 65.92 |
| share of "yes" answers, all items % (intended "yes": 49.7) | 27.48 | 34.08 |

Every conflict item's intended answer is "no". The frozen model answers "no" on 72.52% of items and gets only 54.69% of the non-conflict "yes" items right, so **the 99.12% is what a bias toward "no" would give and is not evidence that the model resolves these conflicts.** After training the bias is smaller (68.37% on non-conflict "yes") but still there. Computed from the saved predictions (hashes in `smolvlm_cx_shares.json`; the recomputed conflict accuracies equal the job's).

## D3: SmolVLM2 frozen headroom on the same CLEVR sample

Rule unchanged: valB conflict accuracy <= 85.0% and >= 100 conflict items. **No family qualifies.**

| valB family | items | conflict items | conflict acc % | floor met | qualifies |
|---|---|---|---|---|---|
| exist_f2 | 300 | 200 | 100.0 | True | False |
| cmp_L1_R1 | 54 | 54 | 85.19 | False | False |
| cmp_L2_R1 | 281 | 181 | 92.27 | True | False |
| cmp_L1_R2 | 254 | 154 | 92.21 | True | False |
| cmp_L2_R2 | 300 | 200 | 89.0 | True | False |
| eq_compound | 300 | 200 | 100.0 | True | False |

Lowest family that meets the floor: `cmp_L2_R2` at 89.0%. Lowest of all: `cmp_L1_R1` at 85.19%, which has only 54 conflict items and is also above 85.0%.

## Conclusion on CLEVR

**CLEVR CoGenT is closed as a SIFT testbed for both models (Qwen2.5-VL-3B at 224 px and SmolVLM2-2.2B at 384 px) under the pre-set rule**, with these six families. No family is added or redefined. D3 does not change the Qwen D1 verdict.
