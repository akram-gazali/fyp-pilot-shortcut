# Stage 8c report: CLEVR CoGenT headroom (D1) and SmolVLM2 fit (D2)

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

## D2: SmolVLM2 fit check: failed at load (setup, not the model)

- `load_frozen`: FAILED after 1.2 s; `ImportError: Package `num2words` is required to run SmolVLM processor. Install it with `pip install num2words`.`

The processor needs the `num2words` package, which was not installed. It failed in the first second, before any weight download, so nothing was learned about whether the model fits a T4: **D2 is not answered yet.** Fix: `num2words==0.5.14` pinned in `requirements-gpu.txt`, an import preflight in the job, and a rerun (PROTOCOL Stage 8c amendment 1). D3 (the frozen SmolVLM2 on the same CLEVR sample) was added there; it cannot change the D1 verdict above.
