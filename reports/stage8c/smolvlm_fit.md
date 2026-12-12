# Stage 8c / D2: SmolVLM2 fit check

**DEV / PILOT ONLY - NOT RESULTS (Stage 8c feasibility checks: CLEVR CoGenT headroom, SmolVLM2 fit)**

`HuggingFaceTB/SmolVLM2-2.2B-Instruct` revision `be92141c8d0ceb98596a923c308ac2bbb4a7c466`, 384 px (native tile, no image splitting), 2486 eval items (Stage 8 set: 1500 seen + 986 compare_cx).

## load_frozen: ok (69.7 s)

```
{
 "describe": {
  "adapter": "smolvlm2-2.2b",
  "model_id": "HuggingFaceTB/SmolVLM2-2.2B-Instruct",
  "revision": "be92141c8d0ceb98596a923c308ac2bbb4a7c466",
  "resolution": 384,
  "image_splitting": false,
  "dtype": "fp16",
  "attn": "sdpa",
  "lora_regex": ".*(text_model|language_model).*\\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)",
  "lora_r": 16,
  "dry_run": false
 },
 "nonfinite_batches_probe_fp16": 0
}
```

## frozen_eval: ok (214.7 s)

```
{
 "sec_per_eval_item": 0.0864,
 "nonfinite_batches": 0,
 "seen_plain_pct": 83.93,
 "trained_conflict_all_pct": 66.67,
 "trained_conflict_by_template": {
  "compare_shape": null,
  "count_cs": 54.79,
  "exists_cs": 97.44
 },
 "heldout_conflict_pct": 99.12,
 "heldout_n_conflict": 226,
 "heldout_plain_pct": 77.18
}
```

## clevr_frozen_headroom_D3: ok (327.5 s)

```
{
 "families_valB": {
  "exist_f2": {
   "n_conflict": 200,
   "conflict_pct": 100.0,
   "qualifies": false
  },
  "cmp_L1_R1": {
   "n_conflict": 54,
   "conflict_pct": 85.19,
   "qualifies": false
  },
  "cmp_L2_R1": {
   "n_conflict": 181,
   "conflict_pct": 92.27,
   "qualifies": false
  },
  "cmp_L1_R2": {
   "n_conflict": 154,
   "conflict_pct": 92.21,
   "qualifies": false
  },
  "cmp_L2_R2": {
   "n_conflict": 200,
   "conflict_pct": 89.0,
   "qualifies": false
  },
  "eq_compound": {
   "n_conflict": 200,
   "conflict_pct": 100.0,
   "qualifies": false
  }
 },
 "sec_per_eval_item": 0.1005,
 "nonfinite_batches": 0
}
```

## lora_train_and_eval: ok (388.4 s)

```
{
 "train_steps": 100,
 "train_seconds": 123.3,
 "seconds_per_step": 1.233,
 "peak_gpu_gb": 5.27,
 "lora": {
  "n_trainable_tensors": 336,
  "n_trainable_params": 18087936
 },
 "loss_first10": 3.3305,
 "loss_last10": 0.0676,
 "losses_finite": true,
 "after_training": {
  "sec_per_eval_item": 0.1048,
  "nonfinite_batches": 0,
  "seen_plain_pct": 93.87,
  "trained_conflict_all_pct": 89.05,
  "trained_conflict_by_template": {
   "compare_shape": null,
   "count_cs": 85.48,
   "exists_cs": 98.29
  },
  "heldout_conflict_pct": 99.56,
  "heldout_n_conflict": 226,
  "heldout_plain_pct": 84.18
 }
}
```
