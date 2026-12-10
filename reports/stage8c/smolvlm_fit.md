# Stage 8c / D2: SmolVLM2 fit check

**DEV / PILOT ONLY - NOT RESULTS (Stage 8c feasibility checks: CLEVR CoGenT headroom, SmolVLM2 fit)**

`HuggingFaceTB/SmolVLM2-2.2B-Instruct` revision `be92141c8d0ceb98596a923c308ac2bbb4a7c466`, 384 px (native tile, no image splitting), 2486 eval items (Stage 8 set: 1500 seen + 986 compare_cx).

## load_frozen: FAILED (1.2 s)

```
{
 "error": "ImportError: Package `num2words` is required to run SmolVLM processor. Install it with `pip install num2words`."
}
```
