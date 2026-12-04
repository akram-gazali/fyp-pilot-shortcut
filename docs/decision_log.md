# Decision log
Short dated entries. Dates of Stage 0-5 entries are taken from git history and `PROTOCOL.md`. Protocol changes live in `PROTOCOL.md`.

| Date | Decision | Reason | Where |
|---|---|---|---|
| 2026-11-19 | Four selection arms; exists handled by `exists_mode: stratified_quota`, with `fixed_shared_base` kept as a switch | d=1 exists questions all have answer "no" (structural) | `configs/selection.yaml`, `reports/stage2_summary.md` |
| 2026-11-19 | Generator tuned so each shortcut agrees with the intended answer on about 60-75% of its questions | Needed a usable mix of d=0 and d=1 | `configs/generator.yaml` |
| 2026-11-20 | Answer format `choice` at 224 px, fixed on the dev set (train split) | Old suffix gave 40.47% wrong-format answers on dev; `choice` tied `suffix` and was faster; 336 px gained less than 2 points | `reports/stage5/dev_format.json` |
| 2026-11-20 | Primary metric: joint score on the paired held-out subset; plain held-out accuracy secondary; 3-point margin and 2-point seen guard unchanged | Frozen model near ceiling on plain accuracy (95.0%); chosen before any trained arm was evaluated | `PROTOCOL.md` |
| 2026-11-20 | Full study runs on Kaggle only | Colab GPU quota; one platform keeps torch fixed | `PROTOCOL.md` |
| 2026-12-04 | Project reframed from one method on one dataset to a framework and benchmark for comparing selection strategies under shortcuts; SIFT is the proposed method inside it | Viva feedback | `docs/SRS.md`, `docs/architecture.md` |
| 2026-12-04 | Separate dev split with its own held-out template `compare_cc`; all tuning and pilots use dev only | Test set must not be used for tuning | `PROTOCOL.md` v2 |
| 2026-12-04 | Biased candidate pool with a configurable shortcut-consistency rate (0.90, 0.95); study rate 0.95 | Conflict examples are rare in real datasets; the old pool gave little contrast between arms | `PROTOCOL.md` v2, `configs/dev.yaml` |
| 2026-12-04 | Conflict-item accuracy reported on count and exists only; no new shortcut added | The shortcut file is frozen | `PROTOCOL.md` v2 |
| 2026-12-04 | Variance runs use 3 epochs (300 steps at batch 4) | Matches the costed study setting | `PROTOCOL.md` v2 |
| 2026-12-04 | Plug-in interfaces designed this week, refactor next week | Gate 1 scope | `docs/architecture.md` |
