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
| 2026-12-05 | Stage 6 outcome (dev/pilot): joint held-out shortcut-aware minus matched random +3.0 [-5.5, 11.5]; pooled seed sd 4.0; no test size reaches the 3-point margin | Measured; all six runs kept | `reports/stage6/` |
| 2026-12-05 | Label skew is not treated as the cause of the arm difference | Matched random copies the shortcut-aware answer counts, so both arms share the skew | `reports/stage6b/labels.md` |
| 2026-12-05 | Stage 6b uses one new configuration: 1 epoch, lr 5e-5, 400 examples; no 5-seed baseline of the old one | Both changes act against memorisation; GPU budget of 3 h | `PROTOCOL.md` v3 |
| 2026-12-05 | Budget 1000 deferred | d=1 supply multiple would be 1.2 on the current pool; a larger pool means new dev data | `PROTOCOL.md` v3 |
| 2026-12-05 | Dose sweep 0.3, 0.5, 1.0 with a label and bucket quota shared by all arms; one matched-random arm | Only the d=1 share then differs between arms | `PROTOCOL.md` v3 |
| 2026-12-05 | Dose-selection rule and the 8-seed fallback fixed before any Stage 6b run | Avoid choosing after seeing results | `PROTOCOL.md` v3 |
| 2026-12-05 | Stage 6b evaluation trimmed to originals and held-out edits; frozen reference reused | Fit the GPU budget | `PROTOCOL.md` v3 |
| 2026-12-06 | Stage 6b outcome (dev/pilot, 5 seeds): pooled seed sd of joint held-out 5.0 [3.7, 7.7] with 1 epoch and lr 5e-5, above the 2.1 ceiling; the 8-seed fallback of PROTOCOL v3 applies. Dose rule picks sa_d030 (joint 79.4 vs 80.1 for matched random, difference -0.7 [-3.9, 2.6]) | Measured; all 20 runs kept; rule fixed before the run | `reports/stage6b/summary.md` |
| 2026-12-06 | Joint seed noise is shared between arms (seed correlation 0.83 to 0.89): sd of paired differences 2.1 to 3.6 against 4.2 to 5.4 treated as independent. Conflict seed noise is not shared | Measured on dev | `reports/stage6b/followup.md` |
| 2026-12-06 | Paired-sd minimum detectable difference on 355 test pairs, k=8: 3.5 (dose 0.5), 4.8 (dose 1.0), not reachable for dose 0.3; not reachable for any dose at k=5 | Item discordance is only 3 to 5%, so item noise alone nearly uses the 3-point margin | `reports/stage6b/followup.md` |
| 2026-12-06 | Conflict accuracy, shortcut-aware minus matched random: +2.9 [-0.0, 5.7], positive in 5 of 5 seeds (count_cs +3.8, exists_cs +0.3); descriptive, not a criterion | Per-seed differences and sign counts | `reports/stage6b/followup.md` |
| 2026-12-06 | The dev held-out compare_cc has no colour+shape count: 0 of 500 eval items can be touched by a count shortcut. compare_cs (test held-out) contains the count_cs program as its left term; a what-if count shortcut on it changes 23.9% of questions (all intended-no), none defined in the frozen file | Structural check and 3000 generated dev questions; test file not read | `reports/stage6b/followup.md` |
| 2026-12-06 | PROTOCOL v4 options (a), (b), (c) drafted as a separate document; PROTOCOL.md unchanged | Owner decides; nothing active | `docs/protocol_v4_options.md` |
| 2026-12-06 | Option (a) chosen for a dev check (Stage 6c): primary = held-out conflict accuracy on a new dev held-out template compare_cx with evaluator-only what-if shortcuts; arms matched random, shortcut_aware, dose 0.3; 5 seeds; Stage 6b training sets and settings; test-set adoption undecided | Owner decision after the Stage 6b follow-up; rules fixed before any Stage 6c run | `PROTOCOL.md` v4 draft, `configs/stage6c.yaml` |
| 2026-12-06 | Proposed addition to the dev reading rule: non-conflict held-out "yes" accuracy must not drop more than 2 points; two compare_cx questions per eval scene, at least 150 conflict items | Conflict items are all intended "no"; precision of psi and sd | `PROTOCOL.md` v4 draft |
| 2026-12-06 | Stage 6c dev held-out compare_cx built on the 500 dev eval scenes, 2 questions per scene: 986 questions (14 repeats dropped), 809 with a paired edit; the what-if rules touch 226 questions (22.9%; ignore-colour 162, ignore-shape 81, both 17), all intended "no"; 223 conflict items have a paired edit. Threshold of 150 met, so cx_questions_per_scene stays 2 | Reported before any GPU run; compare_cs what-if rate on dev scenes is 23.9% | `reports/stage6c/held_out_items.md` |
| 2026-12-06 | Stage 6c GPU estimate about 2.6 h (15 runs x 0.15 h + frozen 0.10 h + setup 0.25 h ASSUMED), 4104 eval items per run | Extrapolated from Stage 6b timings | `reports/stage6c/held_out_items.md`, `kaggle/STAGE6C_CELL.md` |

