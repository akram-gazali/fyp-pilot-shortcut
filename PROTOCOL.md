# SIFT-VQA protocol (pilot-stage decisions)

Numbers below are pilot numbers from `reports/stage5/`; none is evidence for the hypothesis.

## Metrics (decided 2026-11-20 by the project owner)
- **Primary:** joint score on the paired held-out subset (original and edited question both right), held-out combination compare_cs.
- **Secondary (declared):** plain accuracy on all held-out compare_cs questions.
- **Guard:** seen-template accuracy must not drop by more than 2 points against the matched-random arm.
- **Margin (unchanged):** a gain of 3 points counts as an effect.

## How the primary metric was chosen
It was chosen after a frozen-model headroom check (`reports/stage5/zero_shot.json`: plain held-out 95.0%, joint 60.0%, relevant-edit 67.32%) and before any trained arm was evaluated. No fine-tuned arm has been run or scored on a GPU at the time of writing.

## Known issue, flagged and not resolved
The 3-point margin was not changed. With the current test set the joint score detects about 8 points (80% power, ASSUMED seed sd and paired-question counts; `reports/pilot_report.md` section 8), which is above 3 points. A 3-point joint effect is therefore not detectable at the current test size. Larger test sets are costed in the report (3x and 5x).

## Platform
Pilot runs: Colab T4 (Stage 4, torch 2.14.1+cu130) and Kaggle T4 (Stage 5, torch 2.11.0+cu130). The full study runs on Kaggle only. Format `choice` and 224 px were fixed on the dev set and are frozen.

## Disclosure: the pipeline check used the test split
The tiny fine-tune (`reports/stage5/tiny_finetune.json`, PIPELINE CHECK ONLY) evaluated trained arms on 200 questions sampled from the test split (100 held-out compare_cs, 100 seen), after the primary metric was chosen. Its results are not used to tune anything and are not evidence for the hypothesis. The first run recorded plain accuracy only; a Kaggle rerun (commit 7e1383b) also recorded the paired-edit joint score per arm (63 paired held-out items).

---

# Version 2 (2026-12-04, committed before any Stage 6 result exists)
Unchanged from above: the primary metric, the secondary measure, the 2-point seen guard, the 3-point margin, the test set, the held-out combination compare_cs, the frozen shortcut file, format `choice` at 224 px.

| Change | Reason (2026-12-04) |
|---|---|
| **Dev split.** New scenes from a separate seed namespace. Dev held-out template `compare_cc` ("Are there more red objects than blue objects?", signature `gt(count(fc(S)),count(fc(S)))`), absent from the dev pool. All tuning and pilots use dev only. | The test set must never be used for tuning, and dev needs its own unseen combination. |
| **Biased candidate pool.** The share of d=0 questions within count_cs and within exists_cs is set by config (0.90 and 0.95 built; 0.95 used for the variance study). Actual d=1 rates of every pool and selected set are logged. | Viva feedback and weak contrast: the old pool was 64% conflict on count, unlike real data. |
| **Conflict-item accuracy** (items where a shortcut disagrees with the intended answer) is reported with overall, held-out and joint scores. It is descriptive, not a criterion. It exists only for count_cs and exists_cs; exists conflict items all have answer "no". | Needed to see whether selection changes behaviour where the shortcut fails. No new shortcut is added. |
| **Variance study (dev only).** matched_random and shortcut_aware, seeds 0, 1, 2 (selection and training seed), 400 examples, 3 epochs, batch 4, LoRA r=16, lr 1e-4. All runs are kept and reported. Analysis: per-seed scores, mean, sd, seed-paired difference with a 95% t interval, minimum detectable difference at the current test size (355 paired items). | Seed variance is unmeasured and the test size depends on it. |
| **Test size.** To be recommended from the dev-measured sd. Any enlargement appends new scenes, leaves the existing 500 unchanged, and is recorded here before the test set is scored. | Keeps the test set fixed with respect to results. |

---

# Version 3 (2026-12-05, committed before any Stage 6b run). DEV / PILOT ONLY
Unchanged: the primary metric, the secondary measure, the 2-point seen guard, the 3-point margin, the test set, the held-out combination compare_cs, the frozen shortcut file, format `choice` at 224 px. Stage 6b reads the dev split only; the test set is not scored.

**Why (2026-12-05).** Stage 6 (dev, 3 seeds): pooled seed sd of the joint held-out score 4.0 points [2.4, 11.6], so no test size reaches 80% power for the 3-point margin; shortcut-aware minus matched random +3.0 [-5.5, 11.5]; conflict accuracy -2.7.

| Item | Definition |
|---|---|
| Configuration | 400 examples, **1 epoch, lr 5e-5**, batch 4, LoRA r=16, 224 px, `choice`, 0.95 dev pool. Epochs and lr change together, so a change in sd cannot be attributed to either. A budget of 1000 is not run: the pool's d=1 supply multiple would be 1.2, below the required 2.0. |
| Arms | `matched_random`, `sa_d030`, `sa_d050`, `shortcut_aware` (dose 1.0, unchanged selection code). Seeds 0 to 4. 20 runs, all kept. |
| Dose | Share of d=1 among the 240 eligible slots (160 count_cs, 80 exists_cs "no"): 72, 120, 240. All arms have the (template, answer, object-count bucket) quota of `shortcut_aware`. A lower dose replaces some of its d=1 examples by d=0 examples of the same cell; the sets are nested. |
| Evaluation | 2000 dev originals and the 838 held-out (compare_cc) edit images. The seen joint score is not computed. The frozen-model reference is reused from Stage 6 (same eval files). |
| Comparisons | Each dose minus matched random, paired by seed, 95% t interval (df 4): joint held-out, plain held-out, plain seen, conflict, consistent. Three comparisons, no multiplicity correction. Descriptive. |
| Seed sd reading rule | Joint held-out sd pooled over the 4 arms (df 16), with a 95% interval, and per arm. The configuration is "promising" if the pooled sd is at most 2.1 points (the ceiling for k=8 seeds). The comparison with Stage 6 (3 seeds) is descriptive. |
| **Dose-selection rule for the later study** | Among `sa_d030`, `sa_d050`, `shortcut_aware`: a dose qualifies if the seen guard passes (mean paired seen-accuracy difference against matched random at least -2 points) and conflict accuracy is not below matched random (mean paired difference at least 0). Choose the qualifying dose with the highest mean joint held-out score; equal means: the lower dose. If none qualifies, report that and carry no dose forward. |
| **Fallback if pooled sd > 2.1** | The study uses 8 seeds and reports the effect size with its confidence interval as it is. No metric or design change after seeing results. |
| Secondary, descriptive: yes/no margin | Stage 6 saved only the chosen answers, so this cannot be computed for Stage 6 (or for the reused frozen reference). Stage 6b also saves the yes and no log-probabilities and reports the AUC of log p(yes) - log p(no) on compare_cc relevant edits. Predictions and all other scores are unchanged. |
| Exploratory diagnostics | compare_cc relevant-edit accuracy by true answer; count conflict accuracy for true counts 0-2 and 3+, with under- and over-counting errors. Chosen after looking at Stage 6 predictions. |
| Label distributions | Answer counts per template for every selected set, compared across arms, with the pool and with the dev eval set. |

---

# Version 4 (DRAFT, 2026-12-06; dev check fixed here, committed before any Stage 6c run). DEV / PILOT ONLY
**Status.** The dev check below is fixed now. Adopting option (a) for the test set, including changing the test-set primary metric, is NOT decided: it needs the project owner's decision after the dev check. Until then versions 1 to 3 stay in force for the test set. The test file is not opened, and no test scene or test seed is used. Reasons and alternatives: `docs/protocol_v4_options.md`.

Unchanged: `configs/shortcuts.yaml` (frozen), the test set, format `choice` at 224 px, the 3-point margin, the 2-point seen guard.

| Item | Definition |
|---|---|
| **Primary (under option a)** | Held-out conflict accuracy: plain accuracy on the original-image held-out questions whose what-if shortcut answer differs from the intended answer. |
| **Secondary** | Joint score on the paired held-out subset; overall conflict accuracy (count_cs and exists_cs, frozen shortcuts); plain held-out accuracy (all held-out questions); seen guard (plain accuracy on count_cs, exists_cs, compare_shape; at most 2 points below matched random). |
| What-if shortcuts | `configs/eval_shortcuts.yaml`, evaluator-only: the frozen rules drop_color and drop_shape applied to the left count term of a compare template. Not used in selection. |
| New dev held-out template | `compare_cx`: "Are there more red squares than blue objects?", signature `gt(count(fc(fs(S))),count(fc(S)))`. Same structure as compare_cs (one colour+shape count against one single-filter count, whose left term is the count_cs program) with a different signature. Absent from the dev pool; replaces compare_cc as held-out for this check. Built on the dev eval scenes (dev seed namespace, `e#####`); never test scenes or seeds. The Stage 6 and 6b dev files are not changed. |
| Items touched before training | The build reports, before any GPU run, how many dev held-out items each what-if rule changes (by rule and by intended answer, and how many have a valid paired edit). At least 150 conflict items are required; if fewer, `cx_questions_per_scene` is raised (maximum 4) before any run. |
| Arms, seeds, configuration | `matched_random`, `shortcut_aware` (dose 1.0), `sa_d030`; seeds 0 to 4; 400 examples, 1 epoch, lr 5e-5, batch 4, LoRA r=16: the Stage 6b training sets (hash checked) and settings. 15 runs plus the frozen model, all kept. |
| Evaluation | The 1500 Stage 6 dev originals of the seen templates, the `compare_cx` originals, and the images of their paired edits. The frozen model is rerun on this evaluation set. |
| Analysis (paired by seed) | Per-seed values; difference against matched random with its 95% t interval (df 4) and sign count; sd of the paired differences; item discordance psi on the conflict items. Paired detectable difference (80% power, alpha 0.05) for the primary at k = 5 and 8 seeds, at the dev item count and at the test item count; and the conflict items and test scenes needed for a 3-point margin, from the point estimate and the upper 95% bound of the paired sd. Test conflict items per scene come from the what-if rate measured on dev-scene `compare_cs` questions (23.87% in `reports/stage6b/followup.md`); the test file is not opened. |
| Dev reading rule | Dev support for transfer: the mean primary difference (shortcut_aware minus matched random) is at least 3 points, its 95% interval excludes 0, the seen guard passes, and (proposed addition) accuracy on the non-conflict held-out "yes" items is not more than 2 points below matched random (conflict items are all intended "no", so a bias toward "no" would look like a gain). Otherwise: not supported on dev. No metric or rule changes after seeing results. Dose 0.3 is reported on the same terms, descriptively. |
| Descriptive | AUC of log p(yes) - log p(no) on `compare_cx` relevant edits; accuracy by intended answer on conflict and non-conflict items; per-run differences from the matching Stage 6b run in seen accuracy and overall conflict accuracy (repeatability of the same training). |

---

# Version 4 (ACTIVE from 2026-12-07; fixed before any test-set run and before any GPU run of the test study)
**Status.** Supersedes the "DRAFT" status of the version 4 section above: option (a) is adopted for the test set by the project owner's instruction of 2026-12-07, after the Stage 6c dev check. Versions 1 to 3 stay in force except where this section changes them. The test study has NOT been run; it starts only after the owner approves this frozen text. The Stage 6c dev check did not meet its own reading rule (below); the owner adopted option (a) regardless, and this is recorded so it is not read as a dev confirmation.

**Dev check outcome that preceded this (Stage 6c, dev only, 5 seeds, `reports/stage6c/summary.md`).** Held-out conflict accuracy, difference against matched random: `sa_d030` +7.79 [-2.11, 17.68], `shortcut_aware` +9.56 [-2.76, 21.88]; sign counts 4/0/1 for both. Mean at least 3 points: yes. 95% interval excludes 0: no. Guards (seen, non-conflict yes): pass. Dev reading rule: not supported. Paired sd of `sa_d030` minus matched random: 7.97 points (4 df, 95% interval 4.78 to 22.91).

Unchanged: `configs/shortcuts.yaml` (frozen), format `choice` at 224 px, the 500 existing test scenes and their questions (never edited), the 3-point margin, model and LoRA settings.

| Item | Definition |
|---|---|
| **Primary (replaces the version 1 primary)** | Held-out conflict accuracy on `compare_cs`: plain accuracy on the original-image `compare_cs` test questions whose what-if answer differs from the intended answer (what-if rules `cmp_left_ignore_color`, `cmp_left_ignore_shape` in `configs/eval_shortcuts.yaml`, evaluator-only, applied to the left count term). |
| **Primary comparison** | `sa_d030` minus `matched_random`, paired by seed. `sa_d030` is the dose chosen by the version 3 dose-selection rule on Stage 6b. |
| **Secondary, labelled so** | `shortcut_aware` (dose 1.0) minus `matched_random` on the same primary metric. Reported with the same analysis; it does not decide success. |
| **Other secondaries (both comparisons)** | Joint score on the paired held-out subset; conflict accuracy on the trained templates (count_cs, exists_cs, frozen shortcuts); plain held-out accuracy (all `compare_cs` questions). |
| **Guards** | Seen guard: plain accuracy on count_cs, exists_cs, compare_shape, mean paired difference at least -2 points. Non-conflict "yes" guard: accuracy on `compare_cs` non-conflict items with intended answer "yes", mean paired difference at least -1 point. (The dev check used 2 points for the second guard; this is tightened by the owner.) |
| **Success** | For `sa_d030` minus `matched_random`: mean paired difference at least 3 points AND the 95% t interval (df k-1) excludes 0 AND both guards pass. Otherwise the result is "not supported", reported with the interval. No other outcome is called a success. |
| **Seeds** | k = 16 per arm, seeds 0 to 15, selection and training seed. Basis: the Stage 6c paired sd of 7.97 points (point estimate) gives a paired detectable difference of about 8 points at k = 16 only when the test has about 1000 scenes (8.2 points); at 500 scenes it is 10.1 points at k = 16 and 8 points is not reachable at any k. Planning table and the k = 12 and 20 columns: `reports/stage6c/test_study_plan.md`. The paired sd has 4 df, so the true detectable difference may differ: at the upper 95% bound of the sd (22.9) no k up to 16 or 20 reaches 8 points. Run order: all arms of one seed together, seeds in increasing order, in Kaggle sessions of at most 8 seeds. All runs are kept; no run is dropped or re-run, including after a crash (a crashed run is resumed from its saved files, never re-seeded). |
| **Arms and training** | `matched_random`, `sa_d030`, `shortcut_aware`. 400 examples, 1 epoch, lr 5e-5, batch 4, LoRA r=16 (Stage 6b/6c configuration). Dose and matched-label-quota construction as in version 3, applied to the main selection pool; a supply check before the first run stops the study (no silent change) if the pool cannot supply the d=1 examples. |
| **Test size** | The 500 existing test scenes are kept as they are. A further 500 scenes are generated with the frozen generator in the new seed namespace `test_ext` (scene ids `x#####`), content-distinct from every train, pool, dev and existing test scene, one question per template per scene, paired edits for each. The two parts are analysed pooled (1000 scenes). Generation reads no existing test item. The extension is built, hashed and committed (manifest) before any model is scored on any test scene. |
| **Evaluation** | Original images of all four templates and the images of the paired edits of the `compare_cs` questions, on the pooled 1000 scenes. The frozen model is evaluated once on the same items. |
| **Analysis** | Per-seed values; difference against matched random per seed; mean, 95% t interval (df 15), sd of paired differences, sign counts with exact sign test; item discordance psi on conflict items; the realised paired detectable difference from the observed sd and psi. Reported as it comes out; the margin, guards and metric are not changed after the results. |
| **Not changed after results** | The primary metric, the success rule, the guards, the arms, k, and the test scenes. If k or the test size turns out inadequate, that is reported as a limitation, not fixed by adding seeds or scenes after looking. |
| **GPU estimate (see plan)** | 3 arms, k = 16, 1000 test scenes: about 8.9 GPU-hours (0.171 h per run from timings measured on Stage 6c; eval item counts and the 0.5 h setup are ASSUMED), over at least two Kaggle sessions. |

**Addendum 2026-12-07 (before any model is scored on a test scene): test extension built.** `scripts/build_test_ext.py`, `configs/test_ext.yaml`, manifest `data/manifests/test_ext_manifest.json` (hashes reproduce on a second build). 500 scenes `x00000`-`x00499`, 2000 questions, 1591 with a valid paired edit, 3682 images, label audit from pixels: 0 mismatches. `compare_cs` questions: 500, of which 115 are conflict items (what-if answer differs; all intended "no"; 107 with a valid pair). With the dev-rate estimate of 119 on the existing 500 scenes, the pooled test has about 234 conflict items (existing part ASSUMED, not read). No existing test item was read.

---

# Version 4.1 (2026-12-07; amends version 4 before any test-study run, before any GPU run, and before any model scored a test scene)
**Reason: power.** At 1000 test scenes the paired detectable difference at k = 16 is 8.2 points (point estimate of the paired sd), above the roughly 7.8-point effect the dev check suggests (sa_d030 +7.79). At 2000 scenes it is 7.0 points. The owner therefore enlarges the test, and drops the secondary arm to pay for it. Planning numbers: `reports/stage6c/test_study_plan.md` (code-produced; item counts and CPU preparation hours ASSUMED).

**Changes to version 4** (everything not listed stays as in version 4):

| Item | Version 4.1 |
|---|---|
| Test scenes | 2000: the 500 existing scenes (unchanged, never edited) plus 1500 new scenes `x00000`-`x01499` (namespace `test_ext`, same generator, audit and hash check). The first 500 new scenes are those already built and committed (version 4 addendum; same seeds, same hashes); 1000 are added. Pooled analysis. Built and committed before any test scene is scored. |
| Arms | `matched_random` and `sa_d030` only. `shortcut_aware` (dose 1.0) is removed from the test study; it stays as dev evidence (Stage 6b, 6c). The "secondary, labelled so" row of version 4 is void. |
| Seeds | k = 16, unchanged (seeds 0 to 15). Two Kaggle sessions: seeds 0-7 (with the frozen-model run), then seeds 8-15. 2 arms x 16 seeds = 32 runs plus the frozen run; all kept, none re-run. |
| Training data (correction) | Version 4 said "main selection pool". That is wrong for this design: the main pool has a natural d=1 rate of 64% in count_cs (974 of 1514) and 25% in exists_cs, so matched random would already be d=1-rich and a dose of 30% would be below it. The test study trains on the same biased dev pool (consistency rate 0.95, `pool_r95`) and the same selection code as Stages 6b and 6c, 400 examples, 1 epoch, lr 5e-5, batch 4, LoRA r=16. Seeds 0 to 4 are the Stage 6b/6c training sets (hash checked); seeds 5 to 15 are built the same way. Dev-pool scenes are not test scenes. |
| Supply check | Before the first run the job checks, for every seed, that `shortcut_aware` can be built without a shortfall and that the d=1 examples available are at least 2 times those needed (as at the dev study rate). Any shortfall stops the job with an error naming the seed, template and counts; nothing is relaxed silently. |
| Note on seeds 0 to 4 | The dose was chosen on the dev results of these same training sets (version 3 rule), so seeds 0-4 are not independent of that choice. They are kept (the seeds were fixed in version 4); the primary analysis uses all 16, and the analysis also reports seeds 5-15 separately, descriptive. |
| Analysis | As version 4, with the 95% t interval at df 15 (2.131). Primary: `sa_d030` minus `matched_random`, success rule unchanged. |
| GPU estimate | About 12.1 GPU-hours in all (0.306 h per run, 11352 eval items per run ASSUMED): session 1 about 6.2 h, session 2 about 5.9 h, each including 1.0 h of CPU preparation (ASSUMED). |
| Expected power | Conflict items about 477 (ASSUMED from the dev rate 0.2387 per scene). Paired MDD 7.04 points at the point estimate of the paired sd (7.97), 5.47 at its lower 95% bound, and not reachable at its upper bound (22.9). Power at a true effect of 7.8 points: 0.875 (point sd), 0.981 (lower bound), 0.26 (upper bound). The sd has only 4 df, so these are planning numbers, not guarantees. |

---

# Version 4.2 (2026-12-07; amends version 4.1 before any test-study run, GPU run, or scoring of any test scene)
**Reason: independence from the dose choice.** The dose (`sa_d030`) was chosen on dev from the Stage 6b training sets of seeds 0 to 4. To avoid reusing those training sets in the test study, the primary uses fresh seeds.

| Item | Version 4.2 |
|---|---|
| Seeds | k = 16, **seeds 5 to 20** (selection and training seed). Seeds 0 to 4 are not run in the test study. Version 4.1's "seeds 0 to 15" and its separate seeds 5-15 report are void; all 16 seeds are the primary. |
| Sessions | Session 1: seeds 5 to 12 plus the frozen-model run. Session 2: seeds 13 to 20. Seed order, "all runs kept, none re-run" and the rule that a crashed run is resumed, never re-seeded, are unchanged. |
| Supply check (re-run for seeds 5-20) | Passed with no shortfall: d=1 available 480 for 160 needed (count_cs) and 240 for 80 (exists_cs), multiple 3.0 (required 2.0). Built by the same selection code; selections hashed in `data/manifests/stage7_manifest.json`. |
| **Limitation: d=1 overlap between seeds** | All seeds draw their 400 training examples from one dev pool that has only 720 d=1 examples (480 count_cs, 240 exists_cs), so the seeds' training sets are not independent. Measured on seeds 5-20 (`d1_overlap_between_seeds` in the manifest): `sa_d030` uses 72 d=1 examples per seed; two seeds share on average 9.7% of their d=1 examples and 5.1% of all their examples; 594 of the 720 d=1 examples are used by at least one seed. `matched_random` seeds share 4.1% of their d=1 examples and 4.3% of all examples (271 distinct d=1 examples). Because of this overlap the 16 seeds are not fully independent draws; the paired t interval treats them as independent and may be slightly too narrow. Reported as a limitation; no change to the analysis. |
| Not changed | Primary, success rule, guards, arms (matched_random, sa_d030), 2000 test scenes, training settings, GPU estimate (about 12.1 GPU-h in two sessions). |

**Test extension as built (2026-12-08, before any run).** 1500 new scenes `x00000`-`x01499` (namespace `test_ext`): 6000 questions, 4752 with a paired edit, 11004 images, label audit 0 mismatches; 332 compare_cs conflict items (all intended "no"), 303 with a pair. The first 500 scenes are byte-identical to the earlier 500-scene build. The planning figure of 477 conflict items over 2000 scenes (rate 0.2387 per scene, from dev) is ASSUMED; the new scenes give 0.2213 per scene, so the realised total is expected nearer 440-450, and the power figures in the plan are slightly optimistic. The existing 500 test scenes are not read to count them; the realised count is reported by the analysis. Nothing else changes.

---

# Version 5 (DRAFT, exploratory; 2026-12-09; the Stage 8a section is FINAL and committed before any Stage 8a GPU run, the Stage 8b section is committed before any Stage 8b run). DEV / PILOT ONLY
**Banner for every output: DEV / PILOT ONLY - NOT RESULTS.** The test set is never touched in Stage 8: no Stage 8 script, config or job reads a test split, the test_ext scenes or any test image (a test checks the source files).

**Reason.** Stage 7 (version 4.2, test study) did not support the primary: `sa_d030` minus `matched_random` on `compare_cs` conflict accuracy +1.128 [-0.007, 2.264], and matched random already reached 95.1% (frozen model 95.8%), so there was almost no room to improve. Stage 8 is an exploratory dev comparison of selectors on held-out templates where the frozen model leaves headroom. It has **no pass/fail rule** and no claim of a confirmed effect.

## Stage 8a: frozen-headroom check (fixed here, before it runs)
| Item | Fixed |
|---|---|
| Candidate templates (all four are scored and reported whether or not they qualify) | `compare_cx` (colour+shape count vs colour count), `compare_cc` (colour vs colour), `compare_cs` (colour+shape vs shape; DEV scenes only, so it is not the test split), `compare_cr` (colour count vs colour+shape count: the colour+shape term is on the RIGHT). All are outside `TEMPLATES` and outside the dev pool (checked from signatures). |
| Data | The 500 dev eval scenes, 2 questions per scene per candidate, originals only (no edit images), built by `scripts/build_stage8a.py` and hashed in `data/manifests/stage8a_manifest.json`. `compare_cx` is byte-identical to the Stage 6c evaluation set. Audit: 0 label mismatches from pixels. |
| Conflict items | A question whose evaluator-only what-if answer differs from the intended answer. Rules are in `configs/eval_shortcuts_s8.yaml`: left-term drop-colour / drop-shape for `compare_cx`, `compare_cs`; drop-colour on the left term for `compare_cc`; drop-colour / drop-shape on the **right** term for `compare_cr`. |
| **The `compare_cr` right-term rule is evaluator-only** | It only labels held-out conflict items. No selector, no pool builder, no training row, no training config and no selection config reads `configs/eval_shortcuts_s8.yaml`, `eval_shortcuts.py` or any `what_if*` field; `configs/shortcuts.yaml` (frozen) is unchanged. Tests check this. |
| **Qualification rule** | A template qualifies for Stage 8b only if the FROZEN model's held-out conflict accuracy is **<= 85%** and the template has at least **100** conflict items (a precision floor). Fixed before 8a runs; it is not changed after 8a. The 85% threshold is the owner's. |
| Report | `reports/stage8/headroom.{json,md}`: one row per candidate (4 rows): questions, conflict items, frozen conflict accuracy, frozen plain accuracy, non-conflict yes accuracy, qualifies. The owner chooses the Stage 8b templates from this table (the qualifying ones; the choice is logged). |
| Conflict direction, measured at build time (before any model) | `compare_cx`, `compare_cc`, `compare_cs`: all conflict items are intended "no" (226, 449, 211). `compare_cr`: all 162 conflict items are intended "yes", so for it the non-conflict guard is on intended "no" items. |
| Frozen-model scores for the model-based selectors | Same job, same forward pass, 14,400 selectable pool questions (count_cs, exists_cs): the loss on the true answer (mean cross-entropy over the answer token and `<|im_end|>`, the training loss per example) and the embedding (mean last-layer hidden state over the prompt tokens: image, question, generation prompt; answer tokens excluded). The embedding is stored after a fixed Gaussian random projection to 128 dimensions (seed 8, float16), so the file is small; selection uses L2 distance on the normalised projected vectors. Stored as `reports/stage8/pool_scores.npz` with its hash in the Stage 8b manifest. |
| GPU estimate (8a) | About 0.7 h: pool scoring 14,400 x 0.09 s = 0.36 h (per-item time ASSUMED from 0.068 s frozen choice scoring), candidates 3905 x 0.068 s = 0.07 h, setup 0.25 h (ASSUMED). |

## Stage 8b: selector comparison (committed before any 8b run; templates filled in from the 8a report)
| Item | Version 5 |
|---|---|
| Selectors | `plain_random` (random at the template shares, no label or bucket matching), `matched_random` (baseline; as in Stages 6b-7), `loss_hard_mining` (per (template, answer) cell the highest frozen-model loss), `diversity` (per cell k-center on frozen image+question embeddings), `d0_only` (negative control: SIFT's labels and object buckets with every eligible d=1 slot refilled by a d=0 example), `sift_d030`, `sift_d100`. Registry: `src/siftvqa/registry.py`; earlier selectors unchanged. |
| Same labels | Every selector except `plain_random` uses SIFT's label quota (per (template, answer) counts of `select_shortcut_aware` for that seed); `matched_random`, `d0_only` and the SIFT arms also match the object-count buckets. All share the same seeded base set for `compare_shape`. Budget exactly 400. |
| Pool, training | Biased dev pool `pool_r95`; 400 examples, 1 epoch, lr 5e-5, batch 4, LoRA r=16, 224 px, as Stages 6b/6c. Seeds 0 to 4 (the matched_random, sift_d030 and sift_d100 sets equal the Stage 6b/6c sets). |
| Evaluation | Originals only (no edit images): the seen templates (count_cs, exists_cs, compare_shape; 1500 questions) and the chosen held-out templates (about 970 questions each). |
| Metrics | Per chosen held-out template: held-out conflict accuracy. Also: conflict accuracy on the trained templates (count_cs with a shortcut applicable), plain held-out accuracy, and the guards (plain seen accuracy; non-conflict accuracy on the intended answer opposite to the conflict items) reported as flags, not as gates. |
| Analysis | Each selector minus `matched_random`, paired by seed: mean difference, 95% t interval (df 4), paired sd, sign counts. Effect sizes and intervals only: **no pass/fail, no multiplicity claim.** |
| Required report per arm | The d=1 rate of the selected set (overall and per template) and the overlap with `sift_d030`'s selection (share of identical examples, per template and overall), so the report shows whether `loss_hard_mining` or `diversity` recover SIFT's examples. |
| Repeatability | The `matched_random`, `sift_d030` and `sift_d100` runs on `compare_cx` are re-measurements of Stage 6c training sets; the difference to Stage 6c is reported. |
| GPU estimate (8b, extrapolated from Stage 6c: 120 s training, 0.086 s per eval item; setup ASSUMED) | 35 runs; per run about 130 s + items x 0.086 s: with 1 qualifying template (2470 items) 0.095 h, 3.3 h in all; 2 templates (3440 items) 0.118 h, 4.1 h; 3 templates (4410 items) 0.147 h, 5.1 h; plus 0.25 h setup per session. About 4.9 GPU-h with 8a for 2 templates. This is above the owner's 3 h target (see the decision log); two sessions. |

## Limitations (stated before any run)
1. **Qualification and measurement use the same 500 dev eval scenes.** Choosing templates by the frozen model's conflict accuracy on these scenes and then measuring selectors on them is a selection effect; Stage 8 is exploratory only. Any future confirmatory study must check headroom on dev scenes and measure on test scenes.
2. Dev templates differ in structure and in conflict direction; conclusions from them transfer to other templates (including `compare_cs`) only by assumption.
3. Five seeds: the paired sd has 4 df (95% interval about 0.6x to 2.9x of the estimate); intervals are wide and the d=1 examples overlap between seeds.
4. `loss_hard_mining` and `diversity` depend on the fp16 frozen model's scores (stored and hashed, so selection is reproducible); embeddings are randomly projected to 128 dimensions.
5. Items on one scene are not independent (two questions per scene per template).

## Stage 8b record (2026-12-09, committed before any 8b run)
- **Templates (owner decision after the 8a report):** `held_out_templates: [compare_cx]` in `configs/stage8.yaml`; it is the only candidate that met the rule fixed before 8a (frozen conflict accuracy 67.7%, 226 conflict items). `compare_cc` (94.2%), `compare_cs` (91.9%) and `compare_cr` (95.1%) do not qualify and are not run. The rule, threshold and candidate list are unchanged.
- **Evaluation:** 1500 seen-template originals + 986 `compare_cx` originals = 2486 items per run; no edit images. The `compare_cx` items are the Stage 6c set (the build asserts it).
- **Repeatability check:** seeds 0-4 of `matched_random`, `sift_d030` and `sift_d100` are the Stage 6b/6c selections (`matched_random`, `sa_d030`, `shortcut_aware`); `scripts/build_stage8.py` stops if any of them differs. The 8b report states this and gives the difference to the Stage 6c measurements of the same training sets.
- **GPU estimate (recomputed for one template):** 35 runs plus one frozen run at 2486 items. Per run 0.094 h (Stage 6c timings: 119 s training, 0.086 s per item) to 0.106 h (Stage 6b timings, 0.098 s per item); runs 3.3 to 3.7 h, frozen 0.06 h, setup 0.25 h per session (ASSUMED). About 3.9 to 4.3 h with two sessions; session 1 (frozen, seeds 0-2, 21 runs) 2.3 to 2.5 h, session 2 (seeds 3-4, 14 runs) 1.6 to 1.7 h. Above the 3 h target, accepted by the owner.
- **Descriptive diagnosis (dev, frozen model, not part of the study):** `reports/stage8/diagnosis.md` records why `compare_cx` has headroom; it changes no rule.

# Version 6 (ACTIVE from 2026-12-12, test study, confirmatory; drafted 2026-12-10). Approved by the owner on 2026-12-12 with margin 2.0 points and 2000 fresh test scenes; fixed before any Stage 9 GPU run and before any model scored a `test_ext2` scene.
**Banner for planning outputs: PROTOCOL v6 - planning numbers only.** The owner set the two open values (margin, number of test scenes) on 2026-12-12; nothing else changed against the draft. Planning numbers: `reports/v6_plan/plan.md` (script `scripts/plan_v6.py`); noise evidence: `reports/noise/MEMO.md`. Job `colab/stage9_test.py`, config `configs/stage9.yaml`, analysis `siftvqa/confirm.py` (committed before any run).
**Amended by version 6.1 (below) before any run: the success rule is margin 1.0, with 2.0 as a non-gating reference.**
**Amended by version 6.2 (below) before any run: 24 seeds (21-44), 72 training runs, four sessions.**

| Item | Version 6 |
|---|---|
| Question | Does `sift_d030` give higher conflict accuracy on the TRAINED templates than `loss_hard_mining`, the model-based selector that also finds d=1 examples? |
| **Primary** | Conflict accuracy on the trained templates (`count_cs` + `exists_cs`, frozen shortcut programs; the `all_with_a_shortcut` conflict items), `sift_d030` minus `loss_hard_mining`, paired by seed. Dose stays **0.3** as pre-registered (Stage 6b rule); `sift_d100` is exploratory only and never enters the primary. |
| Success rule | Supported only if ALL hold: (1) mean paired difference >= **2.0 points** (owner, 2026-12-12; dev estimate +2.43); (2) the two-sided 95% t interval (df 15) excludes 0; (3) guards: seen-template plain accuracy of `sift_d030` no more than 2 points below `loss_hard_mining`, and trained-template non-conflict (consistent) accuracy no more than 1 point below. Otherwise not supported. No other outcome is a claim. |
| Secondary 1 (replication, descriptive) | `sift_d030` minus `matched_random`, same primary metric; the estimate and its interval are reported against Stage 6b/7/8 (dev +2.24, Stage 7 trained conflict +1.97); no separate pass/fail. |
| Secondary 2 (exploratory) | Held-out `compare_cx` conflict accuracy on the test scenes, `sift_d030` minus `loss_hard_mining` and minus `matched_random`; raw conflict accuracy; effect sizes and intervals only. Any calibrated or AUC version is a further pre-declared exploratory secondary (owner rule: a metric validated only on the edit-image proxy is never primary; see the noise memo). |
| Arms | `sift_d030`, `loss_hard_mining`, `matched_random` (needed for secondary 1). Optional exploratory arm `sift_d100`: only if quota remains after the three arms; it changes nothing in the primary. |
| Seeds | 16 fresh seeds **21-36**, never used for any selection or training before (0-4 chose the dose, 5-20 were Stage 7). Sessions (planning split, `plan.md`): seeds 21-25 plus the frozen run, 26-30, 31-36. |
| Data | Fresh test scenes in a NEW namespace `test_ext2` (no scene ever scored by any model; content-distinct from every main, dev and `test_ext` scene by hash), **2000 scenes** (owner, 2026-12-12), built on CPU after approval (`scripts/build_test_ext2.py`, `data/manifests/test_ext2_manifest.json`: distinct by scene hash from every main, dev and `test_ext` scene, label audit 0 mismatches, never scored); the 500 existing test scenes are not read. Evaluation originals only (no edit images): `count_cs`, `exists_cs`, `compare_shape`, and 2 `compare_cx` questions per scene (9,936 items per run: repeated `compare_cx` questions on one scene are dropped). Realised conflict items: 1,703 on the trained templates (`count_cs` 1,230, `exists_cs` 473) and 982 on `compare_cx`. |
| Training | As Stage 7: biased dev pool `pool_r95`, 400 examples, 1 epoch, lr 5e-5, batch 4, LoRA r=16, 224 px. `loss_hard_mining` uses the stored frozen-model pool scores (`reports/stage8/pool_scores.npz`, sha256 `e379bb4e7e1450ff...`); selections for seeds 21-36 were built on CPU for planning: no supply shortfall; d=1 share of the 400 examples (mean): `sift_d030` 18.0%, `loss_hard_mining` 23.5%, `matched_random` 6.2%. |
| Logging | `--save-logprobs` ON (owner rule): yes/no margins for EVERY evaluation item are saved, so calibrated accuracy and AUC can be computed afterwards on the real conflict items. |
| Power (`plan.md`) | Seed noise from Stage 8 (paired sd of `sift_d030` minus `loss_hard_mining` 1.108 points, only 4 df, upper-95 3.19) plus item noise (disagreement rate psi 0.03 to 0.06, ASSUMED), 1,703 conflict items. P(95% interval excludes 0): at a true difference of 2.0, 0.97 or 0.82 (psi 0.03 or 0.06) with the point sd and 0.54 or 0.45 with the upper-95 sd. MDD 1.5 to 3.0 points. **P(both statistical conditions of the success rule, i.e. estimate >= 2.0 and interval excluding 0): at a true difference equal to the margin (2.0) this is at most 0.50 whatever the sample size; at 2.43 it is 0.80 or 0.74 (point sd) and 0.68 or 0.62 (upper-95 sd)**, before the two guards. The draft's power figures covered only the interval condition. The point sd rests on 5 dev seeds and is the optimistic case. |
| GPU estimate (`plan.md`; per-item and training times measured in Stage 7, 30 s load per run and 0.25 h setup per session ASSUMED) | 9,936 eval items, 0.281 h per run, 48 runs plus frozen: **about 14.3 h in three sessions** (seeds 21-25 with the frozen run 4.53 h, 26-30 4.46 h, 31-36 5.30 h). Optional `sift_d100`: about 16 more runs (about 4.5 h). |
| Analysis | Paired by seed: mean difference, paired sd, 95% t interval (df 15), signs, per-seed values, MDD from the observed paired sd; item-level paired report from saved predictions. All runs kept; no seed dropped. |
| Limitations stated before any run | (1) Dev sd for the planning rests on 5 seeds; (2) `loss_hard_mining` scores come from the fp16 frozen model on the dev pool; (3) `compare_cx` is a dev template used on test scenes and its headroom was selected on dev scenes; (4) d=1 examples overlap between seeds (two `sift_d030` sets share about 5% of their examples); (5) Stage 7 showed no effect of `sift_d030` over matched random on `compare_cs`; this study asks a different, pre-declared question and does not rescue that result. |

# Version 6.1 (2026-12-12; amends version 6 before any Stage 9 GPU run; no model has scored a `test_ext2` scene and no test run has started)
Reasons: the Stage 7 lesson (the test estimate on `compare_cs`, +1.13 [-0.01, 2.26], fell far short of its 3.0-point margin) and the expected shrinkage of an estimate taken from 5 dev seeds. With the 2.0 margin, a true gain equal to 2.0 would have met the rule's statistical conditions at most half the time. Only the success rule changes; question, arms, seeds, data, training, comparisons, guards and analysis pairing are as in version 6. Where this section differs from version 6 (success rule and power rows), this section holds.
| Item | Version 6.1 |
|---|---|
| Success rule | Supported only if ALL hold: (1) mean paired difference `sift_d030` minus `loss_hard_mining` >= **1.0 point**; (2) the two-sided 95% t interval (df 15) excludes 0 (lower bound above 0); (3) both guards of version 6 pass (seen-template plain accuracy no more than 2 points below `loss_hard_mining`; trained-template non-conflict accuracy no more than 1 point below). Otherwise not supported. |
| 2.0-point reference (pre-declared; **does not gate success**) | The effect and its interval are also reported minus 2.0. The result is called **"practically meaningful"** only if it is supported AND the lower bound of the 95% interval is >= 2.0. Otherwise it is not called that, whatever the point estimate. |
| Power (`reports/v6_plan/plan.md`; psi 0.03 and 0.06 ASSUMED; guards from the 5 dev seeds, independence ASSUMED) | P(success) with the point sd (1.108), dev-observed guards: at a true gain of 1.0: 0.44 / 0.27; 1.5: 0.80 / 0.56; 2.0: 0.97 / 0.82; 2.43: 1.00 / 0.94 (psi 0.03 / 0.06). With the upper-95 sd (3.19): 0.15 / 0.13; 0.32 / 0.27; 0.54 / 0.45; 0.72 / 0.62. With pessimistic guards (true guard difference 0, upper-95 sd) multiply by 0.88. The interval needs an estimate of about 1.1 to 2.1 points, so the 1.0 margin seldom decides. P("practically meaningful") is at most about 0.10 even at a true gain of 2.43. |

# Version 6.2 (2026-12-12; amends version 6.1 before any Stage 9 GPU run; no `test_ext2` scene has been scored by any model)
Reason: at the upper estimate of the paired seed sd (3.19 points), the chance of success with 16 seeds was too low. Versions 6 and 6.1 above stay as written; where this section differs from them, this section holds. The success rule of 6.1, the question, arms, data, training settings and guards are unchanged.
| Item | Version 6.2 |
|---|---|
| Seeds | **24 seeds, 21-44** (21-36 as before, their selections unchanged; 37-44 new and never used). **72 training runs** plus the frozen run. |
| Interval | Two-sided 95% t interval with **df 23** (t = 2.069). MDD uses t(0.80, 23) = 0.858. |
| Completeness (all or nothing) | Merging and analysis require all 72 runs **and** the frozen run, each exactly once, complete, on **one git commit and one fingerprint**, from an unmodified tree, scored on the same items. Otherwise they refuse and write nothing (`siftvqa/confirm.py` `validate`; `colab/stage9_test.py merge` and `analyse`). No partial result is read. |
| One commit across sessions | Every session cell checks out the same pinned commit, so a later push cannot split the study. A failed session is rerun on that commit. |
| Sessions | 4 sessions of 6 seeds (18 runs): 21-26 with the frozen run, 27-32, 33-38, 39-44. |
| GPU estimate | Measured in Stage 7: 121.5 s training, 0.0887 s per evaluation item, giving 0.28 h per run of 9,936 items. ASSUMED: 0.25 h setup per session. Session 1 5.54 h, sessions 2-4 5.30 h each, **21.4 h in all**. |
| Power (`reports/v6_plan/plan.md`, 16 -> 24 seeds; psi 0.03 / 0.06 ASSUMED; dev-observed guards) | Point sd 1.108: true gain 1.0: 0.44/0.27 -> 0.50/0.31; 1.5: 0.80/0.56 -> 0.85/0.62; 2.0: 0.97/0.82 -> 0.98/0.86; 2.43: 1.00/0.94 -> 1.00/0.96. Upper sd 3.19: 1.0: 0.15/0.13 -> 0.22/0.18; 1.5: 0.32/0.27 -> 0.45/0.36; 2.0: 0.54/0.45 -> 0.70/0.58; 2.43: 0.72/0.62 -> 0.86/0.76. **At the upper sd, power is still below 0.8 for true gains up to 2.0**, and more seeds cannot remove the item-noise part, which is common to all seeds. |

# Stage 8c: feasibility checks (written 2026-12-10, committed before any Stage 8c GPU run). DEV / PILOT ONLY
**Banner for every output: DEV / PILOT ONLY - NOT RESULTS (Stage 8c feasibility checks).** No test split, `test_ext` scene or test image is read; no CLEVR data, image, checkpoint or token is committed. Config: `configs/stage8c.yaml`; job: `colab/stage8c_checks.py`. Log-probs of every yes/no evaluation item are saved by default in this and every later job (owner rule, 2026-12-10; `--no-save-logprobs` turns it off).

## D1: CLEVR CoGenT frozen headroom (rules fixed here, before it runs)
| Item | Fixed |
|---|---|
| Data | Official CLEVR CoGenT v1.0 zip (`https://dl.fbaipublicfiles.com/clevr/CLEVR_CoGenT_v1.0.zip`, 24,719,655,191 bytes; the job stops if the host reports another size), read by HTTP range requests. Downloaded: the valA and valB scene and question JSONs, LICENSE.txt, COPYRIGHT.txt, and the images of the sampled items. **trainA is not downloaded** (only if a family qualifies, later). valB = condition B = the held-out composition; valA = condition A = in-distribution reference. Every downloaded file is recorded with URL, bytes and SHA-256 in `clevr_manifest.json`. CLEVR dataset licence CC BY 4.0, code BSD (README note); data stays in git-ignored `data/clevr` (Kaggle: `/kaggle/temp`). |
| Exact provider | `siftvqa/clevr.py` executes CLEVR functional programs on the scene graphs. It must reproduce the dataset answer; items where it does not are excluded and counted, and the job STOPS if more than 0.5% of family questions disagree (measured beforehand on 20,000 questions of each of valA and valB: 0 mismatches). |
| Question families (by program structure; plain filter chains only, no relate / same / union / intersect; yes/no answers only so single-token choice scoring applies) | `exist_f2` (exist over >= 2 filters), `cmp_L1_R1`, `cmp_L2_R1`, `cmp_L1_R2`, `cmp_L2_R2` (greater_than / less_than of two counts; L/R = left/right branch, 1 or >= 2 filters), `eq_compound` (equal_integer with a branch of >= 2 filters). All six are reported whether or not they qualify. Count answers are excluded (answers up to 10 are not single tokens). |
| What-if shortcut (evaluator-only) | Every filter node of every branch is dropped one at a time and the program re-executed. An item is a **conflict item** if any such what-if answer differs from the intended answer. The what-if labels are never used by a selector, a pool or training. |
| Sample | Seeded (seed 0), per family and split: valB up to 200 conflict + 100 non-conflict items, valA up to 100 conflict + 60 non-conflict. Plain accuracy is therefore stratified, not representative; the rule uses conflict accuracy. Measured availability in full valB: conflict items `exist_f2` 504, `cmp_L1_R1` 54, `cmp_L2_R1` 181, `cmp_L1_R2` 154, `cmp_L2_R2` 1268, `eq_compound` 643; so `cmp_L1_R1` cannot reach the 100-item floor in CLEVR valB. |
| Model, scoring | Frozen Qwen2.5-VL-3B-Instruct, choice scoring, fp16, **resolution 224** (images resized to 224 x 224, as for the synthetic runs), same prompt suffix (`Answer with only yes or no.`). No training. |
| Qualification rule | Same as 8a: a family qualifies only if the frozen model's valB conflict accuracy is **<= 85%** AND the valB sample has **>= 100** conflict items. Not changed after the run. |
| Report | `clevr_headroom.{json,md}`: per split and family: items, conflict items, plain %, conflict %, non-conflict accuracy by intended answer, share of "yes" predictions, qualifies. |

## D2: second-model fit check (SmolVLM2)
| Item | Fixed |
|---|---|
| Model | `HuggingFaceTB/SmolVLM2-2.2B-Instruct`, revision `be92141c8d0ceb98596a923c308ac2bbb4a7c466` (Apache-2.0; fp32 weights on the hub, 2.25 B parameters), loaded in fp16 under the pinned transformers 5.22.1 / peft 0.21.2. Fallback PaliGemma 2 3B (`google/paligemma2-3b-pt-224`) is NOT run by this job; it is used only if the owner decides after the report. |
| Interface | `siftvqa/models/base.py` `ModelAdapter` (`describe`, `load`, `train`, `predict`) and `siftvqa/models/smolvlm2.py`. Qwen code is not refactored. |
| Resolution | 384 px, the vision tower's native tile, image splitting off (81 visual tokens per image). This differs from the 224 px used for Qwen because this processor does not interpolate position embeddings; stated as a difference, not tuned. |
| Prompt / answer tokens | The chat template ends with `Assistant:`; candidate forms include leading-space variants (` yes`, ` no`, ` 3`); every candidate must have a single-token form or the job raises. Training target ` <answer><end_of_utterance>`, loss on those tokens only. |
| LoRA | r=16, alpha 32, dropout 0.05 on the language model's attention and MLP projections only (regex; vision tower and connector frozen, checked), fp32 adapters on the fp16 base, fp16 loss scaling. |
| What is measured | (1) fp16 load and finite logits on 32 items (if not finite: recorded, one retry in fp32); (2) frozen choice-scoring on the Stage 8 evaluation set (1500 seen-template items + 986 `compare_cx` items): seen plain accuracy, trained-template conflict accuracy, held-out `compare_cx` conflict accuracy, seconds per item; (3) one LoRA run (sift_d030, seed 0, 400 examples, batch 4, lr 5e-5, 100 steps): losses finite, seconds per step, peak GPU memory; (4) the same evaluation after training. A stage that raises is recorded as failed with its error (that is the result), not retried silently. |
| Reading | Descriptive "does it fit": no pass/fail on accuracy. Headroom is read against the 85% frozen-conflict rule only as information. |

## Stage 8c GPU estimate (ASSUMED parts marked)
Qwen frozen scoring 0.068 s per item (measured in 6c); about 2,325 CLEVR items = 0.04 h; image fetch about 440 MB (ASSUMED 0.1 h); model load 0.03 h; setup 0.25 h per session (ASSUMED). SmolVLM2: weight download about 9 GB (ASSUMED 0.1 h), load 0.05 h, 2,486 items at an ASSUMED 0.07 s = 0.05 h twice, 100 LoRA steps at an ASSUMED 1.5 s = 0.04 h. Expected about 1.0 h in one session; worst case (fp16 not finite, fp32 retry) about 2 h; cap 4 h.

## Stage 8c amendment 1 (2026-12-10; written and committed BEFORE the code change and before any further Stage 8c GPU run)
**First Stage 8c session (commit 6db0dc2), recorded as run:** D1 completed. Frozen Qwen2.5-VL-3B-Instruct, valB conflict accuracy 98.15 to 100% in all six families, so **no family qualifies under the rule fixed above; the D1 verdict is a negative feasibility result and is FINAL.** The executor disagreed with the dataset answer on 0 of 12,534 family questions. D2 stopped at `load_frozen` with `ImportError: Package num2words is required to run SmolVLM processor`: a missing setup package, not a model result (no weights were downloaded). Measured in that session: D1 wall time 390 s, 0.0743 s per Qwen eval item, 753.5 MB of images (the estimate above said about 440 MB).
| Item | Amendment |
|---|---|
| Setup fix (not a protocol change) | `num2words==0.5.14` is added to `requirements-gpu.txt`; the `smolvlm` and `all` commands check that `num2words` and `torchvision` import before any download, data build or GPU work, and stop with the missing names. |
| **D3 (new): SmolVLM2 frozen headroom on CLEVR CoGenT** | The same CLEVR valA/valB sample as D1 (same seed 0, same caps, same six families, same items), the frozen SmolVLM2 adapter at its native **384 px**, choice scoring, fp16 (or the fp32 fallback recorded by D2), the same rule: valB frozen conflict accuracy **<= 85%** AND **>= 100** conflict items. It runs **only if `load_frozen` succeeds**, directly after the frozen SmolVLM2 evaluation and before the LoRA stage (it needs the frozen weights). A D3 failure is recorded and does not stop D2. The images are downloaded again in that session (same files, hashes recorded). |
| What D3 can and cannot say | **The Qwen D1 verdict is final and D3 cannot change it.** No family is added or redefined after the D1 result. D3 only tests whether CLEVR leaves headroom for a second model family; a family that qualifies for SmolVLM2 would be a separate, later decision of the owner and would need its own protocol text. |
| Command layout | `python colab/stage8c_checks.py smolvlm --out $O` runs D2 then D3 (D1 skipped); `all` runs D1, then D2 and D3. |
| Outputs | `smolvlm_clevr_headroom.{json,md}`, `smolvlm_clevr_preds.json` (answers and yes/no log-probs, not committed), banner as above. |
| GPU estimate for the `smolvlm` run (measured vs ASSUMED) | Setup and data checks 0.25 h (ASSUMED); CLEVR JSON and image fetch about 0.06 h (measured upper bound: D1's 390 s wall time included this fetch plus Qwen load and 2,325 scored items); SmolVLM2 weight download about 9 GB 0.1 h (ASSUMED), load 0.05 h (ASSUMED); frozen Stage 8 evaluation 2,486 items at an ASSUMED 0.07 s = 0.05 h; D3 2,325 items at an ASSUMED 0.07 s = 0.045 h; LoRA 100 steps at an ASSUMED 1.5 s = 0.04 h, reload 0.05 h, post-training evaluation 0.05 h. Expected about 0.8 to 0.9 h; worst case (fp16 not finite, fp32 retry) about 1.7 h; cap 4 h. |

# Stage 9s (ACTIVE from 2026-12-13, approved by the owner). SmolVLM2 exploratory dev run. DEV / PILOT ONLY
Approved by the owner on 2026-12-13 (drafted 2026-12-12); `configs/stage9s.yaml` is set to `active: true` (the job refuses a real run while it is false). Nothing in it has been run yet.
| Item | Rule |
|---|---|
| Question | Descriptive: does the selector ordering seen with Qwen on the trained templates look similar with a second model family? |
| Model | SmolVLM2-2.2B-Instruct, revision `be92141c8d0ceb98596a923c308ac2bbb4a7c466`, 384 px, fp16, the adapter and LoRA modules of Stage 8c (r=16). |
| Arms and seeds | `matched_random` (baseline), `loss_hard_mining` (SmolVLM2's own losses), `sift_d030`, `loss_hard_mining_qwen` (the Qwen-mined Stage 8b set, extra arm); seeds 0-2. The frozen model once. |
| Training | 400 examples, dose 0.3 for `sift_d030`, 1 epoch, batch 4, lr 5e-5, 100 steps; seed set before the LoRA layers are created. `matched_random`, `sift_d030` and `loss_hard_mining_qwen` are the committed Stage 8b training sets. |
| Pool scoring (owner, 2026-12-12) | Before training, the frozen SmolVLM2 scores every selectable pool question (`count_cs`, `exists_cs` of `pool_r95`, the questions Qwen scored in Stage 8a): mean cross-entropy of the true answer's target tokens (answer + end token), no training. `loss_hard_mining` is then selected per (template, answer) cell exactly as in Stage 8b. Scores and selections are saved in the job output. |
| Evaluation | The Stage 8 dev set (1,500 seen-template and 986 `compare_cx` originals). Yes/no log-probs of every item saved. No test, `test_ext` or `test_ext2` scene is read. |
| Report | Trained-template conflict accuracy, seen-template plain accuracy (guard, 2 points) and `compare_cx` non-conflict "yes" accuracy (guard, 1 point, as in Stage 8b), each arm minus `matched_random` paired by seed with 95% t intervals (df 2). Guards are flags. **No pass/fail, no success claim.** |
| GPU estimate (measured in Stage 8c unless marked) | Pool scoring 14,400 questions at an ASSUMED 0.09 s = 0.36 h; per run 123 s training + 2,486 items at 0.105 s + load about 4 s = about 390 s, 12 runs 1.30 h; frozen run with first download/load 0.08 h; setup 0.25 h (ASSUMED). **About 2.0 h in one session.** |

# Stage 9 exploratory addendum: bias-free compare_cx (written before computing; 2026-12-13)
Every `compare_cx` conflict item is intended "no", so plain accuracy rewards a model that leans towards "no". Version 6 allows a calibrated or AUC version as a further exploratory secondary but did not define it; this section does. **It was written after the Stage 9 plain `compare_cx` accuracy had been seen (commit `188c20f`), and before any AUC or margin statistic was computed.**
| Item | Rule |
|---|---|
| Status | **Exploratory only. No pass/fail. It cannot change the Stage 9 success result or any claim.** No GPU and no new model scoring. |
| Score | `yes_minus_no` from the saved `logps` files of Stage 9. |
| Labels | Intended answers of the `test_ext2` items, rebuilt with `scripts/build_test_ext2.py`; refuse if the rebuilt questions do not match the hash in `data/manifests/test_ext2_manifest.json`. Conflict flags: each run's `held_out_conflict_items`. |
| Measure A | Per run, ROC AUC over ALL `compare_cx` items (intended yes against intended no). A uniform shift towards "no" does not change it. |
| Measure B | Per run, AUC of `compare_cx` non-conflict intended-yes items against conflict items (all intended no): does the model rank a real "yes" above a shortcut-trap "no"? |
| AUC | Rank formula, ties counted as half. Reported x 100 (points; 50 = chance). |
| Report | For each measure: per-arm mean and sd, per-seed values, the frozen value, and paired differences `sift_d030` minus `loss_hard_mining` and minus `matched_random` (mean, paired sd, 95% t interval with df 23, signs). Also the share of "yes" predictions on `compare_cx` per arm. No multiplicity correction. |
| Completeness | All or nothing, as `confirm.validate`: all 72 runs plus the frozen run, commit `917df5d`, one fingerprint; else refuse and write nothing. |
| Provenance check | `logps` files carry no commit, so each is tied to its run: the saved predictions and the rebuilt labels must reproduce the run's `compare_cx` accuracies and per-item flags, and the sign of the margin must agree with the prediction. Margins are stored rounded to 4 decimals: \|`yes_minus_no`\| < 0.001 agrees with either prediction, the number of items in that band is reported per run (expected near 0), and only a disagreement outside the band refuses. |
