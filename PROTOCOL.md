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
