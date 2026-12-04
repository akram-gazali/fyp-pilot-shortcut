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
