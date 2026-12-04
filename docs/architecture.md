# Plug-in architecture (design only; refactor planned for the week after this one)
2026-12-04. One framework for comparing training-example selection strategies under shortcuts, across datasets and VLMs.
SIFT (select where intended program p and shortcut q disagree, d=1) is one `Selector`.

```
DatasetAdapter ──examples──▶ ShortcutProvider ──scored pool──▶ Selector ──ids──▶ ModelAdapter ──predictions──▶ Evaluator ──JSON──▶ ReportGenerator
      └──────────────────────── eval examples + paired edits ─────────────────────────┘
```

## Shared records
- `Example`: `qid, scene_id (group), image, question, answer, template, signature, program?, meta` (e.g. `n_objects`).
- `ShortcutScore`: `qid, shortcut answers {name: answer}, d ∈ {0,1}, confidence` (1.0 for exact providers).
- `Predictions`: `{key: normalised answer}`, keys = qid or edited-scene id.

## Interfaces

| Interface | Methods | Current code | Gap to close |
|---|---|---|---|
| `DatasetAdapter` | `splits() -> {train, pool, dev, test}`; `paired_edits(split) -> records or None`; `render(scene_id)`; `manifest()` | `scene.py`, `templates.py`, `splits.py`, `edits.py`, `devdata.py`, `gen_pool.py`, `build_splits.py`, `build_dev.py` | Logic sits in scripts; paths are hard-coded. CLEVR/CoGenT: map their programs to `dsl.py`; no scene editing for GQA, so `paired_edits` may be None |
| `ShortcutProvider` | `score(example) -> ShortcutScore`; `describe()` (hashable definition) | `shortcuts.py` + `configs/shortcuts.yaml` (exact, program-based) | Wrap as `ProgramShortcutProvider`; a learned provider returns answers from a weak model, with confidence |
| `Selector` (registry) | `select(pool, scores, quota, seed) -> ids, info`; `@register("name")`; `needs_scores`, `needs_model` | `selectors.py`: `run_all_arms` wires four functions by hand | Registry; shared base and quota moved into a `SelectionPlan`. Entries: matched random, random, difficulty (proxy now, loss-based later: `needs_model`), diversity, shortcut-aware, d=0-only control |
| `ModelAdapter` | `load(trainable)`; `train(examples, cfg, seed) -> log`; `predict(items, method) -> Predictions`; `describe()` | `colab/stage4_feasibility.py` (`load_model`, `add_lora`, `train_steps`, `predict`), `formats.py`, `train_utils.py` | Move into `siftvqa/models/qwen25vl.py`; a second family implements the same four methods, including its own prompt and answer-candidate tokens |
| `Evaluator` (plug-ins) | `name`; `required_keys(examples, edits)`; `evaluate(examples, edits, preds) -> dict or None` | `vlm_eval.py`: `plain_accuracy_report`, `joint_report`, `conflict_report` | Common signature and registry; null when not applicable (e.g. no shortcut, no edits) |
| `ReportGenerator` | `collect(result_dir)`; `analyse()`; `render() -> markdown` | `variance.py`, `make_pilot_report.py`, `make_stage*_summary.py` | One generator reading a common run-record schema; stage scripts retired |

## Run record (what every run writes)
`BANNER, fingerprint, dataset manifest hashes, shortcut provider description, selector + seed, selected d=1 rates, model adapter, training log, metrics by evaluator, per-item joint correctness, env, git commit`.
`colab/stage6_variance.py` already writes most of this; it is the template for the schema.

## Rules the interfaces must enforce
1. A held-out signature never enters train, pool or the selected set (checked in the runner, not in each plug-in).
2. Only the choice of examples differs between selectors: same pool, size, template and label quota, shared base, seeds.
3. Dev and test are separate splits; the runner refuses to score `test` without an explicit protocol-version flag.
4. Every pool and selected set logs its actual d=1 rate. Runs are never dropped or overwritten.

## Refactor order (next week)
1. `Example`/`ShortcutScore` records and `ProgramShortcutProvider`. 2. Selector registry (add `random`, `d0_only`). 3. Evaluator registry. 4. Synthetic `DatasetAdapter`. 5. `ModelAdapter` for Qwen. 6. Report generator.
Each step keeps the Stage 1-6 data hashes unchanged (existing tests are the guard).
