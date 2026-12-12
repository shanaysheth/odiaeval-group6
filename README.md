# OdiaEval — Hate-Speech Detection (Group 6)

Reproduction of the IndicAlign / IndicBERTv2 Odia hate-speech benchmark, plus diagnostics
on what the benchmark actually measures.

**Course:** NLP, Prof. Manoranjan Dash
**Group 6:** Shanay Sheth (lead), Riya Lodha, Neil Sonavne, Aryan Daga

**Final report:** [`report/Group6_OdiaEval_Report.pdf`](report/Group6_OdiaEval_Report.pdf)
(LaTeX source in [`report/latex/`](report/latex/)) · **Slides:** [`presentation/`](presentation/)

---

## Result

| Metric | Value |
|---|---:|
| **Macro-F1 (held-out MT test split)** | **90.02** |
| Target | 90.94 (±2) |
| Difference | −0.92 — within band |
| Accuracy | 90.02 |
| HATE precision / recall / F1 | 89.67 / 90.39 / 90.03 |
| Confusion [[TN,FP],[FN,TP]] | [[1671, 193], [178, 1675]] |

Splits: **30,336 train / 3,793 validation / 3,717 test** (37,846 total, balanced at
18,923 per class).

### Native Odia test set

Same frozen model, run once on the course's native set: 1,034 YouTube comments, 10 labelled
hateful. Label mapping (`hateful` → HATE) and bootstrap were fixed before predicting.

| Metric | MT held-out | Native Odia |
|---|---:|---:|
| Accuracy | 90.02 | 89.17 |
| **Macro-F1** | **90.02** [89.0, 91.0] | **51.22** [47.9, 54.9] |
| HATE precision / recall / F1 | 89.67 / 90.39 / 90.03 | 4.5 / 50.0 / 8.2 |

**Translationese gap (macro-F1, MT − native): +38.80 points**, 95% CI [+35.0, +42.2].

Most of that is prevalence, not the model. The native set is 1% HATE against 50% in the
MT split, and macro-F1 falls with prevalence alone:

- the false-positive rate is **identical** on both sets (10.4%); **recall halves**
  (90.4% → 50.0%);
- the MT model's own error rates, scored at native prevalence, would already give 54.47;
  35.5 of the 38.8 points appear with no change in behaviour;
- balanced accuracy, which ignores prevalence, drops 90.02 → 69.78: a **~20-point gap**.

86% of the native set is romanized rather than Odia script, which the model never saw in
training; it flags Odia-script comments about twice as often as romanized ones. Details,
the sensitivity mapping (`hateful` + `offensive`), and caveats are in report §5.

### Diagnostics

| Finding | Value |
|---|---:|
| Character n-gram + logistic regression baseline | 83.21 macro-F1 |
| IndicBERTv2 contribution over that baseline | +6.81 |
| Question-mark rate gap between HATE and NON_HATE | 24.9 pts |

~92% of the benchmark score is reachable without modelling Odia at all, and the teacher's
labels correlate strongly with sentence form. See `report/` for the full analysis.

---

## Pipeline

| Stage | Script | In → Out |
|---|---|---|
| 1 Acquire — stream 3 IndicAlign configs, prune 31 columns to 4 | `build_dataset.py` | → 138,032 |
| 2 Extract — turn-0 prompts, quality gates | `build_dataset.py` | 138,032 → 137,954 |
| 3 Label — RoBERTa teacher over English prompts | `build_dataset.py` | 137,954 scored |
| 4 Filter — p≥0.90 HATE, p≤0.05 NON_HATE | `build_dataset.py` | → 123,833 |
| 5 Dedup — normalised exact match | `build_dataset.py` | → 104,061 |
| 6–7 Balance + hash-based split | `build_dataset.py` | → 37,846 |
| 8 Fine-tune IndicBERTv2, select on val macro-F1 | `finetune.py` | 90.02 test macro-F1 |
| 9 MT diagnostics | `analysis.py` | — |
| 10 Native evaluation + gap | `native_eval.py` | 51.22 native macro-F1 |
| 11 Gap decomposition (post-hoc) | `native_gap_decomposition.py` | prevalence vs. behaviour |
| 12 Native training, CV-selected (extra) | `nv2_1_cv.py`, `nv2_2_final.py`, `nv2_3_test.py` | `artifacts/native_v2/` |
| 13 Native training, Task 1 recipe (official Step 3) | `nv3_task1_recipe.py` | 49.76 native macro-F1 |
| 14 Hateful-class augmentation (extra) | `nv4_augment.py` | 49.39 native macro-F1 |

Pinned artefacts:

- Dataset — `ai4bharat/indic-align` (`Toxic_Matrix`, `HHRLHF_T`, `Dolly_T`)
- Teacher — `facebook/roberta-hate-speech-dynabench-r4-target`
- Student — `ai4bharat/IndicBERTv2-MLM-only`

---

## Running it

```bash
pip install -r requirements.txt
./run_all.sh
```

Or stage by stage:

```bash
cd src
python build_dataset.py    # ~15 min (13 min is network)
python finetune.py         # ~27 min on a T4
python analysis.py         # ~1 min
```

**Where files go.** `src/paths.py` picks the working directory automatically: Google Drive
on Colab, `./work/` elsewhere. Override with `ODIAEVAL_ROOT`:

```bash
export ODIAEVAL_ROOT=/home/nlp/Group6_HateSpeech/work
```

**Resuming.** Every stage checks for its output first and skips if present, so re-running
is cheap. The teacher scoring pass checkpoints every 100 batches and resumes mid-way.

**Native evaluation.** The native set belongs to the course and is not in this repo.
Place it at `$ODIAEVAL_ROOT/native/05_hate_speech_groups_6_7.jsonl`, then:

```bash
cd src
python native_eval.py               # frozen checkpoint, both label mappings, bootstrap CIs
python native_gap_decomposition.py  # needs only artifacts/, no model or data
```

`native_eval.py` names its columns explicitly; `analysis.py`'s older auto-detecting
harness (section D) picks the wrong columns on this file and should not be used for it.

---

## Training on native data (Step 3)

Fine-tuning IndicBERTv2 on the course's native training split with the Task 1 recipe
(LR 2e-5, batch 32, 5 epochs, max length 256, AdamW wd 0.01, 10% warmup, best-validation
checkpoint) and scoring the native test set once:

| Run | Native test macro-F1 |
|---|---:|
| Step 1 model, no native training (Step 2) | 51.22 |
| **Step 3: native training, Task 1 recipe** (seeds 42, 43, 44) | **49.76** (identical on all three seeds) |
| Hateful-class augmentation | 49.39 |

All three Step 3 seeds predict no HATE on the test set, so the score equals the
majority-class floor. The native training split has only 47 hateful comments, 42 from
annotator A and 5 from annotator B, so the model has almost nothing to learn the class
from. Seed outputs are in `artifacts/native_v3/`, `artifacts/native_v3_seed43/` and
`artifacts/native_v3_seed44/`. To reproduce another seed:

```bash
cd src
NV3_SEED=43 python nv3_task1_recipe.py
```

The training seed changes; the train/validation split stays at seed 42. The full write-ups
are `report/Group6_OdiaEval_Report.pdf` (final), plus the earlier notes in `report/*.md`.

---

## Correctness measures

These exist because each one guards a failure that would silently invalidate the result.

- **Teacher orientation asserted at load**, plus a canary before the scoring pass. An
  inverted `id2label` would poison all 138k labels with no visible symptom.
- **Deduplication before splitting**, with an assertion that no `dedup_group` spans two
  splits. Near-duplicates across the train/test boundary inflate scores.
- **Split membership is `sha256(seed:dedup_group)`** — a pure function of a stable id, so
  adding rows never moves existing rows.
- **The English prompt never enters a training tensor.** The dataset class holds only
  `text_ory` and `label`. Since labels derive from the English text, a model given it
  would score near-perfectly while learning no Odia.
- **Softmax in fp32** even under a fp16 forward pass, with probabilities rounded to 6dp
  before thresholding, so GPU non-determinism cannot flip rows across the 0.90 boundary.
- **Model selection on validation only.** The test split is read once, at the end, from
  the reloaded best checkpoint.
- Seed 42 for `random`, `numpy`, `torch`, and split assignment.

---

## Environment

Google Colab, Tesla T4 (16 GB). `torch` 2.11.0+cu128, `transformers` 5.16.1, `datasets`
4.0.0, `pyarrow` 18.1.0. See `requirements.txt`.

Compute: ~13 min acquisition, ~1.5 min teacher scoring (138k rows), ~27 min fine-tuning.

---

## Limitations

- Deduplication is normalised exact-match, not MinHash/LSH — paraphrases survive. A
  deliberate simplification under time constraint.
- Step 1 (benchmark reproduction) is a single seed and a single run, so it has a bootstrap interval but no seed variance. Step 3 was run on three seeds.
- One dataset variant; no source-matched ablation.
- Human agreement (κ) not measured. The teacher's labels are unvalidated against human
  judgement, and no native comment was labelled by both annotators, so κ cannot be computed there either.
- The HATE class is nearly absent from `Dolly_T` (65 of 2,551), so per-source results for
  that subset are not meaningful.
- The native set has 10 hateful comments and a single annotator; script, domain, and
  label-definition shifts are confounded in the gap. The prevalence decomposition is
  post-hoc.

---

## Credits

Three design decisions were adopted from Group 7's Task-1 specification, shared with us by
their group lead: hash-based split assignment, dedup-before-split as a leakage guard, and
a teacher canary before the scoring pass. The implementation here is our own; the
reasoning behind those three choices is theirs. Group 7 also first documented the
question-form labelling artefact in their data card; we reproduced it independently and
quantified it on our own splits.

Our independently built corpus (18,923 rows per class) matched theirs (18,636) to within
1.5%.

## References

- IndicAlign — https://aclanthology.org/2024.acl-long.843/
- IndicBERTv2 — https://aclanthology.org/2023.acl-long.693/
- Weak-label teacher (Dynabench R4) — https://aclanthology.org/2021.acl-long.132/
