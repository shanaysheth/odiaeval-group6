# Native Odia Training — Group 6 (Hate speech)

**Model:** `ai4bharat/IndicBERTv2-MLM-only`, loaded fresh from the Hugging Face Hub and fully fine-tuned on the Native Odia train file only. No earlier fine-tuned checkpoint and no benchmark (IndicAlign / MT) data were used.
**Group:** 6 **Task:** Native Odia hate speech (neither / offensive / hateful)

Code: `src/nv2_common.py`, `src/nv2_1_cv.py` (cross-validation), `src/nv2_2_final.py` (final training), `src/nv2_3_test.py` (single test evaluation).
Results: `artifacts/native_v2/` (`cv_results.json`, `final_train.json`, `test_results.json`, plus console logs).

## Protocol

- Every decision below was fixed before any model output was seen (see the header of `nv2_common.py`).
- Settings were selected by 5-fold stratified cross-validation on the train file only. We did not use a single validation split because it would hold only about 9 hateful rows.
- The test file is opened by `nv2_3_test.py` alone. It ran once, after the final models were saved, and refuses to run a second time.
- Decisions use argmax. There is no threshold tuning anywhere, and the test labels played no part in model selection or early stopping.

## Training settings

| Setting | Value |
|---|---|
| Label scheme | 3-class (selected by CV over {3-class, binary}) |
| Learning rate | 3e-5 (selected by CV over {2e-5, 3e-5}) |
| Epochs | 8 (selected by CV over 1–10; linear schedule spans 10 epochs, training stops at 8) |
| Batch size | 32 |
| Max sequence length | 96 (99th percentile of train token lengths; 0.75% of rows truncated) |
| Optimiser | AdamW, weight decay 0.01, 10% warmup, linear decay, gradient clip 1.0 |
| Loss | class-weighted cross-entropy, weights sqrt(N / (K · count)) |
| Precision | fp16 autocast, RTX A4500 |
| Final system | 3 seeds (42, 43, 44) trained on all 1,590 rows; class probabilities averaged |

## Data counts

| Split | Rows | neither | offensive | hateful |
|---|---|---|---|---|
| Train file | 1,590 | 1,422 | 121 | 47 |
| Each CV fold: train / validation | 1,272 / 318 | ≈1,137 / ≈285 | ≈97 / ≈24 | ≈38 / 9–10 |
| Final training (all rows) | 1,590 | 1,422 | 121 | 47 |
| Native test (unchanged) | 1,034 | 991 | 33 | 10 |

Exact per-fold counts are in `cv_results.json`. Train and test share no IDs and no texts.

## Cross-validation (train file only)

| Scheme | LR | Best epoch | CV macro-F1 (HATE = hateful), mean ± sd |
|---|---|---|---|
| 3-class | 2e-5 | 9 | 56.91 ± 4.99 |
| **3-class** | **3e-5** | **8** | **60.31 ± 4.37** |
| binary | 2e-5 | 8 | 57.77 ± 8.72 |
| binary | 3e-5 | 10 | 56.47 ± 5.55 |

## Native test results (evaluated once)

| Metric | Ensemble | Per-seed mean ± sd |
|---|---|---|
| Macro-F1, HATE = hateful (primary) | 49.76 | 52.52 ± 4.83 |
| Macro-F1, HATE = hateful + offensive | 62.39 [95% CI 55.8–68.5] | — |
| 3-class macro-F1 | 39.31 [95% CI 35.4–43.4] | 40.71 ± 3.93 |
| Majority baseline (all NON_HATE), primary | 49.76 | — |

For comparison, the benchmark-trained model from the earlier native evaluation scored 51.22 (primary) and 53.62 (hateful + offensive).

## Findings

1. **Native training helps detect abusive content, but not the "hateful" class specifically.** On the hateful + offensive mapping, macro-F1 rose from 53.62 to 62.39. On the primary mapping, the ensemble predicted no test row as hateful: 5 of the 10 hateful test rows were labelled offensive and 5 neither.
2. **The two annotator IDs in the train file use "hateful" very differently.** One ID marks 7.8% of its 540 rows as hateful; the other marks 0.5% of its 1,050 rows. That leaves 42 of the 47 hateful training examples from the first ID. The test file was labelled entirely by the second ID. Cross-validation showed the consequence before the test set was used: across the second annotator's training rows, the model predicted zero rows as hateful.
3. **The test-set estimates are very noisy.** There are only 10 hateful test rows, so one prediction moves hateful F1 by about 10 points. Single seeds ranged from 49.7 to 58.1 on the primary metric.

## Reproduce (server, from the repo root)

```bash
python src/nv2_1_cv.py    # ~20 min on an RTX A4500
python src/nv2_2_final.py # ~2 min
python src/nv2_3_test.py  # <1 min, runs once
```

The data files go in `data/native_v2/native_train.jsonl` and `data/native_v2/native_test.jsonl`. They are course data and are not committed.
