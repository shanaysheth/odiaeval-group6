# Task 3 redo — Native Odia training with Task 1 settings (Group 6, Hate speech)

This redo follows the professor's instruction of 06 Dec 2026: Task 3 is retrained with exactly the Task 1 training settings, and only the training data changes. Code: `src/nv3_task1_recipe.py`. Results: `artifacts/native_v3/results.json`, `artifacts/native_v3_log.txt`.

## Settings (identical to Task 1)

| Setting | Value |
|---|---|
| Model | `ai4bharat/IndicBERTv2-MLM-only`, fresh from the Hub; binary NON_HATE / HATE head |
| Preprocessing | Unicode NFC + strip. Task 1 dedup on the train pool (NFC, lowercase, punctuation removed, whitespace collapsed; keep lowest id) |
| Max sequence length | 256 |
| Batch size | 32 (evaluation 128) |
| Learning rate | 2e-5, linear schedule, 10% warmup |
| Epochs | 5 |
| Optimiser | AdamW, weight decay 0.01 (none on bias / LayerNorm), gradient clip 1.0, fp16 autocast |
| Loss | cross-entropy, unweighted |
| Seed | 42 |
| Checkpoint selection | best validation macro-F1, checked twice per epoch |
| Decision | argmax |

## Native-data choices

- **Labels:** HATE = hateful; NON_HATE = offensive + neither. This is the binary task Task 1 trained on.
- **Validation:** 1/9 of the deduplicated train pool, i.e. Task 1's 80:10 train:validation ratio. The split is stratified on the 3-way label with seed 42. Task 1's hash-based split would leave only 3 hateful rows in validation.
- **Test set:** the supplied file, unchanged, read once after training.

## Counts

| Split | Rows | neither | offensive | hateful | HATE / NON_HATE |
|---|---|---|---|---|---|
| Train file | 1,590 | 1,422 | 121 | 47 | 47 / 1,543 |
| After Task 1 dedup | 1,536 | 1,368 | 121 | 47 | 54 "neither" near-duplicates removed |
| Train | 1,365 | 1,216 | 107 | 42 | 42 / 1,323 |
| Validation | 171 | 152 | 14 | 5 | 5 / 166 |
| Native test (unchanged) | 1,034 | 991 | 33 | 10 | 10 / 1,024 |

## Results

| | Macro-F1 |
|---|---|
| Task 1: MT train → MT test | 90.02 |
| Task 1 model → native test | 51.22 |
| **Task 3 redo: native train → native test** | **49.76** (95% CI 49.6–49.9) |
| Predict NON_HATE for every row | 49.76 |

Test accuracy is 99.03%. The model predicted no test row as HATE: hateful P/R/F1 = 0/0/0, confusion [[1024, 0], [10, 0]]. With hateful + offensive counted as HATE, macro-F1 is 48.94.

## Interpretation

Training loss fell from 0.43 to about 0.10, but the model never predicted HATE on validation (0 of 5) or on test (0 of 10). Under the Task 1 recipe (unweighted loss, argmax, 3% positive class), predicting NON_HATE for every row minimises training loss. Validation macro-F1 therefore stayed at 49.26 at every checkpoint, and the first checkpoint (epoch 1, step 21) was kept.

The Task 1 recipe was built for a balanced (50/50) training set. Applied unchanged to native data with 47 hateful rows out of 1,536, it collapses to the majority class. Our earlier Task 3 run (`report/Native_Training_Group6.md`) used class-weighted loss and 3-class training. It learned to flag abusive comments (62.39 macro-F1 with hateful + offensive as HATE) but also never predicted "hateful". That run is kept as supplementary analysis.
