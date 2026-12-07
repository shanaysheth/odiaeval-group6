# Task 3 with augmentation of the hateful class — Group 6 (Hate speech)

The professor suggested (07 Dec 2026) augmenting the hateful class, since it has very few examples. This run is **additional** to the official Task 3 redo (`report/Task3_Redo_Group6.md`, 49.76 macro-F1). Code: `src/nv4_augment.py`. Results: `artifacts/native_v4/` (`cv_results.json`, `cv_partial.json`, `final_results.json`, `cv_log.txt`, `final_log.txt`).

## What was changed

Only the training data. All Task 1 settings are unchanged: preprocessing (NFC + strip, Task 1 dedup), LR 2e-5, batch size 32, 5 epochs, max length 256, seed 42, AdamW, unweighted cross-entropy, checkpoint selected on validation macro-F1. Labels: HATE = hateful; NON_HATE = offensive + neither.

Extra copies of the hateful **training** rows were added until hateful made up 20% of the training set. Validation rows and the test file were never augmented. No hateful text was written by hand: every copy is a mechanical edit of a real training comment.

| Arm | Extra hateful copies |
|---|---|
| none | — (the Task 3 redo) |
| oversample | exact duplicates |
| noise | ~10% of words dropped, ~15% of romanized words with one letter deleted or doubled, one adjacent word swap |
| both | half exact duplicates, half noisy |

## How the arm was chosen (training file only)

The arm was picked by 5-fold stratified cross-validation on the deduplicated train pool (1,536 rows), using macro-F1 (HATE = hateful) at the last training step of each fold, before looking at the test set.

| Arm | CV macro-F1 (mean ± sd) | Hateful recall | Hateful precision | Predicted HATE / gold |
|---|---|---|---|---|
| none | 49.22 ± 0.05 | 0.0% | 0.0% | 0 / 47 |
| oversample | 53.82 ± 4.69 | 6.4% | 29.5% | 17 / 47 |
| noise | 52.77 ± 4.27 | 8.2% | 8.4% | 44 / 47 |
| **both** | **58.19 ± 7.82** | 17.3% | 21.9% | 36 / 47 |

The differences between arms are small compared with the spread across folds.

## Final run (arm = both)

| Split | Rows | Hateful |
|---|---|---|
| Train, before augmentation | 1,365 | 42 |
| Train, after augmentation | 1,654 | 331 (20.0%) |
| Validation (not augmented) | 171 | 5 (152 neither, 14 offensive) |
| Native test (unchanged) | 1,034 | 10 (991 neither, 33 offensive) |

Best validation macro-F1 was 57.73 at epoch 4. Validation has only 5 hateful rows, so it is a noisy basis for choosing a checkpoint.

## Native test results (read once)

| | Macro-F1 |
|---|---|
| Task 3 redo, no augmentation | 49.76 |
| **Task 3 + augmentation (both)** | **49.39** (95% CI 49.1–49.6) |
| Predict NON_HATE for every row | 49.76 |
| With hateful + offensive counted as HATE | 48.56 |

The augmented model predicted 15 test rows as HATE. All 15 were wrong (confusion matrix [[1009, 15], [10, 0]]): it found none of the 10 hateful rows. All 15 false alarms were "neither" rows.

## Interpretation

Augmentation changed the model's behaviour: it no longer predicts NON_HATE for everything, and cross-validation macro-F1 rose from 49.22 to 58.19. That improvement did not carry over to the native test set. Cross-validation mixes both annotators' labels, and 42 of the 47 hateful training rows come from one annotator, who applies "hateful" much more often than the annotator who labelled the whole test set. Copying 42 examples adds no information about the test annotator's definition, so the model learned a pattern that fits the training labels but not the test labels.

Augmentation cannot resolve the labelling difference between the training and test annotators; resolving it would need more native hateful examples labelled consistently with the test set.
