# Bug Fix Report – Malligai Fibernet

The following six bugs were identified and fixed in `ml_utils.py`. Each fix was tested before changing the code. A separate Git commit was created for each fix, including its test.

| # | Function | What goes wrong | Cause in the code | Fix | How I found it |
|---|---|---|---|---|---|
| 1 | `encode_labels()` | Labels such as `"Yes"`, `" no "` and `"YES"` are not handled correctly. | The dictionary lookup uses the original value without removing spaces or converting it to lowercase. | Strip spaces and convert the value to lowercase before lookup. | Wrote a test using mixed-case labels and spaces. The test failed before the fix and passed after it. |
| 2 | `split_and_scale()` | Test data influences the scaler, causing data leakage. | `StandardScaler` was fitted on the complete dataset before splitting. | Split the data first and fit the scaler only on training data. | Wrote a test checking that the training data mean after scaling is approximately zero. |
| 3 | `apply_threshold()` | A probability exactly equal to the threshold is incorrectly classified as 0. | The code uses `>` instead of `>=`. | Changed the comparison to `>=`. | Wrote a test using probability `0.5` with threshold `0.5`. |
| 4 | `confusion_counts()` | False positives and false negatives are counted incorrectly. | The conditions for actual churn with predicted no churn and actual no churn with predicted churn are reversed. | Corrected the conditions to count FP and FN according to actual and predicted labels. | Wrote a test with known labels and checked the expected result `(3, 1, 2, 2)`. |
| 5 | `precision_recall()` | The function raises `ZeroDivisionError` when the denominator is zero. | There is no check before dividing by `TP + FP` or `TP + FN`. | Return `0.0` when the respective denominator is zero. | Wrote a test where there are no predicted positive cases and checked that both values are `(0.0, 0.0)`. |
| 6 | `f1()` | The F1-score is calculated incorrectly. | The code calculates the arithmetic mean instead of the harmonic mean. | Used the formula `2 * precision * recall / (precision + recall)` and handled both values being zero. | Wrote tests using known precision and recall values and checked the expected F1-scores. |

## Testing and Git Verification

- Each bug was tested before applying its fix.
- Each fix and its test were committed separately.
- Six individual commits starting with `Fix:` were created.
- The final test suite contains 17 tests covering `ml_utils.py`, `prep.py`, `train.py` and `tickets.py`.
- All 17 tests passed locally.
- GitHub Actions completed successfully after pushing the changes.