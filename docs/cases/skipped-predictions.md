# Skipped predictions and inflated accuracy

## Question and prerequisites

Does a perfect accuracy on the records a model answered describe the whole evaluation?

Accuracy is the fraction of predicted records that are correct. Coverage is the fraction of the original records for which the model actually produced a prediction. A skipped record is not automatically a correct prediction, so accuracy on answered records and coverage must be reported together. This case uses ten record IDs, simple labels and stored predictions; it does not train a model.

## Synthetic fixture

There are ten original IDs. The model answers four of them and gets all four right. The other six have no prediction.

| Record ID | Target | Prediction |
|---:|---:|---:|
| 1 | 1 | 1 |
| 2 | 0 | 0 |
| 3 | 1 | 1 |
| 4 | 0 | 0 |
| 5 | 1 | skipped |
| 6 | 0 | skipped |
| 7 | 1 | skipped |
| 8 | 0 | skipped |
| 9 | 1 | skipped |
| 10 | 0 | skipped |

Predictions are looked up by the original record ID, not by their position in a shortened list. A skipped ID is therefore distinct from a wrong prediction.

## Misleading report and correction

The incorrect report calculates accuracy only over the four answered IDs: `4 / 4 = 1`, or 100%. It omits the six skipped records, so a reader can mistake this for performance on all ten records.

The corrected report keeps the same 100% answered-record accuracy and adds coverage: `4 / 10 = 0.4`, or 40%. The two numbers together show that the perfect accuracy describes less than half of the evaluation.

When the model answers no records, coverage is zero and accuracy on answered records is undefined. The corrected report returns no accuracy instead of claiming a perfect score from an empty denominator. The check accepts that honest report only when coverage is zero and accuracy is absent; it rejects a numeric accuracy with no answered records.

```text
python -m ml_failure_lab run skipped-predictions
python -m ml_failure_lab verify skipped-predictions --approach bad
python -m ml_failure_lab verify skipped-predictions --approach fixed
```

The incorrect check prints `FAIL` because the answered-record accuracy has no coverage. The corrected check prints `PASS`.

## Output

Exact output of `python -m ml_failure_lab run skipped-predictions`:

```text
Does a perfect accuracy on answered records describe all original records?

approach=bad | accuracy=1.0 | correct_records=4 | answered_records=4 | total_records=10 | answered_ids=[1, 2, 3, 4]
approach=fixed | accuracy=1.0 | correct_records=4 | answered_records=4 | total_records=10 | answered_ids=[1, 2, 3, 4] | coverage=0.4

Requirement: Report accuracy on answered records together with coverage of the original record IDs.
The model answers four of ten records and gets all four right. Its accuracy on those records is 100%, but they cover only 40% of the original evaluation. Without coverage, the perfect answered accuracy looks like performance on all ten records.

Limit: Coverage says how many records were answered, not why they were skipped or whether the answered subset represents the skipped records.
```

## Limits and reference

This tiny stored-prediction fixture shows a reporting failure, not model quality. High coverage does not by itself make the answered subset representative: if a model skips the records it finds difficult, even answered-record accuracy plus coverage cannot recover the missing performance. Report both numbers and investigate why records were skipped.

See [scikit-learn's model evaluation guide](https://scikit-learn.org/stable/modules/model_evaluation.html) for metric definitions.
