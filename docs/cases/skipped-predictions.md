# Skipped predictions inflate accuracy

## Question and prerequisites

Does the reported accuracy describe the records the model skipped? A model that answers only the records it is confident about can report 100% on what it answered while most records were never predicted. You need to know what accuracy and coverage mean, and basic Python dictionaries.

## Original synthetic input

Ten records `r1`..`r10` with labels `1, 0, 1, 0, 1, 0, 1, 0, 1, 0`. The model answers only `r2`, `r4`, `r7` and `r10`, and every answer is correct. The predictions are a dict `record id -> label`, not a list, so an answer can only be attached to the record it belongs to. No model is trained and no dataset is needed.

## Misleading operation and correction

The misleading report prints the accuracy over the answered records:

```text
4 correct / 4 answered = 100% accuracy
```

That number is arithmetically true and useless as a headline: six of the ten records were never predicted. The correction reports the coverage next to it, and the accuracy over all records:

```text
answered accuracy 100%   coverage 40%   accuracy over all records 40%
```

Matching by ID is what makes the coverage honest. If predictions were zipped positionally, the four answers would land on `r1`..`r4` and the report would describe records the model never saw.

The same mistake taken to its limit: a model that answers nothing. Its coverage is 0% and its accuracy is `None`, not `0%` and not a division by zero -- there is no answered record to be right or wrong about.

## Run and verification

```text
python -m ml_failure_lab run skipped-predictions
python -m ml_failure_lab verify skipped-predictions --approach bad
python -m ml_failure_lab verify skipped-predictions --approach fixed
```

The bad verification exits 1 with `FAIL: Reported accuracy 100% covers only the 4 of 10 answered records (40% coverage); over all records it is 40%.` The fixed verification exits 0 with `PASS: skipped-predictions meets its declared requirement.`: it checks the 100%, the 40% coverage, the 40% overall, and that the empty model claims no accuracy.

## Output

Exact output of `python -m ml_failure_lab run skipped-predictions`:

```text
Does the reported accuracy describe the records the model skipped?

approach=bad | answered_accuracy=1.0 | headline=100% accuracy
approach=fixed | answered_accuracy=1.0 | coverage=0.4 | overall_accuracy=0.4
approach=fixed | answered_nothing={'coverage': 0.0, 'answered_accuracy': None}

Requirement: Accuracy must be reported with the coverage it was computed over, and predictions must be matched to records by ID.
The model answered 4 of 10 records and got all 4 right, so accuracy over answered records is 100% while coverage is 40% and accuracy over all records is 40%. The 100% is arithmetically true and useless as a headline: six of the ten records were never predicted. A model that answers nothing has 0% coverage and no accuracy at all (None, not 0% and not a division by zero), which is the limit of the same mistake.

Limit: The fixture is synthetic and perfectly correct on the answered records, so it shows the reporting gap, not how abstention trades accuracy for coverage. It does not cover selective-prediction risk curves or calibration.
```

## Limits of this example

The fixture is synthetic and the answered records are all correct, so it shows the reporting gap rather than the accuracy/coverage trade-off of a real abstaining model. It does not cover risk-coverage curves, calibration, or a model that answers wrongly.
