# Check your own CSV split

The experiments teach a mechanism with small synthetic inputs. This command applies two specific checks to your own CSV files, locally. It does not upload data.

An ID identifies the source you want to hold out, such as a person, device or original image. Multiple records can share that ID. Choose a source ID rather than a newly assigned row number if the question is performance on new sources.

```text
python -m ml_failure_lab check-split train.csv test.csv --id-column source_id --features measurement_a measurement_b --require-new-ids --json
```

The report counts shared IDs and affected test records, and lists up to five sorted shared IDs in `shared_id_examples` (printed as `Example shared IDs:` in text output when any IDs overlap). The selected feature columns are also compared as exact CSV strings. It reports how many distinct feature rows occur in both files, how many test rows are affected, and how many train/test row pairs match without exposing feature values.

Add `--normalize-features` to compare feature rows after trimming outer whitespace, collapsing runs of inner whitespace to one space, and ignoring case, so `Alice Smith ,NYC` matches `alice  smith,nyc`. IDs and labels are still compared exactly. It does not catch typos, reordered words, or rounded numbers such as `1` versus `1.0`; the values must otherwise be the same.

Add `--label-column` when you want to inspect class coverage as well. The report includes the count of each class in the training and test files, plus `missing_in_test` and `missing_in_train` lists. For example, a rare class present in training but absent from test is reported in `missing_in_test`. This is an informational check: it does not change the command's status or exit code. Class names are included only when you explicitly request this option; the report is unchanged when it is omitted.

```text
python -m ml_failure_lab check-split train.csv test.csv --id-column source_id --label-column target --json
```

## Try the supplied files

```text
python -m ml_failure_lab check-split examples/split-check/train.csv examples/split-check/test-overlap.csv --id-column source_id --features measurement_a measurement_b --require-new-ids
python -m ml_failure_lab check-split examples/split-check/train.csv examples/split-check/test-new-sources.csv --id-column source_id --features measurement_a measurement_b --require-new-ids
```

The first command exits 1. It finds one shared source ID affecting one test record (printing `Example shared IDs: person-01`, or `"shared_id_examples": ["person-01"]` with `--json`), and one shared feature row. The second exits 0 because the declared source IDs are disjoint (with `"shared_id_examples": []` in JSON and no `Example shared IDs:` line in text output). These are original synthetic CSV files, not measurements from a deployed model.

## Choose the evaluation question

Without `--require-new-ids`, the command only reports observations and exits 0. Shared IDs can be appropriate when predicting new observations of known people or devices. With the flag, a shared ID violates the new-source requirement and exits 1. Invalid files exit 2, including empty data, missing columns, blank checked values or malformed records.

With `--time-column`, training times must all be earlier than test times. Overlapping times exit 1. The report's `requirement` names what was checked (`new IDs`, `time order`, `new IDs and time order`, or `inspect only`), and `status` is `FAIL` if any named requirement is violated, `PASS` if all are met, and `INFO` when none was requested. The exit code is 1 exactly when `status` is `FAIL`.

Matching feature values are informational. Two independent records can have identical measurements, so their presence is not proof of leakage. Conversely, changed or augmented versions can have different values while sharing a source. ID quality matters.

## Limits

This checks only identifiers and exact strings in the columns you select. `1` and `1.0` do not match. It does not check approximate duplicates, whether labels were available at prediction time, fitted preprocessing, model selection or whether IDs were assigned correctly. Passing the selected ID requirement does not certify the whole evaluation.

Both files are processed in a streaming pass. The checker retains unique IDs, exact feature-row counts, optional class counts, and time bounds rather than complete row lists; memory use therefore grows with the number of distinct checked values. Very high-cardinality files can still require substantial memory. Blank checked features must be addressed explicitly before running the check. No new dependencies are needed.
