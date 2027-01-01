# Check your own CSV split

The experiments teach a mechanism with small synthetic inputs. This command applies these checks to your own CSV files, locally. It does not upload data.

An ID identifies the source you want to hold out, such as a person, device or original image. Multiple records can share that ID. Choose a source ID rather than a newly assigned row number if the question is performance on new sources.

```text
python -m ml_failure_lab check-split train.csv test.csv --id-column source_id --features measurement_a measurement_b --require-new-ids --json
```

The report counts shared IDs and affected test records, and lists up to five sorted shared IDs in `shared_id_examples` (printed as `Example shared IDs:` in text output when any IDs overlap). With either feature selection option, it also reports distinct shared feature rows, affected test rows, matching train/test pairs and up to five sorted distinct rows in `exact_feature_overlap.examples`. Each example contains the selected CSV values in the order listed in `exact_feature_overlap.columns`. By default, the JSON array is empty when no rows match, and text output omits the examples line. The tool does not upload data, but these values appear in local output; check them before sharing a report or log.

Both `check-split` and `check-predictions` read comma-separated files by default.
Use `--delimiter` when both input files use another field separator. For a tab-separated
export, pass `tab`; for a semicolon, quote it in the shell.

```text
python -m ml_failure_lab check-split train.tsv test.tsv --id-column source_id --all-features --delimiter tab --json
python -m ml_failure_lab check-predictions test.csv predictions.csv --id-column source_id --prediction-column prediction --delimiter ";" --json
```

The delimiter applies to both files, including their headers. Quoted fields may contain
the delimiter. Use a single character other than a double quote or newline (or the
word `tab`); invalid values exit 2. Python callers can supply `delimiter="\t"` or
`delimiter=";"` to either check function.

Use `--all-features` when every column except the declared ID, group, label and time belongs in the comparison.

```text
python -m ml_failure_lab check-split examples/split-check/train.csv examples/split-check/test-overlap.csv --id-column source_id --all-features --require-new-features --json
```

This compares `measurement_a` and `measurement_b` in training header order, even if the test header is reordered. Both files must have the same column names. Only the columns named by `--id-column`, `--label-column` and `--time-column` are excluded. A unique row-number column makes every row look different, so use `--features` to list only the intended measurements in that case. Explicit selection preserves the order you give.

The command exits 2 if you combine the two selection options, if the headers differ under `--all-features`, or if no features remain after exclusions. Both modes reject blank values in compared columns and support `--normalize-features`.

Add `--no-examples` when you want to share a report without the ID, group or feature-row examples. In JSON, `shared_id_examples`, `near_match_ids.examples`, each group’s `examples` and (when features are selected) `exact_feature_overlap.examples` are `null`, even when there are no matches. A missing feature check still has `exact_feature_overlap: null`. Text output omits the two example lines and shows only the count on the near-match line, when present. Counts, fractions, requirements, status and exit codes are unchanged. The Python API supports `check_split(..., no_examples=True)`. This is not complete anonymization: class names still appear with `--label-column`, and time bounds and input-error messages may still contain values. Review output before sharing.

Add `--normalize-features` to compare feature rows after trimming outer whitespace, collapsing runs of inner whitespace to one space, and ignoring case, so `Alice Smith ,NYC` matches `alice  smith,nyc`. When examples are enabled, they show normalized values. IDs and labels are still compared exactly. Equivalent finite numeric values also match (for example, `1` and `1.0`, or `0.50` and `0.5`). Finite values are compared without converting to binary floats. Normalized examples use fixed-point notation unless the adjusted exponent is outside -1000 to 1000 or the canonical exponent is below -1000; those values use scientific notation to avoid excessive zero padding. Nonfinite values such as `nan` and `inf` remain text. It does not catch typos, reordered words, or approximate numeric matches such as `0.5` versus `0.50001`.

Add `--round-decimals N` with `--normalize-features` and a feature selection to round finite numeric feature values half-even to N decimal places before matching, so `0.5` and `0.50001` match at N=2. This is rounding, not a tolerance: two close values can still round apart (for example `0.5049` and `0.5051` at N=2), and rounded matches need checking by hand before treating them as the same record. Text, `nan`, `inf`, IDs and labels are unchanged. `exact_feature_overlap.round_decimals` records N, or `null` when the option is not used.

Add `--label-column` when you want to inspect class coverage as well. The report includes the count of each class in the training and test files, plus `train_fractions` and `test_fractions` (each class's share of its split, summing to 1.0) and the `missing_in_test` and `missing_in_train` lists. For example, a rare class present in training but absent from test is reported in `missing_in_test`. By default this is an informational check: it does not change the command's status or exit code. Add `--require-all-classes` (which needs `--label-column`) to make it a requirement: if any class is missing from either split, the status is `FAIL` and the command exits 1, and the report's `requirement` includes `all classes in both splits`. Using the flag without `--label-column` is invalid input and exits 2. Class names are included only when you explicitly request this option; without `--label-column`, `label_distribution` is `null` in JSON output and omitted from text output.

```text
python -m ml_failure_lab check-split train.csv test.csv --id-column source_id --label-column target --json
```

With either feature selection option and `--label-column`, `exact_feature_overlap.conflicting_label_rows`
counts distinct shared feature rows carrying more than one label across the two
files, including repeated rows with mixed labels. Feature keys follow
`--normalize-features`, but labels are compared exactly, including case and spaces.
Without `--label-column`, this value is `null` and the text line is omitted.
Conflicts are informational: they do not change the status or exit code. They can
suggest a labeling problem or a missing feature, but do not prove one.

With both a label and selected features, check `label_copy_columns` in the JSON
report. For example, if `approved` is always `yes` for label `1` and `no` for
label `0` across both files, the column alone reveals the label. The check
requires a one-to-one mapping, at least two classes and more rows than classes.
Feature values follow `--normalize-features` and `--round-decimals`. Labels
are compared exactly.

An empty list means no match. Without a label or without features the field is
`null`. The text report warns only for a nonempty list. Check where the column
came from and whether it was available at prediction time. A perfect match in
a small sample can happen by chance and does not prove leakage. The warning
leaves the status and exit code unchanged.

## Check more than one grouping

Two measurements can have different record IDs but come from the same device or site. Keep the ID check and add the other columns you want to inspect.

```text
python -m ml_failure_lab check-split train.csv test.csv --id-column record_id --group-columns device site --json
```

The command compares each column separately. If device D7 occurs in training and in three test records, it adds one to `shared_values` for `device` and three to `affected_test_rows`. Those records can also count toward `site`. The top-level ID counts stay unchanged.

Sharing a device is fine when the goal is to predict its next reading. For evaluation on unseen devices, use `--group-columns device --require-new-groups`. The command exits 1 if **any** selected group column overlaps. Without that requirement, group counts are informational. Specifying the requirement without columns exits 2.

Group values are exact strings even with `--normalize-features`, so `01` and `1` are distinct. Name each group column once and keep it separate from the ID, time, label and explicit feature columns. Both files must contain each column with nonblank values. Invalid input exits 2.

In Python, pass `group_columns=["device", "site"]` and optionally `require_new_groups=True` to `check_split`. In JSON, `group_overlap` is `null` without group columns. Otherwise it maps each column name to the two counts and up to five sorted shared values in `examples`. With `--no-examples`, that field is `null`.

## Read the overlap percentages

The report divides each `affected_test_rows` count by `test_rows`. In JSON, `affected_test_fraction` measures the share of test rows whose ID appears in training. With either feature selection option, `exact_feature_overlap.affected_test_fraction` measures the share whose selected feature values appear together in a training row.

Each test row counts once per check, even if it matches several training rows. The same row can count toward both percentages. Text output rounds to one decimal place. If two of three test rows share a single ID with training, the command prints `Test rows with shared IDs: 2 (66.7%)`.

## Try the supplied files

```text
python -m ml_failure_lab check-split examples/split-check/train.csv examples/split-check/test-overlap.csv --id-column source_id --features measurement_a measurement_b --require-new-ids
python -m ml_failure_lab check-split examples/split-check/train.csv examples/split-check/test-new-sources.csv --id-column source_id --features measurement_a measurement_b --require-new-ids
```

The first command exits 1. It finds one shared source ID affecting one test record (printing `Example shared IDs: person-01`, or `"shared_id_examples": ["person-01"]` with `--json`), and one shared feature row:

```text
Example shared feature rows: [["12", "3"]]
```

The second exits 0 because the declared source IDs are disjoint (with `"shared_id_examples": []` in JSON and no `Example shared IDs:` line in text output). These are original synthetic CSV files, not measurements from a deployed model.

## Check class coverage and time order

The synthetic labeled files use different devices in each split. Run these commands from the repository root. Both exit 1, for different reasons.

```text
python -m ml_failure_lab check-split examples/split-check/labeled-train.csv examples/split-check/labeled-test.csv --id-column source_id --label-column label --require-all-classes
```

The class report includes these lines:

```text
Training class counts:
  "common": 3 (75.0%)
  "rare": 1 (25.0%)
Test class counts:
  "common": 2 (100.0%)
Classes missing from test: ["rare"]
Classes missing from training: []
```

`Classes missing from test` lists labels seen only in training. There are no test examples of `rare` to evaluate, so `--require-all-classes` fails.

```text
python -m ml_failure_lab check-split examples/split-check/labeled-train.csv examples/split-check/labeled-test.csv --id-column source_id --time-column recorded_at
```

The time report includes these lines:

```text
Earliest training time: 2026-01-01T00:00:00+00:00
Latest training time: 2026-01-04T00:00:00+00:00
Earliest test time: 2026-01-03T00:00:00+00:00
Latest test time: 2026-01-05T00:00:00+00:00
Time order: training rows are not all earlier than test rows
Test rows at or before the latest training time: 1 (50.0%)
```

`Time order` checks whether every training record precedes every test record. The test period starts on January 3, while training continues through January 4.

In JSON, `time_order.affected_test_rows` counts test rows at or before `latest_train`, including ties after converting timestamps to UTC. `time_order.affected_test_fraction` divides that count by all test rows. Here the January 3 row counts and the January 5 row does not, so the report shows 1 of 2 rows (50.0%). With no overlap, both values are zero and the text report omits this line.

All four bounds are reported (in UTC, whatever offset the file uses) so you can tell two different problems apart: here the periods interleave, but if the test period sat entirely inside the training one, `earliest_test` and `latest_test` would both fall between `earliest_train` and `latest_train`, which needs a different fix than a one-day touch.

### Require a gap between training and test

Add `--min-gap-days 1.5` alongside `--time-column recorded_at` to require 36 hours between the latest training row and the earliest test row. A gap exactly equal to the minimum passes, but equal timestamps still fail time order, even with a minimum of zero. Use a gap when labels arrive late or when a feature window could carry information across the split. If you only need strict chronological order, leave the option off.

The text report shows the measured gap in seconds and the requested minimum in days. In JSON, `time_order.gap_seconds` is the earliest test timestamp minus the latest training timestamp, so it is negative when the periods overlap. Equal timestamps yield zero. `time_order.min_gap_days` is `null` when you omit the option. A positive gap can fail the minimum even when no test rows overlap.

## Choose the evaluation question

Shared IDs can be appropriate when predicting new observations of known people or devices. With `--require-new-ids`, a shared ID violates the new-source requirement and exits 1. Invalid files exit 2, including empty data, missing columns, blank checked values or malformed records.

Add `--require-new-features` when you expect the selected feature rows to be disjoint across the files. A feature row in both files fails the `new feature rows` requirement even if its IDs differ. The flag needs `--features` or `--all-features` and exits 2 without either. It uses normalized values when `--normalize-features` is also set. Combine it with `--require-new-ids` to enforce both requirements.

With `--time-column`, training times must all be earlier than test times. Overlapping times exit 1. The report's `requirement` names the active checks. The `status` is `FAIL` if any named requirement is violated, `PASS` if all are met, and `INFO` when no requirement was requested. The exit code is 1 exactly when `status` is `FAIL`.

A time value without an offset (including a date-only value) is read as UTC. `time_order.values_without_offset` counts these values separately for `train` and `test`. When the two files together contain values with and without offsets, `check-split` prints one `Warning:` line with both counts to standard error, because local times and offset times may differ by hours. Parsed times, `overlapping`, `status` and exit codes are unchanged.

Matching feature values are informational by default. Two independent records can have identical measurements, so their presence is not proof of leakage. Conversely, changed or augmented versions can have different values while sharing a source. ID quality matters.

## After a FAIL

Each failure needs a different fix. Change the split, not the check, and run the same command again.

- **Shared IDs** (`Shared IDs: 12`): the same source is in both files. Split again by the ID, so that all of a source's records go to one side (for example a grouped split on `source_id`), then rerun with `--require-new-ids`.
- **Shared feature rows** (`Exact shared feature rows: 1`): look at `Example shared feature rows` and decide whether they are real copies of one record or independent records that happen to match. Remove real copies, or put the records that belong together in one split. Coincidences can stay; without `--require-new-features` they don't fail the run.
- **Time overlap** (`Time order: training rows are not all earlier than test rows`): choose one cutoff date, put every row before it in the training file and every row from it onwards in the test file, then rerun with the same `--time-column`.

With the supplied files, `test-overlap.csv` fails because `person-01` and its `12,3` row are also in `train.csv`. `test-new-sources.csv` keeps `person-01` out of the test file, and the same check exits 0:

```text
python -m ml_failure_lab check-split examples/split-check/train.csv examples/split-check/test-overlap.csv --id-column source_id --features measurement_a measurement_b --require-new-ids
python -m ml_failure_lab check-split examples/split-check/train.csv examples/split-check/test-new-sources.csv --id-column source_id --features measurement_a measurement_b --require-new-ids
```

A `PASS` only means that the requirements named in the report hold. It does not show that the evaluation as a whole is sound; see [Limits](#limits).

## Use it in CI

Most people who need this check regenerate their train and test files on every data refresh. A step in the pipeline turns a leaky split into a failed build instead of a command someone has to remember to run.

```yaml
      - name: Install ml-failure-lab
        run: python -m pip install ml-failure-lab

      - name: Check the split
        run: |
          status=0
          python -m ml_failure_lab check-split train.csv test.csv \
            --id-column source_id --require-new-ids --json \
            > split-report.json 2> split-error.txt || status=$?
          if [ "$status" -eq 1 ]; then
            echo "::error::train.csv and test.csv share source IDs; see split-report.json"
            exit 1
          fi
          if [ "$status" -eq 2 ]; then
            echo "::error::check-split could not read the files, so the split was not checked"
            cat split-error.txt
            exit 2
          fi

      - name: Keep the report
        if: always()
        uses: actions/upload-artifact@v4
        with:
          name: split-check
          path: |
            split-report.json
            split-error.txt
```

Exit code 1 means the files parsed and a named requirement failed, so the build should stop and someone should look at the split. Exit code 2 means the files themselves could not be checked, because one is empty, a column is missing or a checked value is blank, and the split was never evaluated. Keeping the two apart matters in a pipeline: a red job from a truncated download should not read as a leak, and a leak should not disappear into a catch-all branch.

The report goes to stdout, which is why the step redirects it, and a failure message goes to stderr. Uploading both as an artifact means the shared IDs, the shared feature-row counts and the class coverage survive the failed run.

## Limits

This checks only identifiers and feature values in the columns you select. `1` and `1.0` match only with `--normalize-features`. It does not check approximate duplicates, whether labels were available at prediction time, fitted preprocessing, model selection or whether IDs were assigned correctly. Passing the selected ID requirement does not certify the whole evaluation.

With `--all-features`, the checker first reads both headers. It streams the data rows once in either mode. The checker retains unique IDs, exact feature-row counts, optional class counts, and time bounds rather than complete row lists; memory use therefore grows with the number of distinct checked values. Very high-cardinality files can still require substantial memory. Blank checked features must be addressed explicitly before running the check. No new dependencies are needed.

`near_match_ids` warns about IDs differing only by case or surrounding spaces. Its `count` is the number of normalized IDs (after trimming spaces and folding case) found in both files with no exact spelling in common, not the number of spelling pairs, and `examples` shows up to five spelling pairs by default. An ID with an exact spelling in both files is skipped, so train `P01` with test `P01` and `p01` counts as zero here and is reported through `shared_ids` instead. This warning does not change `shared_ids`, status, or exit codes; the CLI prints a near match line only when count is above zero.

## Check predictions

Use `check-predictions` to verify that a predictions CSV covers every ID in the test CSV exactly once, with no extra IDs. Run these commands from the repository root against the supplied synthetic files.

The passing example covers both test IDs (`device-05` and `device-06`) once with matching labels, in a different row order, and exits 0:

```text
python -m ml_failure_lab check-predictions examples/split-check/labeled-test.csv examples/split-check/predictions-pass.csv --id-column source_id --prediction-column pred --label-column label
```

```text
Test rows: 2
Prediction rows: 2
Coverage: 100.0%
Missing predictions: 0
Extra predictions: 0
Repeated predictions: 0
Label mismatches: 0
```

The failing example omits `device-06`, adds an extra `device-07`, repeats `device-05` with a mismatched `rare` label on the second row, and exits 1:

```text
python -m ml_failure_lab check-predictions examples/split-check/labeled-test.csv examples/split-check/predictions-fail.csv --id-column source_id --prediction-column pred --label-column label
```

```text
Test rows: 2
Prediction rows: 3
Coverage: 50.0%
Missing predictions: 1
  Examples: device-06
Extra predictions: 1
  Examples: device-07
Repeated predictions: 1
  Examples: device-05
Label mismatches: 1
  Examples: device-05
```

Row order does not matter. The command exits 0 when every test ID has exactly one prediction and there are no extras, 1 when any ID is missing, extra, or repeated, and 2 for invalid input (missing column, blank checked value, malformed or empty CSV, or a repeated ID in the test file). Add `--json` for structured output.

Add `--no-examples` to keep IDs out of CI logs or shared reports. In `--json` output, `examples` is `null` for `missing_predictions`, `extra_predictions` and `repeated_predictions`, even when the count is zero. Text output prints only the counts and omits all `Examples:` lines. Counts, coverage and exit codes are unchanged. The Python API supports `check_predictions(..., no_examples=True)`.

Add `--label-column NAME` when both files carry a copy of the true label. The column must exist in both files and differ from the ID and prediction columns. An ID counts once in `label_mismatches` if any of its prediction rows has a label that differs from its test row, compared as exact strings; missing and extra IDs are not counted there. Text output adds `Label mismatches:` with examples, JSON adds `label_mismatches` with `count` and up to five sorted `examples` (`null` without the option, and `null` examples with `--no-examples`). Any mismatch makes the command exit 1, and a blank or missing label exits 2. The Python API supports `check_predictions(..., label_column="label")`.

