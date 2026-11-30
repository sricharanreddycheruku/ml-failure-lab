"""Inspect declared identifiers and exact feature rows across two CSV files."""

import csv
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path


def _parse_timestamp(value: str, path: Path, column: str, row_number: int) -> datetime:
    try:
        parsed = datetime.fromisoformat(value.strip())
    except ValueError:
        raise ValueError(
            f"{path.name}: invalid timestamp {value!r} in column {column!r}"
            f" at data row {row_number}."
        ) from None
    if parsed.tzinfo is not None:
        parsed = parsed.astimezone(UTC).replace(tzinfo=None)
    return parsed


def read_rows(path: Path, columns: list[str]) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        header = reader.fieldnames
        if not header or len(header) != len(set(header)):
            raise ValueError(f"{path.name}: CSV needs a nonempty, unique header.")
        missing = set(columns) - set(header)
        if missing:
            raise ValueError(f"{path.name}: missing columns: {', '.join(sorted(missing))}.")
        rows = []
        for row in reader:
            line = reader.line_num
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"{path.name}: malformed CSV record at line {line}.")
            if any(not row[column].strip() for column in columns):
                raise ValueError(f"{path.name}: blank checked value at line {line}.")
            rows.append(row)
        if not rows:
            raise ValueError(f"{path.name}: evaluation needs nonempty train and test files.")
        return rows


def check_split(
    train_path: Path,
    test_path: Path,
    id_column: str,
    features: list[str] | None = None,
    require_new_ids: bool = False,
    timestamp_column: str | None = None,
) -> dict:
    features = features or []
    if len(features) != len(set(features)) or id_column in features:
        raise ValueError("Feature columns must be unique and must exclude the ID column.")
    if timestamp_column is not None and (
        timestamp_column == id_column or timestamp_column in features
    ):
        raise ValueError(
            "Timestamp column must be unique and must exclude the ID column and feature columns."
        )
    columns = [id_column, *features]
    if timestamp_column is not None:
        columns.append(timestamp_column)
    train = read_rows(train_path, columns)
    test = read_rows(test_path, columns)
    train_ids = {row[id_column] for row in train}
    test_ids = {row[id_column] for row in test}
    shared = train_ids & test_ids
    feature_overlap = None
    if features:
        train_counts = Counter(tuple(row[column] for column in features) for row in train)
        test_counts = Counter(tuple(row[column] for column in features) for row in test)
        repeated = train_counts.keys() & test_counts.keys()
        feature_overlap = {
            "distinct_shared_rows": len(repeated),
            "affected_test_rows": sum(test_counts[row] for row in repeated),
            "matching_train_test_pairs": sum(
                train_counts[row] * test_counts[row] for row in repeated
            ),
        }
    time_order = None
    if timestamp_column is not None:
        train_times = [
            _parse_timestamp(row[timestamp_column], train_path, timestamp_column, i + 1)
            for i, row in enumerate(train)
        ]
        test_times = [
            _parse_timestamp(row[timestamp_column], test_path, timestamp_column, i + 1)
            for i, row in enumerate(test)
        ]
        latest_train = max(train_times)
        earliest_test = min(test_times)
        overlapping = latest_train >= earliest_test
        time_order = {
            "timestamp_column": timestamp_column,
            "latest_train_time": latest_train.isoformat(),
            "earliest_test_time": earliest_test.isoformat(),
            "overlapping": overlapping,
            "status": "FAIL" if overlapping else "PASS",
        }
    limitation = (
        "Only the selected IDs and exact CSV feature strings are compared. "
        "Matching feature values can occur in independent records. "
        "Disjoint IDs do not rule out other leakage or prove model quality."
    )
    if timestamp_column is not None:
        limitation += (
            " Time order is checked only on the given timestamp column;"
            " a training time equal to or later than a test time counts as overlapping."
        )
    return {
        "train_rows": len(train),
        "test_rows": len(test),
        "train_unique_ids": len(train_ids),
        "test_unique_ids": len(test_ids),
        "shared_ids": len(shared),
        "affected_test_rows": sum(row[id_column] in shared for row in test),
        "exact_feature_overlap": feature_overlap,
        "time_order": time_order,
        "requirement": "new IDs" if require_new_ids else "inspect only",
        "status": "FAIL" if require_new_ids and shared else "PASS" if require_new_ids else "INFO",
        "limitation": limitation,
    }
