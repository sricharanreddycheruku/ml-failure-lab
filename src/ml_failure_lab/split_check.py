"""Inspect declared identifiers and exact feature rows across two CSV files."""

import csv
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path


def parse_timestamp(path: Path, line: int, value: str) -> datetime:
    """Parse an ISO 8601 date or datetime; a value without an offset is UTC."""
    text = value.strip()
    try:
        if len(text) == 10:
            moment = datetime.strptime(text, "%Y-%m-%d")
        else:
            moment = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        raise ValueError(f"{path.name}: unreadable timestamp {text!r} at line {line}.") from None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    # Report every instant in UTC so two offsets cannot look like a tie.
    return moment.astimezone(UTC)


def read_rows(
    path: Path, columns: list[str], time_column: str | None = None
) -> tuple[list[dict[str, str]], list[datetime]]:
    """Read the checked columns, and the time column when one is declared."""
    wanted = [*columns, *([time_column] if time_column else [])]
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        header = reader.fieldnames
        if not header or len(header) != len(set(header)):
            raise ValueError(f"{path.name}: CSV needs a nonempty, unique header.")
        missing = set(wanted) - set(header)
        if missing:
            raise ValueError(f"{path.name}: missing columns: {', '.join(sorted(missing))}.")
        rows = []
        moments = []
        for row in reader:
            line = reader.line_num
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"{path.name}: malformed CSV record at line {line}.")
            if any(not row[column].strip() for column in wanted):
                raise ValueError(f"{path.name}: blank checked value at line {line}.")
            if time_column:
                moments.append(parse_timestamp(path, line, row[time_column]))
            rows.append(row)
        if not rows:
            raise ValueError(f"{path.name}: evaluation needs nonempty train and test files.")
        return rows, moments


def check_split(
    train_path: Path,
    test_path: Path,
    id_column: str,
    features: list[str] | None = None,
    require_new_ids: bool = False,
    time_column: str | None = None,
) -> dict:
    features = features or []
    if len(features) != len(set(features)) or id_column in features:
        raise ValueError("Feature columns must be unique and must exclude the ID column.")
    if time_column is not None and (time_column == id_column or time_column in features):
        raise ValueError("The time column must be its own column.")
    columns = [id_column, *features]
    train, train_times = read_rows(train_path, columns, time_column)
    test, test_times = read_rows(test_path, columns, time_column)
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
    if time_column:
        latest_train = max(train_times)
        earliest_test = min(test_times)
        time_order = {
            "column": time_column,
            "latest_train": latest_train.isoformat(),
            "earliest_test": earliest_test.isoformat(),
            "overlapping": latest_train >= earliest_test,
        }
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
        "limitation": (
            "Only the selected IDs and exact CSV feature strings are compared. "
            "Matching feature values can occur in independent records. "
            "Timestamps are compared as instants and do not by themselves show "
            "that the split predates the outcomes. "
            "Disjoint IDs do not rule out other leakage or prove model quality."
        ),
    }
