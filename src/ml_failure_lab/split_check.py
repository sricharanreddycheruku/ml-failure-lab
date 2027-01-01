"""Inspect declared identifiers and exact feature rows across two CSV files."""

import csv
import math
import re
from collections import Counter
from datetime import UTC, datetime
from decimal import ROUND_HALF_EVEN, Decimal, InvalidOperation, localcontext
from itertools import chain
from pathlib import Path

from ml_failure_lab.csv_input import validate_delimiter


def parse_timestamp(path: Path, line: int, value: str) -> datetime:
    """Parse an ISO 8601 date or datetime; a value without an offset is UTC."""
    text = value.strip()
    try:
        if len(text) == 10:
            moment = datetime.strptime(text, "%Y-%m-%d")
        else:
            moment = datetime.fromisoformat(text.replace("Z", "+00:00"))
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=UTC)
        # Report every instant in UTC so two offsets cannot look like a tie.
        return moment.astimezone(UTC)
    except (ValueError, OverflowError):
        raise ValueError(f"{path.name}: unreadable timestamp {text!r} at line {line}.") from None


def normalize_feature(value: str, round_decimals: int | None = None) -> str:
    """Normalize whitespace, case and equivalent finite decimal feature values."""
    text = " ".join(value.split()).casefold()
    # Decimal accepts misplaced underscores that float previously rejected.
    if re.search(r"(?<!\d)_|_(?!\d)", text):
        return text
    try:
        number = Decimal(text)
    except InvalidOperation:
        return text
    if not number.is_finite():
        return text
    if round_decimals is not None and number.as_tuple().exponent < -round_decimals:
        quantum = Decimal(1).scaleb(-round_decimals)
        with localcontext() as context:
            context.prec = max(50, len(number.as_tuple().digits) + round_decimals + 10)
            number = number.quantize(quantum, rounding=ROUND_HALF_EVEN)
    if number.is_zero():
        return "0"
    # Strip insignificant zeros without rounding under the decimal context.
    sign, digits, exponent = number.as_tuple()
    end = len(digits)
    while digits[end - 1] == 0:
        end -= 1
        exponent += 1
    # Bound zero padding from extreme exponents while preserving all significant digits.
    # Use canonical scientific notation without expanding the exponent into zeros.
    if abs(number.adjusted()) > 1000 or exponent < -1000:
        coefficient = "".join(map(str, digits[:end]))
        mantissa = coefficient[0] + ("." + coefficient[1:] if end > 1 else "")
        return ("-" if sign else "") + mantissa + f"E{number.adjusted():+d}"
    return format(Decimal((sign, digits[:end], exponent)), "f")


def lacks_offset(value: str) -> bool:
    """True when a readable timestamp carries no UTC offset; a date-only value has none."""
    text = value.strip()
    return len(text) == 10 or datetime.fromisoformat(text.replace("Z", "+00:00")).tzinfo is None


def checked_header(path: Path, reader: csv.DictReader) -> list[str]:
    header = reader.fieldnames
    if not header or len(header) != len(set(header)):
        raise ValueError(f"{path.name}: CSV needs a nonempty, unique header.")
    return header


def read_header(path: Path, delimiter: str = ",") -> list[str]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return checked_header(path, csv.DictReader(stream, delimiter=delimiter, strict=True))


def read_rows(
    path: Path,
    columns: list[str],
    time_column: str | None = None,
    label_column: str | None = None,
    normalize_features: bool = False,
    round_decimals: int | None = None,
    *,
    train_cutoff: datetime | None = None,
    group_columns: list[str] | None = None,
    delimiter: str = ",",
) -> tuple[
    int,
    set[str],
    Counter,
    Counter,
    Counter,
    datetime | None,
    datetime | None,
    dict[tuple[str, ...], set[str]],
    int,
    dict[str, Counter[str]],
    int,
]:
    """Stream IDs, group counts, features, labels, time bounds and cutoff hits."""
    group_counts = {column: Counter() for column in group_columns or []}
    wanted = [
        *columns,
        *group_counts,
        *([time_column] if time_column else []),
        *([label_column] if label_column else []),
    ]
    identifiers: set[str] = set()
    identifier_counts: Counter = Counter()
    feature_counts: Counter = Counter()
    label_counts: Counter = Counter()
    feature_labels: dict[tuple[str, ...], set[str]] = {}
    row_count = 0
    earliest_time = None
    latest_time = None
    without_offset = 0
    rows_at_or_before_cutoff = 0
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, delimiter=delimiter, strict=True)
        header = checked_header(path, reader)
        missing = set(wanted) - set(header)
        if missing:
            raise ValueError(f"{path.name}: missing columns: {', '.join(sorted(missing))}.")
        for row in reader:
            line = reader.line_num
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"{path.name}: malformed CSV record at line {line}.")
            for column in wanted:
                if not row[column].strip():
                    raise ValueError(
                        f'{path.name}: blank checked value at line {line} in column "{column}".'
                    )
            row_count += 1
            identifiers.add(row[columns[0]])
            identifier_counts[row[columns[0]]] += 1
            for column, counts in group_counts.items():
                counts[row[column]] += 1
            if len(columns) > 1:
                feature_row = tuple(
                    normalize_feature(row[column], round_decimals)
                    if normalize_features
                    else row[column]
                    for column in columns[1:]
                )
                feature_counts[feature_row] += 1
                if label_column:
                    feature_labels.setdefault(feature_row, set()).add(row[label_column])
            if label_column:
                label_counts[row[label_column]] += 1
            if time_column:
                moment = parse_timestamp(path, line, row[time_column])
                if train_cutoff is not None and moment <= train_cutoff:
                    rows_at_or_before_cutoff += 1
                without_offset += lacks_offset(row[time_column])
                earliest_time = moment if earliest_time is None else min(earliest_time, moment)
                latest_time = moment if latest_time is None else max(latest_time, moment)
        if not row_count:
            raise ValueError(f"{path.name}: evaluation needs nonempty train and test files.")
    return (
        row_count,
        identifiers,
        identifier_counts,
        feature_counts,
        label_counts,
        latest_time,
        earliest_time,
        feature_labels,
        rows_at_or_before_cutoff,
        group_counts,
        without_offset,
    )


def _label_copy_columns(
    features: list[str],
    train: dict[tuple[str, ...], set[str]],
    test: dict[tuple[str, ...], set[str]],
) -> list[str]:
    """Find one-to-one recodings across both splits using the existing feature keys."""
    copies = []
    for index, column in enumerate(features):
        by_label: dict[str, str] = {}
        for row, labels in chain(train.items(), test.items()):
            if len(labels) > 1:
                # Even the entire feature row has conflicting labels.
                return []
            label = next(iter(labels))
            if by_label.setdefault(label, row[index]) != row[index]:
                break
        else:
            # Each label has one value. Distinct labels must also have distinct values.
            if len(set(by_label.values())) == len(by_label):
                copies.append(column)
    return copies


def check_split(
    train_path: Path,
    test_path: Path,
    id_column: str,
    features: list[str] | None = None,
    require_new_ids: bool = False,
    time_column: str | None = None,
    label_column: str | None = None,
    normalize_features: bool = False,
    round_decimals: int | None = None,
    require_all_classes: bool = False,
    require_new_features: bool = False,
    no_examples: bool = False,
    all_features: bool = False,
    min_gap_days: float | None = None,
    delimiter: str = ",",
    group_columns: list[str] | None = None,
    require_new_groups: bool = False,
) -> dict:
    delimiter = validate_delimiter(delimiter)
    groups = group_columns or []
    if require_new_groups and not groups:
        raise ValueError("--require-new-groups needs --group-columns.")
    if len(groups) != len(set(groups)) or any(not name.strip() for name in groups):
        raise ValueError("Group columns must be unique and nonblank.")
    if set(groups).intersection({id_column, time_column, label_column, *(features or [])}):
        raise ValueError("Group columns must exclude the ID, feature, time and label columns.")
    if min_gap_days is not None:
        if not time_column:
            raise ValueError("--min-gap-days needs --time-column.")
        if not math.isfinite(min_gap_days) or min_gap_days < 0:
            raise ValueError("--min-gap-days must be finite and nonnegative.")
    if round_decimals is not None:
        if round_decimals < 0:
            raise ValueError("round_decimals must be a non-negative integer.")
        if not normalize_features:
            raise ValueError("--round-decimals needs --normalize-features.")
        if not features and not all_features:
            raise ValueError("--round-decimals needs --features or --all-features.")
    features = features or []
    if all_features:
        if features:
            raise ValueError("Choose either --features or --all-features.")
        header = read_header(train_path, delimiter)
        if set(header) != set(read_header(test_path, delimiter)):
            raise ValueError("--all-features needs the same columns in both CSV files.")
        excluded = {id_column, label_column, time_column, *groups}
        features = [name for name in header if name not in excluded]
        if not features:
            raise ValueError("--all-features found no feature columns after exclusions.")
    if require_all_classes and label_column is None:
        raise ValueError("require_all_classes needs a label column.")
    if require_new_features and not features:
        raise ValueError(
            "require_new_features needs feature columns (--features or --all-features)."
        )
    if len(features) != len(set(features)) or id_column in features:
        raise ValueError("Feature columns must be unique and must exclude the ID column.")
    if time_column is not None and (time_column == id_column or time_column in features):
        raise ValueError("The time column must be its own column.")
    columns = [id_column, *features]
    if label_column is not None and (label_column in columns or label_column == time_column):
        raise ValueError("The label column must be its own column.")
    (
        train_rows,
        train_ids,
        _,
        train_counts,
        train_labels,
        latest_train,
        earliest_train,
        train_feature_labels,
        _,
        train_groups,
        train_without_offset,
    ) = read_rows(
        train_path,
        columns,
        time_column,
        label_column,
        normalize_features,
        round_decimals,
        group_columns=groups,
        delimiter=delimiter,
    )
    (
        test_rows,
        test_ids,
        test_id_counts,
        test_counts,
        test_labels,
        latest_test,
        earliest_test,
        test_feature_labels,
        time_overlap_rows,
        test_groups,
        test_without_offset,
    ) = read_rows(
        test_path,
        columns,
        time_column,
        label_column,
        normalize_features,
        round_decimals,
        train_cutoff=latest_train,
        group_columns=groups,
        delimiter=delimiter,
    )
    shared = train_ids & test_ids
    train_by_norm: dict[str, list[str]] = {}
    for identifier in train_ids:
        train_by_norm.setdefault(identifier.strip().casefold(), []).append(identifier)
    test_by_norm: dict[str, list[str]] = {}
    for identifier in test_ids:
        test_by_norm.setdefault(identifier.strip().casefold(), []).append(identifier)
    near_norms = sorted(
        norm
        for norm, train_group in train_by_norm.items()
        if norm in test_by_norm and not set(train_group) & set(test_by_norm[norm])
    )
    near_match_ids = {"count": len(near_norms), "examples": None}
    if not no_examples:
        near_pairs = sorted(
            {
                (train_id, test_id)
                for norm in near_norms
                for train_id in train_by_norm[norm]
                for test_id in test_by_norm[norm]
            }
        )
        near_match_ids["examples"] = [list(pair) for pair in near_pairs[:5]]
    shared_id_rows = sum(test_id_counts[identifier] for identifier in shared)
    group_overlap = {}
    for column in groups:
        common = train_groups[column].keys() & test_groups[column].keys()
        group_overlap[column] = {
            "shared_values": len(common),
            "affected_test_rows": sum(test_groups[column][value] for value in common),
            "examples": None if no_examples else sorted(common)[:5],
        }
    feature_overlap = None
    if features:
        repeated = train_counts.keys() & test_counts.keys()
        matching_feature_rows = sum(test_counts[row] for row in repeated)
        feature_overlap = {
            "columns": list(features),
            "round_decimals": round_decimals,
            "distinct_shared_rows": len(repeated),
            "conflicting_label_rows": (
                sum(
                    len(train_feature_labels[row] | test_feature_labels[row]) > 1
                    for row in repeated
                )
                if label_column is not None
                else None
            ),
            "affected_test_rows": matching_feature_rows,
            "affected_test_fraction": matching_feature_rows / test_rows,
            "matching_train_test_pairs": sum(
                train_counts[row] * test_counts[row] for row in repeated
            ),
            "examples": None if no_examples else [list(row) for row in sorted(repeated)[:5]],
        }
    time_order = None
    gap_too_short = False
    if time_column:
        gap_seconds = (earliest_test - latest_train).total_seconds()
        gap_too_short = min_gap_days is not None and gap_seconds / 86400 < min_gap_days
        time_order = {
            "column": time_column,
            # All four bounds, so a one-day touch can be told apart from a
            # test period entirely inside the training one.
            "earliest_train": earliest_train.isoformat(),
            "latest_train": latest_train.isoformat(),
            "earliest_test": earliest_test.isoformat(),
            "latest_test": latest_test.isoformat(),
            "overlapping": latest_train >= earliest_test,
            # Values without an offset are read as UTC, so these counts show
            # how much of the time order rests on that assumption.
            "values_without_offset": {"train": train_without_offset, "test": test_without_offset},
            "gap_seconds": gap_seconds,
            "min_gap_days": min_gap_days,
            "affected_test_rows": time_overlap_rows,
            "affected_test_fraction": time_overlap_rows / test_rows,
        }
    label_distribution = None
    label_copy_columns = None
    if label_column is not None:
        train_classes = set(train_labels)
        test_classes = set(test_labels)
        if features:
            label_copy_columns = []
            if 2 <= len(train_classes | test_classes) < train_rows + test_rows:
                label_copy_columns = _label_copy_columns(
                    features, train_feature_labels, test_feature_labels
                )
        missing_somewhere = sorted(train_classes ^ test_classes)
        label_distribution = {
            "column": label_column,
            "train_counts": dict(sorted(train_labels.items())),
            "test_counts": dict(sorted(test_labels.items())),
            "train_fractions": {
                label: count / train_rows for label, count in sorted(train_labels.items())
            },
            "test_fractions": {
                label: count / test_rows for label, count in sorted(test_labels.items())
            },
            "missing_in_test": sorted(train_classes - test_classes),
            "missing_in_train": sorted(test_classes - train_classes),
        }
    else:
        missing_somewhere = []
    requirements = [
        *(["new IDs"] if require_new_ids else []),
        *(["new groups"] if require_new_groups else []),
        *(["new feature rows"] if require_new_features else []),
        *(["time order"] if time_order else []),
        *([f"minimum time gap of {min_gap_days} days"] if min_gap_days is not None else []),
        *(["all classes in both splits"] if require_all_classes else []),
    ]
    failed = (
        (require_new_ids and shared)
        or (require_new_groups and any(g["shared_values"] for g in group_overlap.values()))
        or (
            require_new_features
            and feature_overlap is not None
            and feature_overlap["distinct_shared_rows"] > 0
        )
        or (time_order and time_order["overlapping"])
        or gap_too_short
        or (require_all_classes and missing_somewhere)
    )
    report = {
        "train_rows": train_rows,
        "test_rows": test_rows,
        "train_unique_ids": len(train_ids),
        "test_unique_ids": len(test_ids),
        "shared_ids": len(shared),
        "shared_id_examples": None if no_examples else sorted(shared)[:5],
        "near_match_ids": near_match_ids,
        "affected_test_rows": shared_id_rows,
        "affected_test_fraction": shared_id_rows / test_rows,
        "group_overlap": group_overlap or None,
        "exact_feature_overlap": feature_overlap,
        "time_order": time_order,
        "label_distribution": label_distribution,
        "label_copy_columns": label_copy_columns,
        "requirement": " and ".join(requirements) or "inspect only",
        "status": ("FAIL" if failed else "PASS") if requirements else "INFO",
        "limitation": (
            "Only the selected IDs, group values and features are compared. "
            "Matching feature values can occur in independent records. "
            "Timestamps are compared as instants and do not by themselves show "
            "that the split predates the outcomes. "
            "Disjoint IDs do not rule out other leakage or prove model quality."
        ),
    }
    return report
