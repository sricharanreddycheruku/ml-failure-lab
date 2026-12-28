"""Match a predictions CSV to test rows by ID."""

import csv
import math
from collections import Counter
from pathlib import Path

from ml_failure_lab.csv_input import validate_delimiter


def _read_rows(path: Path, columns: list[str], delimiter: str = ",") -> list[list[str]]:
    """Read a CSV and return the checked column values of each row."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, delimiter=delimiter, strict=True)
        header = reader.fieldnames
        if not header or len(header) != len(set(header)):
            raise ValueError(f"{path.name}: CSV needs a nonempty, unique header.")
        missing = set(columns) - set(header)
        if missing:
            raise ValueError(f"{path.name}: missing columns: {', '.join(sorted(missing))}.")
        rows: list[list[str]] = []
        for row in reader:
            line = reader.line_num
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"{path.name}: malformed CSV record at line {line}.")
            for column in columns:
                if not row[column].strip():
                    raise ValueError(
                        f'{path.name}: blank checked value at line {line} in column "{column}".'
                    )
            rows.append([row[column] for column in columns])
        if not rows:
            raise ValueError(f"{path.name}: evaluation needs nonempty file.")
    return rows


def _is_finite_float(raw: str) -> bool:
    try:
        return math.isfinite(float(raw.strip()))
    except (ValueError, OverflowError):
        return False


def check_predictions(
    test_path: Path,
    predictions_path: Path,
    id_column: str,
    prediction_column: str,
    *,
    label_column: str | None = None,
    require_finite_predictions: bool = False,
    no_examples: bool = False,
    delimiter: str = ",",
) -> dict:
    delimiter = validate_delimiter(delimiter)
    if label_column in (id_column, prediction_column):
        raise ValueError("label column must differ from the ID and prediction columns.")
    label_columns = [] if label_column is None else [label_column]
    test_rows = _read_rows(test_path, [id_column, *label_columns], delimiter)
    test_ids = [row[0] for row in test_rows]
    test_id_set = set(test_ids)
    if len(test_ids) != len(test_id_set):
        raise ValueError(f"{test_path.name}: repeated ID in test file.")

    prediction_rows = _read_rows(
        predictions_path, [id_column, prediction_column, *label_columns], delimiter
    )
    prediction_ids = [row[0] for row in prediction_rows]
    prediction_counts = Counter(prediction_ids)

    missing = sorted(test_id_set - set(prediction_counts))
    extra = sorted(set(prediction_counts) - test_id_set)
    repeated = sorted(pid for pid, count in prediction_counts.items() if count > 1)

    covered = sum(1 for tid in test_id_set if prediction_counts.get(tid, 0) >= 1)
    coverage = covered / len(test_ids)

    label_mismatches = None
    if label_column is not None:
        test_labels = {row[0]: row[1] for row in test_rows}
        mismatched = sorted(
            {
                row[0]
                for row in prediction_rows
                if row[0] in test_labels and row[2] != test_labels[row[0]]
            }
        )
        label_mismatches = {
            "count": len(mismatched),
            "examples": None if no_examples else mismatched[:5],
        }

    invalid_predictions = None
    if require_finite_predictions:
        invalid = sorted({row[0] for row in prediction_rows if not _is_finite_float(row[1])})
        invalid_predictions = {
            "count": len(invalid),
            "examples": None if no_examples else invalid[:5],
        }

    return {
        "test_rows": len(test_ids),
        "prediction_rows": len(prediction_ids),
        "coverage": coverage,
        "missing_predictions": {
            "count": len(missing),
            "examples": None if no_examples else missing[:5],
        },
        "extra_predictions": {
            "count": len(extra),
            "examples": None if no_examples else extra[:5],
        },
        "repeated_predictions": {
            "count": len(repeated),
            "examples": None if no_examples else repeated[:5],
        },
        "label_mismatches": label_mismatches,
        "invalid_predictions": invalid_predictions,
    }
