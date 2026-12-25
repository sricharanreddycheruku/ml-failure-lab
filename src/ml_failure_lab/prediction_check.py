"""Match a predictions CSV to test rows by ID."""

import csv
from collections import Counter
from pathlib import Path


def _read_ids(path: Path, columns: list[str]) -> list[str]:
    """Read a CSV and return the ID column values."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        header = reader.fieldnames
        if not header or len(header) != len(set(header)):
            raise ValueError(f"{path.name}: CSV needs a nonempty, unique header.")
        missing = set(columns) - set(header)
        if missing:
            raise ValueError(f"{path.name}: missing columns: {', '.join(sorted(missing))}.")
        ids: list[str] = []
        for row in reader:
            line = reader.line_num
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"{path.name}: malformed CSV record at line {line}.")
            for column in columns:
                if not row[column].strip():
                    raise ValueError(f"{path.name}: blank checked value at line {line}.")
            ids.append(row[columns[0]])
        if not ids:
            raise ValueError(f"{path.name}: evaluation needs nonempty file.")
    return ids


def check_predictions(
    test_path: Path,
    predictions_path: Path,
    id_column: str,
    prediction_column: str,
    *,
    no_examples: bool = False,
) -> dict:
    test_ids = _read_ids(test_path, [id_column])
    test_id_set = set(test_ids)
    if len(test_ids) != len(test_id_set):
        raise ValueError(f"{test_path.name}: repeated ID in test file.")

    prediction_ids = _read_ids(predictions_path, [id_column, prediction_column])
    prediction_counts = Counter(prediction_ids)

    missing = sorted(test_id_set - set(prediction_counts))
    extra = sorted(set(prediction_counts) - test_id_set)
    repeated = sorted(pid for pid, count in prediction_counts.items() if count > 1)

    covered = sum(1 for tid in test_id_set if prediction_counts.get(tid, 0) >= 1)
    coverage = covered / len(test_ids)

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
    }
