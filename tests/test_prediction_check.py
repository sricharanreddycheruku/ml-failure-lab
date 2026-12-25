"""Tests for check-predictions and the CLI command."""

import json
import math
from pathlib import Path

import pytest

from ml_failure_lab.cli import main
from ml_failure_lab.prediction_check import check_predictions


def _write_csv(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def test_reordered_rows_match_with_exit_zero(tmp_path: Path, capsys) -> None:
    test_csv = _write_csv(tmp_path / "test.csv", "id,label\nA,1\nB,0\nC,1\n")
    preds_csv = _write_csv(tmp_path / "preds.csv", "id,pred\nC,1\nA,0\nB,0\n")

    exit_code = main(
        [
            "check-predictions",
            str(test_csv),
            str(preds_csv),
            "--id-column",
            "id",
            "--prediction-column",
            "pred",
            "--json",
        ]
    )
    assert exit_code == 0
    report = json.loads(capsys.readouterr().out)
    assert report["test_rows"] == 3
    assert report["prediction_rows"] == 3
    assert math.isclose(report["coverage"], 1.0, rel_tol=1e-5, abs_tol=1e-5)
    assert report["missing_predictions"] == {"count": 0, "examples": []}
    assert report["extra_predictions"] == {"count": 0, "examples": []}
    assert report["repeated_predictions"] == {"count": 0, "examples": []}


def test_missing_extra_and_repeated_ids_exit_one(tmp_path: Path, capsys) -> None:
    test_csv = _write_csv(
        tmp_path / "test.csv",
        "id,label\nT1,0\nT2,1\nT3,0\nT4,1\nT5,0\nT6,1\nT7,0\nT8,1\n",
    )
    # Missing T2..T8 (7 missing -> capped to 5 sorted examples)
    # Extra E1..E6 (6 extra -> capped to 5 sorted examples)
    # Repeated T1 (2 times) and E1 (2 times)
    preds_csv = _write_csv(
        tmp_path / "preds.csv",
        "id,pred\nT1,0\nT1,1\nE6,0\nE5,0\nE4,0\nE3,0\nE2,0\nE1,0\nE1,1\n",
    )

    exit_code = main(
        [
            "check-predictions",
            str(test_csv),
            str(preds_csv),
            "--id-column",
            "id",
            "--prediction-column",
            "pred",
            "--json",
        ]
    )
    assert exit_code == 1
    report = json.loads(capsys.readouterr().out)
    assert report["test_rows"] == 8
    assert report["prediction_rows"] == 9
    assert math.isclose(report["coverage"], 1 / 8, rel_tol=1e-5, abs_tol=1e-5)
    assert report["missing_predictions"] == {
        "count": 7,
        "examples": ["T2", "T3", "T4", "T5", "T6"],
    }
    assert report["extra_predictions"] == {
        "count": 6,
        "examples": ["E1", "E2", "E3", "E4", "E5"],
    }
    assert report["repeated_predictions"] == {
        "count": 2,
        "examples": ["E1", "T1"],
    }


def test_text_output_shows_counts_and_examples(tmp_path: Path, capsys) -> None:
    test_csv = _write_csv(tmp_path / "test.csv", "id,label\nA,0\nB,1\nC,0\n")
    preds_csv = _write_csv(tmp_path / "preds.csv", "id,pred\nA,0\nA,1\nD,0\n")

    exit_code = main(
        [
            "check-predictions",
            str(test_csv),
            str(preds_csv),
            "--id-column",
            "id",
            "--prediction-column",
            "pred",
        ]
    )
    assert exit_code == 1
    output = capsys.readouterr().out
    assert "Test rows: 3" in output
    assert "Prediction rows: 3" in output
    assert "Coverage: 33.3%" in output
    assert "Missing predictions: 2" in output
    assert "Examples: B, C" in output
    assert "Extra predictions: 1" in output
    assert "Examples: D" in output
    assert "Repeated predictions: 1" in output
    assert "Examples: A" in output


def test_missing_prediction_column_exits_two(tmp_path: Path) -> None:
    test_csv = _write_csv(tmp_path / "test.csv", "id,label\nA,0\n")
    preds_csv = _write_csv(tmp_path / "preds.csv", "id,score\nA,0.5\n")

    with pytest.raises(SystemExit) as exc:
        main(
            [
                "check-predictions",
                str(test_csv),
                str(preds_csv),
                "--id-column",
                "id",
                "--prediction-column",
                "pred",
            ]
        )
    assert exc.value.code == 2


def test_blank_checked_value_exits_two(tmp_path: Path) -> None:
    test_csv = _write_csv(tmp_path / "test.csv", "id,label\nA,0\n")
    preds_csv = _write_csv(tmp_path / "preds.csv", "id,pred\nA, \n")

    with pytest.raises(SystemExit) as exc:
        main(
            [
                "check-predictions",
                str(test_csv),
                str(preds_csv),
                "--id-column",
                "id",
                "--prediction-column",
                "pred",
            ]
        )
    assert exc.value.code == 2


def test_malformed_csv_exits_two(tmp_path: Path) -> None:
    test_csv = _write_csv(tmp_path / "test.csv", "id,label\nA,0\n")
    preds_csv = _write_csv(tmp_path / "preds.csv", "id,pred\nA,0,extra\n")

    with pytest.raises(SystemExit) as exc:
        main(
            [
                "check-predictions",
                str(test_csv),
                str(preds_csv),
                "--id-column",
                "id",
                "--prediction-column",
                "pred",
            ]
        )
    assert exc.value.code == 2


def test_empty_csv_exits_two(tmp_path: Path) -> None:
    test_csv = _write_csv(tmp_path / "test.csv", "id,label\n")
    preds_csv = _write_csv(tmp_path / "preds.csv", "id,pred\nA,0\n")

    with pytest.raises(SystemExit) as exc:
        main(
            [
                "check-predictions",
                str(test_csv),
                str(preds_csv),
                "--id-column",
                "id",
                "--prediction-column",
                "pred",
            ]
        )
    assert exc.value.code == 2


def test_repeated_test_id_exits_two(tmp_path: Path) -> None:
    test_csv = _write_csv(tmp_path / "test.csv", "id,label\nA,0\nA,1\n")
    preds_csv = _write_csv(tmp_path / "preds.csv", "id,pred\nA,0\n")

    with pytest.raises(ValueError, match="repeated ID"):
        check_predictions(test_csv, preds_csv, "id", "pred")

    with pytest.raises(SystemExit) as exc:
        main(
            [
                "check-predictions",
                str(test_csv),
                str(preds_csv),
                "--id-column",
                "id",
                "--prediction-column",
                "pred",
            ]
        )
    assert exc.value.code == 2


def test_no_examples_json_omits_ids_and_preserves_counts(tmp_path: Path, capsys) -> None:
    test_csv = _write_csv(tmp_path / "test.csv", "id,label\nPAT-1,0\nPAT-2,1\nPAT-3,0\n")
    preds_csv = _write_csv(tmp_path / "preds.csv", "id,pred\nPAT-1,0\nPAT-1,1\nEXT-9,0\n")

    exit_code = main(
        [
            "check-predictions",
            str(test_csv),
            str(preds_csv),
            "--id-column",
            "id",
            "--prediction-column",
            "pred",
            "--no-examples",
            "--json",
        ]
    )
    assert exit_code == 1
    raw = capsys.readouterr().out
    for sensitive_id in ("PAT-1", "PAT-2", "PAT-3", "EXT-9"):
        assert sensitive_id not in raw
    report = json.loads(raw)
    assert report["test_rows"] == 3
    assert report["prediction_rows"] == 3
    assert math.isclose(report["coverage"], 1 / 3, rel_tol=1e-5, abs_tol=1e-5)
    assert report["missing_predictions"] == {"count": 2, "examples": None}
    assert report["extra_predictions"] == {"count": 1, "examples": None}
    assert report["repeated_predictions"] == {"count": 1, "examples": None}


def test_no_examples_json_sets_null_when_counts_are_zero(tmp_path: Path, capsys) -> None:
    test_csv = _write_csv(tmp_path / "test.csv", "id,label\nPAT-1,0\nPAT-2,1\n")
    preds_csv = _write_csv(tmp_path / "preds.csv", "id,pred\nPAT-2,1\nPAT-1,0\n")

    exit_code = main(
        [
            "check-predictions",
            str(test_csv),
            str(preds_csv),
            "--id-column",
            "id",
            "--prediction-column",
            "pred",
            "--no-examples",
            "--json",
        ]
    )
    assert exit_code == 0
    raw = capsys.readouterr().out
    for sensitive_id in ("PAT-1", "PAT-2"):
        assert sensitive_id not in raw
    report = json.loads(raw)
    assert report["missing_predictions"] == {"count": 0, "examples": None}
    assert report["extra_predictions"] == {"count": 0, "examples": None}
    assert report["repeated_predictions"] == {"count": 0, "examples": None}


def test_no_examples_text_omits_examples_lines_and_ids(tmp_path: Path, capsys) -> None:
    test_csv = _write_csv(tmp_path / "test.csv", "id,label\nPAT-1,0\nPAT-2,1\nPAT-3,0\n")
    preds_csv = _write_csv(tmp_path / "preds.csv", "id,pred\nPAT-1,0\nPAT-1,1\nEXT-9,0\n")

    exit_code = main(
        [
            "check-predictions",
            str(test_csv),
            str(preds_csv),
            "--id-column",
            "id",
            "--prediction-column",
            "pred",
            "--no-examples",
        ]
    )
    assert exit_code == 1
    output = capsys.readouterr().out
    assert "Test rows: 3" in output
    assert "Prediction rows: 3" in output
    assert "Coverage: 33.3%" in output
    assert "Missing predictions: 2" in output
    assert "Extra predictions: 1" in output
    assert "Repeated predictions: 1" in output
    assert "Examples:" not in output
    for sensitive_id in ("PAT-1", "PAT-2", "PAT-3", "EXT-9"):
        assert sensitive_id not in output
