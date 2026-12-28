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


def test_blank_checked_value_exits_two(tmp_path: Path, capsys) -> None:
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
    captured = capsys.readouterr()
    assert 'preds.csv: blank checked value at line 2 in column "pred".' in captured.err
    assert captured.out == ""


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


def _run_with_labels(tmp_path: Path, test_text: str, preds_text: str, *extra: str) -> int:
    test_csv = _write_csv(tmp_path / "test.csv", test_text)
    preds_csv = _write_csv(tmp_path / "preds.csv", preds_text)
    return main(
        [
            "check-predictions",
            str(test_csv),
            str(preds_csv),
            "--id-column",
            "id",
            "--prediction-column",
            "pred",
            "--label-column",
            "label",
            "--json",
            *extra,
        ]
    )


def test_matching_labels_in_different_row_order_exit_zero(tmp_path: Path, capsys) -> None:
    code = _run_with_labels(tmp_path, "id,label\nA,1\nB,0\n", "id,pred,label\nB,1,0\nA,0,1\n")
    assert code == 0
    report = json.loads(capsys.readouterr().out)
    assert report["label_mismatches"] == {"count": 0, "examples": []}


def test_swapped_labels_exit_one_with_sorted_examples(tmp_path: Path, capsys) -> None:
    code = _run_with_labels(
        tmp_path, "id,label\nA,1\nB,0\nC,1\n", "id,pred,label\nC,1,0\nA,0,0\nB,0,1\n"
    )
    assert code == 1
    report = json.loads(capsys.readouterr().out)
    assert report["label_mismatches"] == {"count": 3, "examples": ["A", "B", "C"]}


def test_repeated_id_with_one_wrong_label_counts_once(tmp_path: Path, capsys) -> None:
    code = _run_with_labels(tmp_path, "id,label\nA,1\n", "id,pred,label\nA,1,1\nA,1,0\nA,1,0\n")
    assert code == 1
    report = json.loads(capsys.readouterr().out)
    assert report["label_mismatches"] == {"count": 1, "examples": ["A"]}


def test_label_mismatch_no_examples_and_text_output(tmp_path: Path, capsys) -> None:
    code = _run_with_labels(tmp_path, "id,label\nA,1\n", "id,pred,label\nA,1,0\n", "--no-examples")
    assert code == 1
    report = json.loads(capsys.readouterr().out)
    assert report["label_mismatches"] == {"count": 1, "examples": None}
    assert (
        check_predictions(tmp_path / "test.csv", tmp_path / "preds.csv", "id", "pred")[
            "label_mismatches"
        ]
        is None
    )


def test_label_column_text_output(tmp_path: Path, capsys) -> None:
    test_csv = _write_csv(tmp_path / "test.csv", "id,label\nA,1\n")
    preds_csv = _write_csv(tmp_path / "preds.csv", "id,pred,label\nA,1,0\n")
    code = main(
        [
            "check-predictions",
            str(test_csv),
            str(preds_csv),
            "--id-column",
            "id",
            "--prediction-column",
            "pred",
            "--label-column",
            "label",
        ]
    )
    assert code == 1
    assert "Label mismatches: 1\n  Examples: A" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("test_text", "preds_text", "label"),
    [
        ("id,label\nA,1\n", "id,pred\nA,1\n", "label"),
        ("id,label\nA,\n", "id,pred,label\nA,1,1\n", "label"),
        ("id,label\nA,1\n", "id,pred,label\nA,1, \n", "label"),
        ("id,label\nA,1\n", "id,pred,label\nA,1,1\n", "pred"),
        ("id,label\nA,1\n", "id,pred,label\nA,1,1\n", "id"),
    ],
)
def test_invalid_label_column_exits_two(tmp_path: Path, test_text, preds_text, label) -> None:
    test_csv = _write_csv(tmp_path / "test.csv", test_text)
    preds_csv = _write_csv(tmp_path / "preds.csv", preds_text)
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
                "--label-column",
                label,
            ]
        )
    assert exc.value.code == 2


@pytest.mark.parametrize("delimiter,cli_value", [("\t", "tab"), (";", ";")])
def test_delimited_predictions_match_quoted_ids(tmp_path, capsys, delimiter, cli_value):
    key = f"one{delimiter}two"
    test = _write_csv(tmp_path / "test.txt", f'id{delimiter}label\n"{key}"{delimiter}1\n')
    preds = _write_csv(tmp_path / "preds.txt", f'id{delimiter}pred\n"{key}"{delimiter}0.5\n')
    report = check_predictions(test, preds, "id", "pred", delimiter=delimiter)
    assert report["test_rows"] == 1
    assert report["prediction_rows"] == 1
    assert report["coverage"] == 1.0
    assert report["missing_predictions"]["count"] == 0
    code = main(
        [
            "check-predictions",
            str(test),
            str(preds),
            "--id-column",
            "id",
            "--prediction-column",
            "pred",
            "--delimiter",
            cli_value,
            "--json",
        ]
    )
    assert code == 0
    assert json.loads(capsys.readouterr().out) == report


@pytest.mark.parametrize("delimiter", ["", "ab", '"', "\r", "\n"])
def test_invalid_prediction_delimiter_exits_two(tmp_path, capsys, delimiter):
    test = _write_csv(tmp_path / "test.csv", "id,label\nA,1\n")
    preds = _write_csv(tmp_path / "preds.csv", "id,pred\nA,0.5\n")
    with pytest.raises(ValueError, match="delimiter"):
        check_predictions(test, preds, "id", "pred", delimiter=delimiter)
    with pytest.raises(SystemExit) as exc:
        main(
            [
                "check-predictions",
                str(test),
                str(preds),
                "--id-column",
                "id",
                "--prediction-column",
                "pred",
                "--delimiter",
                delimiter,
            ]
        )
    assert exc.value.code == 2
    error = capsys.readouterr().err
    assert "delimiter" in error
    assert "Traceback" not in error


def test_require_finite_predictions_flags_non_finite_and_text_values(tmp_path, capsys):
    import json

    test = tmp_path / "test.csv"
    preds = tmp_path / "preds.csv"
    test.write_text(
        "id,label\n"
        "id_ok_neg,0\n"
        "id_ok_exp,1\n"
        "id_nan,0\n"
        "id_cap_nan,1\n"
        "id_inf,0\n"
        "id_ninf,1\n"
        "id_overflow,0\n"
        "id_text,1\n",
        encoding="utf-8",
    )
    preds.write_text(
        "id,pred\n"
        "id_ok_neg, -3.5 \n"
        "id_ok_exp,2.5E+3\n"
        "id_nan,nan\n"
        "id_cap_nan,NaN\n"
        "id_inf,inf\n"
        "id_ninf,-inf\n"
        "id_overflow,1e999\n"
        "id_text,cat\n",
        encoding="utf-8",
    )

    exit_code = main(
        [
            "check-predictions",
            str(test),
            str(preds),
            "--id-column",
            "id",
            "--prediction-column",
            "pred",
            "--require-finite-predictions",
            "--json",
        ]
    )
    assert exit_code == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["coverage"] == 1.0
    assert payload["missing_predictions"]["count"] == 0
    assert payload["extra_predictions"]["count"] == 0
    assert payload["repeated_predictions"]["count"] == 0
    assert payload["invalid_predictions"] == {
        "count": 6,
        "examples": ["id_cap_nan", "id_inf", "id_nan", "id_ninf", "id_overflow"],
    }


def test_require_finite_predictions_valid_numbers_exit_zero_and_default_omits(tmp_path, capsys):
    import json

    test = tmp_path / "test.csv"
    preds_ok = tmp_path / "preds_ok.csv"
    preds_text = tmp_path / "preds_text.csv"
    test.write_text("id,label\na,0\nb,1\nc,0\nd,1\n", encoding="utf-8")
    preds_ok.write_text("id,pred\na,-3.5\nb,1e-5\nc,0\nd,2.5E+3\n", encoding="utf-8")
    preds_text.write_text("id,pred\na,cat\nb,dog\nc,nan\nd,inf\n", encoding="utf-8")

    exit_ok = main(
        [
            "check-predictions",
            str(test),
            str(preds_ok),
            "--id-column",
            "id",
            "--prediction-column",
            "pred",
            "--require-finite-predictions",
            "--json",
        ]
    )
    assert exit_ok == 0
    payload_ok = json.loads(capsys.readouterr().out)
    assert payload_ok["invalid_predictions"] == {"count": 0, "examples": []}

    exit_default = main(
        [
            "check-predictions",
            str(test),
            str(preds_text),
            "--id-column",
            "id",
            "--prediction-column",
            "pred",
            "--json",
        ]
    )
    assert exit_default == 0
    payload_default = json.loads(capsys.readouterr().out)
    assert payload_default["invalid_predictions"] is None


def test_require_finite_predictions_counts_repeated_once_includes_extra_and_text_mode(
    tmp_path, capsys
):
    import json

    test = tmp_path / "test.csv"
    preds = tmp_path / "preds.csv"
    test.write_text("id,label\na1,0\nb2,1\n", encoding="utf-8")
    preds.write_text("id,pred\na1,nan\na1,inf\nb2,0.5\nextra_bad,cat\n", encoding="utf-8")

    exit_text = main(
        [
            "check-predictions",
            str(test),
            str(preds),
            "--id-column",
            "id",
            "--prediction-column",
            "pred",
            "--require-finite-predictions",
        ]
    )
    assert exit_text == 1
    out = capsys.readouterr().out
    assert "Invalid predictions: 2" in out
    assert "  Examples: a1, extra_bad" in out
    assert "Coverage: 100.0%" in out

    exit_no_ex = main(
        [
            "check-predictions",
            str(test),
            str(preds),
            "--id-column",
            "id",
            "--prediction-column",
            "pred",
            "--require-finite-predictions",
            "--no-examples",
            "--json",
        ]
    )
    assert exit_no_ex == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["coverage"] == 1.0
    assert payload["invalid_predictions"] == {"count": 2, "examples": None}

    exit_no_ex_text = main(
        [
            "check-predictions",
            str(test),
            str(preds),
            "--id-column",
            "id",
            "--prediction-column",
            "pred",
            "--require-finite-predictions",
            "--no-examples",
        ]
    )
    assert exit_no_ex_text == 1
    out_no_ex = capsys.readouterr().out
    assert "Invalid predictions: 2" in out_no_ex
    assert "Examples:" not in out_no_ex


def test_require_finite_predictions_api(tmp_path):
    from ml_failure_lab.prediction_check import check_predictions

    test = tmp_path / "test.csv"
    preds = tmp_path / "preds.csv"
    test.write_text("id\nx\ny\n", encoding="utf-8")
    preds.write_text("id,pred\nx,nan\ny,0.25\n", encoding="utf-8")

    default_res = check_predictions(test, preds, "id", "pred")
    assert default_res["invalid_predictions"] is None

    strict_res = check_predictions(test, preds, "id", "pred", require_finite_predictions=True)
    assert strict_res["coverage"] == 1.0
    assert strict_res["invalid_predictions"] == {"count": 1, "examples": ["x"]}
