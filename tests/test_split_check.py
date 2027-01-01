import csv
import json
import os
import subprocess
import sys

import pytest

from ml_failure_lab.cli import main
from ml_failure_lab.split_check import check_split, normalize_feature


def write_csv(path, rows, header=("source_id", "feature")):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)
    return path


def test_near_match_ids_case_space_exact_and_require_new(tmp_path):
    train = write_csv(tmp_path / "train.csv", [("P01", "1"), ("P02", "2"), ("P03", "3")])
    test = write_csv(tmp_path / "test.csv", [("p01", "1"), ("P02 ", "2"), ("P03", "3")])
    report = check_split(train, test, "source_id", ["feature"])
    assert report["shared_ids"] == 1
    assert report["near_match_ids"] == {
        "count": 2,
        "examples": [["P01", "p01"], ["P02", "P02 "]],
    }
    near_only_train = write_csv(tmp_path / "near_train.csv", [("P01", "1")])
    near_only_test = write_csv(tmp_path / "near_test.csv", [("p01 ", "1")])
    near_only = check_split(near_only_train, near_only_test, "source_id", require_new_ids=True)
    assert near_only["status"] == "PASS"
    assert near_only["near_match_ids"]["count"] == 1
    exact_train = write_csv(tmp_path / "exact_train.csv", [("P01", "1")])
    exact_test = write_csv(tmp_path / "exact_test.csv", [("P01", "1"), ("p01", "1")])
    exact = check_split(exact_train, exact_test, "source_id")
    assert exact["near_match_ids"] == {"count": 0, "examples": []}


def test_shared_ids_are_informational_unless_new_ids_are_required(tmp_path):
    train = write_csv(tmp_path / "train.csv", [("private-A", "1"), ("private-B", "2")])
    test = write_csv(tmp_path / "test.csv", [("private-A", "1"), ("private-A", "1")])
    report = check_split(train, test, "source_id", ["feature"])
    assert report["status"] == "INFO"
    assert report["shared_ids"] == 1
    assert report["affected_test_rows"] == 2
    assert report["affected_test_fraction"] == 1.0
    assert report["exact_feature_overlap"] == {
        "columns": ["feature"],
        "round_decimals": None,
        "distinct_shared_rows": 1,
        "affected_test_rows": 2,
        "affected_test_fraction": 1.0,
        "matching_train_test_pairs": 2,
        "conflicting_label_rows": None,
        "examples": [["1"]],
    }
    assert report["shared_id_examples"] == ["private-A"]
    assert check_split(train, test, "source_id", require_new_ids=True)["status"] == "FAIL"


def test_duplicate_features_do_not_prove_shared_source_identity(tmp_path):
    train = write_csv(tmp_path / "train.csv", [("A", "1"), ("A", "1")])
    test = write_csv(tmp_path / "test.csv", [("B", "1"), ("B", "1"), ("C", "1")])
    report = check_split(train, test, "source_id", ["feature"], True)
    assert report["status"] == "PASS"
    assert report["shared_ids"] == 0
    assert report["exact_feature_overlap"]["matching_train_test_pairs"] == 6
    assert report["exact_feature_overlap"]["affected_test_rows"] == 3


def test_csv_matching_is_exact_and_supports_quoted_unicode(tmp_path):
    train = write_csv(tmp_path / "train.csv", [("α,one", "1.0")])
    test = write_csv(tmp_path / "test.csv", [("α,one", "1")])
    report = check_split(train, test, "source_id", ["feature"])
    assert report["shared_ids"] == 1
    assert report["exact_feature_overlap"]["distinct_shared_rows"] == 0


def test_valid_multiline_fields_are_supported(tmp_path):
    train = write_csv(tmp_path / "train.csv", [("A\nB", "1"), ("C", "2")])
    test = write_csv(tmp_path / "test.csv", [("A\nB", "1"), ("D", "3")])
    report = check_split(train, test, "source_id", ["feature"], require_new_ids=True)
    assert report["status"] == "FAIL"
    assert report["shared_ids"] == 1
    assert report["train_rows"] == 2
    assert report["test_rows"] == 2


@pytest.mark.parametrize(
    "contents,match",
    [
        ("", "header"),
        ("source_id,source_id\nA,B\n", "unique header"),
        ("other,feature\nA,1\n", "missing columns"),
        ("source_id,feature\n", "nonempty"),
        ("source_id,feature\n ,1\n", "blank"),
        ("source_id,feature\nA\n", "malformed"),
        ("source_id,feature\nA,1,extra\n", "malformed"),
        ('source_id,feature\n"A\nB",1\nC,2,extra\n', "malformed CSV record at line 4"),
        ('source_id,feature\n"A\nB",1\nC, \n', 'blank checked value at line 4 in column "feature"'),
    ],
)
def test_invalid_input_is_not_reported_as_clean(tmp_path, contents, match):
    train = tmp_path / "train.csv"
    train.write_text(contents)
    test = write_csv(tmp_path / "test.csv", [("B", "1")])
    with pytest.raises(ValueError, match=match):
        check_split(train, test, "source_id", ["feature"])


@pytest.mark.parametrize("column", ["source_id", "feature", "observed_at", "label"])
def test_first_blank_checked_column_is_named(tmp_path, column):
    header = ("source_id", "feature", "observed_at", "label")
    valid_row = ("A", "1", "2026-05-01T00:00:00Z", "positive")
    first_blank = header.index(column)
    invalid_row = valid_row[:first_blank] + (" ",) * (len(header) - first_blank)
    train = write_csv(tmp_path / "train.csv", [invalid_row], header)
    test = write_csv(tmp_path / "test.csv", [valid_row], header)

    with pytest.raises(ValueError) as error:
        check_split(
            train, test, "source_id", ["feature"], time_column="observed_at", label_column="label"
        )

    assert str(error.value) == f'train.csv: blank checked value at line 2 in column "{column}".'


@pytest.mark.parametrize("features", [None, ["feature"]])
def test_empty_test_split_is_rejected_before_computing_fractions(tmp_path, features):
    train = write_csv(tmp_path / "train.csv", [("A", "1")])
    test = write_csv(tmp_path / "test.csv", [])
    with pytest.raises(ValueError, match="nonempty"):
        check_split(train, test, "source_id", features)


@pytest.mark.parametrize("features", [["feature", "feature"], ["source_id"]])
def test_feature_selection_excludes_ids_and_duplicate_columns(tmp_path, features):
    path = write_csv(tmp_path / "data.csv", [("A", "1")])
    with pytest.raises(ValueError, match="unique"):
        check_split(path, path, "source_id", features)


@pytest.mark.parametrize(
    "same_id,require_new,expected", [(True, False, 0), (True, True, 1), (False, True, 0)]
)
def test_cli_returns_policy_exit_code_and_machine_readable_report(
    tmp_path, same_id, require_new, expected
):
    train = write_csv(tmp_path / "train.csv", [("A", "1")])
    test = write_csv(tmp_path / "test.csv", [("A" if same_id else "B", "2")])
    args = [
        sys.executable,
        "-m",
        "ml_failure_lab",
        "check-split",
        str(train),
        str(test),
        "--id-column",
        "source_id",
        "--json",
    ]
    if require_new:
        args.append("--require-new-ids")
    result = subprocess.run(args, text=True, capture_output=True, check=False)
    assert result.returncode == expected, result.stderr
    report = json.loads(result.stdout)
    assert report["shared_ids"] == int(same_id)
    assert report["affected_test_fraction"] == float(same_id)
    assert report["exact_feature_overlap"] is None


def test_cli_reports_each_overlap_as_a_share_of_all_test_rows(tmp_path):
    train = write_csv(tmp_path / "train.csv", [("A", "red"), ("A", "red")])
    test = write_csv(tmp_path / "test.csv", [("A", "blue"), ("A", "green"), ("B", "red")])
    args = [
        sys.executable,
        "-m",
        "ml_failure_lab",
        "check-split",
        str(train),
        str(test),
        "--id-column",
        "source_id",
        "--features",
        "feature",
    ]

    result = subprocess.run(args, text=True, capture_output=True, check=True)
    assert "Test rows with shared IDs: 2 (66.7%)" in result.stdout.splitlines()
    assert "Test rows with matching features: 1 (33.3%)" in result.stdout.splitlines()

    result = subprocess.run([*args, "--json"], text=True, capture_output=True, check=True)
    report = json.loads(result.stdout)
    assert report["affected_test_fraction"] == pytest.approx(2 / 3)
    assert report["exact_feature_overlap"]["affected_test_fraction"] == pytest.approx(1 / 3)


@pytest.mark.parametrize(
    "test_row,flags,requirement,status,exit_code",
    [
        (("B", "1"), [], "inspect only", "INFO", 0),
        (("B", "1"), ["--require-new-features"], "new feature rows", "FAIL", 1),
        (("B", "2"), ["--require-new-features"], "new feature rows", "PASS", 0),
        (
            ("B", "1"),
            ["--require-new-ids", "--require-new-features"],
            "new IDs and new feature rows",
            "FAIL",
            1,
        ),
        (
            ("A", "2"),
            ["--require-new-ids", "--require-new-features"],
            "new IDs and new feature rows",
            "FAIL",
            1,
        ),
        (
            ("B", "2"),
            ["--require-new-ids", "--require-new-features"],
            "new IDs and new feature rows",
            "PASS",
            0,
        ),
    ],
)
def test_cli_require_new_features_reports_policy_status(
    tmp_path, test_row, flags, requirement, status, exit_code
):
    train = write_csv(tmp_path / "train.csv", [("A", "1")])
    test = write_csv(tmp_path / "test.csv", [test_row])
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "ml_failure_lab",
            "check-split",
            str(train),
            str(test),
            "--id-column",
            "source_id",
            "--features",
            "feature",
            "--json",
            *flags,
        ],
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == exit_code, result.stderr
    report = json.loads(result.stdout)
    assert report["requirement"] == requirement
    assert report["status"] == status
    assert report["exact_feature_overlap"]["distinct_shared_rows"] == int(test_row[1] == "1")


def test_cli_require_new_features_without_feature_columns_exits_two(tmp_path):
    missing = tmp_path / "missing.csv"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "ml_failure_lab",
            "check-split",
            str(missing),
            str(missing),
            "--id-column",
            "source_id",
            "--require-new-features",
        ],
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 2
    assert "needs feature columns" in result.stderr
    assert "Traceback" not in result.stderr


def test_require_new_features_uses_normalized_feature_rows(tmp_path):
    train = write_csv(tmp_path / "train.csv", [("A", " New  York ")])
    test = write_csv(tmp_path / "test.csv", [("B", "new york")])
    exact = check_split(train, test, "source_id", ["feature"], require_new_features=True)
    normalized = check_split(
        train, test, "source_id", ["feature"], normalize_features=True, require_new_features=True
    )
    assert exact["status"] == "PASS"
    assert normalized["status"] == "FAIL"


def test_cli_invalid_csv_exits_two_without_traceback(tmp_path):
    train = write_csv(tmp_path / "train.csv", [("A", "1")])
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "ml_failure_lab",
            "check-split",
            str(train),
            str(train),
            "--id-column",
            "missing",
        ],
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 2
    assert "missing columns" in result.stderr
    assert "Traceback" not in result.stderr


@pytest.mark.parametrize("invalid_side", ["train", "test"])
@pytest.mark.parametrize(
    "invalid_contents", [None, b"source_id,feature\nA,\xff\n"], ids=["missing", "invalid-utf8"]
)
def test_cli_unreadable_split_input_exits_two(tmp_path, invalid_side, invalid_contents):
    valid = write_csv(tmp_path / "valid.csv", [("B", "1")])
    invalid = tmp_path / "invalid.csv"
    if invalid_contents is not None:
        invalid.write_bytes(invalid_contents)
    train, test = (invalid, valid) if invalid_side == "train" else (valid, invalid)

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "ml_failure_lab",
            "check-split",
            str(train),
            str(test),
            "--id-column",
            "source_id",
        ],
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 2
    assert result.stderr.startswith("Invalid split input:")
    assert "Traceback" not in result.stderr
    assert result.stdout == ""


def test_two_feature_columns_are_compared_as_complete_rows(tmp_path):
    header = ("source_id", "color", "size")
    train = write_csv(
        tmp_path / "train.csv",
        [
            ("train-1", "red", "small"),
            ("train-2", "blue", "large"),
        ],
        header=header,
    )
    test = write_csv(
        tmp_path / "test.csv",
        [
            ("test-1", "red", "large"),
            ("test-2", "blue", "small"),
        ],
        header=header,
    )

    report = check_split(train, test, "source_id", ["color", "size"])

    assert report["shared_ids"] == 0
    assert report["affected_test_fraction"] == 0.0
    assert report["exact_feature_overlap"] == {
        "columns": ["color", "size"],
        "round_decimals": None,
        "distinct_shared_rows": 0,
        "affected_test_rows": 0,
        "affected_test_fraction": 0.0,
        "matching_train_test_pairs": 0,
        "conflicting_label_rows": None,
        "examples": [],
    }


def test_repeated_complete_feature_rows_are_counted(tmp_path):
    header = ("source_id", "color", "size")
    train = write_csv(
        tmp_path / "train.csv",
        [
            ("train-1", "red", "small"),
            ("train-2", "red", "small"),
            ("train-3", "blue", "large"),
        ],
        header=header,
    )
    test = write_csv(
        tmp_path / "test.csv",
        [
            ("test-1", "red", "small"),
            ("test-2", "red", "small"),
            ("test-3", "green", "small"),
        ],
        header=header,
    )

    report = check_split(train, test, "source_id", ["color", "size"])

    assert report["shared_ids"] == 0
    assert report["exact_feature_overlap"] == {
        "columns": ["color", "size"],
        "round_decimals": None,
        "distinct_shared_rows": 1,
        "affected_test_rows": 2,
        "affected_test_fraction": 2 / 3,
        "matching_train_test_pairs": 4,
        "conflicting_label_rows": None,
        "examples": [["red", "small"]],
    }


def test_streamed_counts_preserve_repeated_ids_and_feature_rows_on_both_sides(tmp_path):
    train = write_csv(
        tmp_path / "train.csv",
        [("A", "red"), ("A", "red"), ("B", "blue")],
    )
    test = write_csv(
        tmp_path / "test.csv",
        [("A", "red"), ("C", "red"), ("C", "blue")],
    )

    report = check_split(train, test, "source_id", ["feature"])

    assert report["train_rows"] == 3
    assert report["test_rows"] == 3
    assert report["shared_ids"] == 1
    assert report["affected_test_rows"] == 1
    assert report["affected_test_fraction"] == pytest.approx(1 / 3)
    assert report["exact_feature_overlap"] == {
        "columns": ["feature"],
        "round_decimals": None,
        "distinct_shared_rows": 2,
        "affected_test_rows": 3,
        "affected_test_fraction": 1.0,
        "matching_train_test_pairs": 5,
        "conflicting_label_rows": None,
        "examples": [["blue"], ["red"]],
    }


def test_time_column_reports_latest_train_and_earliest_test(tmp_path):
    header = ("source_id", "feature", "observed_at")
    train = write_csv(
        tmp_path / "train.csv",
        [
            ("train-1", "1", "2026-01-01"),
            ("train-2", "2", "2026-03-15T12:00:00Z"),
        ],
        header=header,
    )
    test = write_csv(
        tmp_path / "test.csv",
        [("test-1", "3", "2026-04-01T08:00:00+02:00")],
        header=header,
    )

    report = check_split(train, test, "source_id", ["feature"], time_column="observed_at")

    assert report["time_order"]["column"] == "observed_at"
    assert report["time_order"]["latest_train"] == "2026-03-15T12:00:00+00:00"
    assert report["time_order"]["earliest_test"] == "2026-04-01T06:00:00+00:00"
    assert report["time_order"]["overlapping"] is False


def test_time_overlap_counts_test_rows_by_instant(tmp_path):
    header = ("source_id", "observed_at")
    train = write_csv(
        tmp_path / "train.csv",
        [("train-1", "2026-05-01T12:00:00Z"), ("train-2", "2026-05-01T09:00:00Z")],
        header=header,
    )
    test = write_csv(
        tmp_path / "test.csv",
        [
            ("test-1", "2026-05-01T11:00:00-02:00"),  # 13:00 UTC, after training
            ("test-2", "2026-05-01T14:00:00+02:00"),  # exactly the cutoff
            ("test-2", "2026-05-01T08:00:00Z"),  # before the first training row
        ],
        header=header,
    )

    report = check_split(train, test, "source_id", time_column="observed_at")

    assert report["time_order"]["affected_test_rows"] == 2
    assert report["time_order"]["affected_test_fraction"] == 2 / 3


def test_overlapping_time_ranges_are_reported(tmp_path):
    header = ("source_id", "feature", "observed_at")
    train = write_csv(tmp_path / "train.csv", [("train-1", "1", "2026-05-01")], header=header)
    test = write_csv(tmp_path / "test.csv", [("test-1", "2", "2026-05-01")], header=header)

    report = check_split(train, test, "source_id", time_column="observed_at")

    assert report["time_order"]["overlapping"] is True
    assert report["time_order"]["latest_train"] == report["time_order"]["earliest_test"]


def _offset_report(tmp_path, train_times, test_times):
    header = ("source_id", "feature", "observed_at")
    train = write_csv(
        tmp_path / "train.csv",
        [(f"train-{i}", "1", value) for i, value in enumerate(train_times)],
        header=header,
    )
    test = write_csv(
        tmp_path / "test.csv",
        [(f"test-{i}", "2", value) for i, value in enumerate(test_times)],
        header=header,
    )
    report = check_split(train, test, "source_id", time_column="observed_at")
    return train, test, report["time_order"]["values_without_offset"]


@pytest.mark.parametrize(
    ("train_times", "test_times", "expected"),
    [
        (["2026-01-01T00:00:00Z"], ["2026-02-01T00:00:00+02:00"], {"train": 0, "test": 0}),
        (["2026-01-01T00:00:00"], ["2026-02-01T09:30:00"], {"train": 1, "test": 1}),
        (["2026-01-01"], ["2026-02-01T00:00:00Z"], {"train": 1, "test": 0}),
        (
            ["2026-01-01T00:00:00", "2026-01-02T00:00:00-05:00"],
            ["2026-02-01T00:00:00Z"],
            {"train": 1, "test": 0},
        ),
    ],
)
def test_time_order_counts_values_without_an_offset(tmp_path, train_times, test_times, expected):
    _, _, counts = _offset_report(tmp_path, train_times, test_times)
    assert counts == expected


@pytest.mark.parametrize(
    ("train_times", "test_times", "warns"),
    [
        (["2026-01-01T00:00:00Z"], ["2026-02-01T00:00:00+02:00"], False),
        (["2026-01-01T00:00:00"], ["2026-02-01T09:30:00"], False),
        (["2026-01-01T00:00:00", "2026-01-02T00:00:00Z"], ["2026-02-01T00:00:00Z"], True),
        (["2026-01-01T00:00:00Z"], ["2026-02-01T09:30:00"], True),
    ],
)
def test_cli_warns_only_when_offsets_are_mixed_across_the_files(
    tmp_path, train_times, test_times, warns
):
    train, test, _ = _offset_report(tmp_path, train_times, test_times)
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "ml_failure_lab",
            "check-split",
            str(train),
            str(test),
            "--id-column",
            "source_id",
            "--time-column",
            "observed_at",
            "--json",
        ],
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert ("have no UTC offset" in result.stderr) is warns
    assert result.stderr.count("Warning:") == int(warns)
    json.loads(result.stdout)


@pytest.mark.parametrize("as_json", [False, True])
def test_cli_exits_one_when_timestamps_tie_across_the_split(tmp_path, as_json):
    header = ("source_id", "feature", "observed_at")
    train = write_csv(
        tmp_path / "train.csv", [("train-1", "1", "2026-05-01T00:00:00Z")], header=header
    )
    test = write_csv(
        tmp_path / "test.csv", [("test-1", "2", "2026-05-01T00:00:00Z")], header=header
    )
    args = [
        sys.executable,
        "-m",
        "ml_failure_lab",
        "check-split",
        str(train),
        str(test),
        "--id-column",
        "source_id",
        "--time-column",
        "observed_at",
    ]
    if as_json:
        args.append("--json")

    result = subprocess.run(args, text=True, capture_output=True, check=False)

    assert result.returncode == 1, result.stderr
    assert "Traceback" not in result.stderr
    if as_json:
        report = json.loads(result.stdout)
        assert report["time_order"]["overlapping"] is True
        assert report["time_order"]["latest_train"] == report["time_order"]["earliest_test"]
        assert report["time_order"]["affected_test_rows"] == 1
        assert report["time_order"]["affected_test_fraction"] == 1.0
    else:
        assert "Test rows at or before the latest training time: 1 (100.0%)" in result.stdout


def test_label_copy_columns_check_both_splits_and_both_directions(tmp_path):
    header = ("id", "code", "unique", "constant", "almost", "flipped", "label")
    train = write_csv(
        tmp_path / "train.csv",
        [("1", "yes", "a", "x", "y", "a", "1"), ("2", "no", "b", "x", "n", "b", "0")],
        header,
    )
    test = write_csv(
        tmp_path / "test.csv",
        [("3", "yes", "c", "x", "n", "b", "1"), ("4", "no", "d", "x", "n", "a", "0")],
        header,
    )
    report = check_split(train, test, "id", all_features=True, label_column="label")
    assert report["label_copy_columns"] == ["code"]
    assert report["status"] == "INFO"
    assert check_split(train, test, "id", ["code"])["label_copy_columns"] is None
    assert check_split(train, test, "id", label_column="label")["label_copy_columns"] is None


@pytest.mark.parametrize("last_label", ["0", "1"])
def test_label_copy_columns_need_two_classes_and_a_repeated_label(tmp_path, last_label):
    header = ("id", "code", "label")
    train = write_csv(tmp_path / "train.csv", [("1", "no", "0")], header)
    code = "no" if last_label == "0" else "yes"
    test = write_csv(tmp_path / "test.csv", [("2", code, last_label)], header)
    report = check_split(train, test, "id", ["code"], label_column="label")
    assert report["label_copy_columns"] == []


def test_label_copy_columns_normalize_and_round_features_but_not_labels(tmp_path):
    header = ("id", "word", "value", "label")
    train = write_csv(
        tmp_path / "train.csv", [("1", "Yes", "1.01", "A"), ("2", "No", "2", "a")], header
    )
    test = write_csv(tmp_path / "test.csv", [("3", " yes ", "1.02", "A")], header)
    args = (train, test, "id", ["value", "word"])
    assert check_split(*args, label_column="label")["label_copy_columns"] == []
    normalized = check_split(*args, label_column="label", normalize_features=True)
    assert normalized["label_copy_columns"] == ["word"]
    rounded = check_split(*args, label_column="label", normalize_features=True, round_decimals=1)
    assert rounded["label_copy_columns"] == ["value", "word"]


def test_cli_label_copy_warning_is_informational_and_keeps_json_clean(tmp_path, capsys):
    header = ("id", "code", "label")
    train = write_csv(tmp_path / "train.csv", [("1", "yes", "1"), ("2", "no", "0")], header)
    test = write_csv(tmp_path / "test.csv", [("3", "yes", "1")], header)
    args = ["check-split", str(train), str(test), "--id-column", "id", "--features", "code"]
    assert main(args) == 0
    assert "Warning" not in capsys.readouterr().out
    args.extend(["--label-column", "label"])
    assert main([*args, "--require-new-ids"]) == 0
    assert 'Warning: possible label copies in ["code"]' in capsys.readouterr().out
    assert main([*args, "--require-new-features", "--json"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["label_copy_columns"] == ["code"]
    assert report["status"] == "FAIL"


def test_label_distribution_reports_counts_and_rare_classes_missing_from_test(tmp_path):
    header = ("source_id", "feature", "label")
    train = write_csv(
        tmp_path / "train.csv",
        [("a", "1", "common"), ("b", "2", "common"), ("c", "3", "rare")],
        header=header,
    )
    test = write_csv(
        tmp_path / "test.csv",
        [("d", "4", "common"), ("e", "5", "common")],
        header=header,
    )

    report = check_split(train, test, "source_id", label_column="label")

    assert report["label_distribution"] == {
        "column": "label",
        "train_counts": {"common": 2, "rare": 1},
        "test_counts": {"common": 2},
        "train_fractions": {"common": 2 / 3, "rare": 1 / 3},
        "test_fractions": {"common": 1.0},
        "missing_in_test": ["rare"],
        "missing_in_train": [],
    }
    assert report["status"] == "INFO"


def test_label_distribution_reports_classes_missing_from_training(tmp_path):
    header = ("source_id", "feature", "label")
    train = write_csv(tmp_path / "train.csv", [("a", "1", "common")], header=header)
    test = write_csv(
        tmp_path / "test.csv",
        [("b", "2", "common"), ("c", "3", "new-class")],
        header=header,
    )

    report = check_split(train, test, "source_id", label_column="label")

    assert report["label_distribution"]["missing_in_test"] == []
    assert report["label_distribution"]["missing_in_train"] == ["new-class"]


def test_label_column_is_distinct_from_ids_features_and_time(tmp_path):
    header = ("source_id", "feature", "label", "observed_at")
    path = write_csv(tmp_path / "data.csv", [("a", "1", "yes", "2026-01-01")], header=header)
    with pytest.raises(ValueError, match="label column must be its own column"):
        check_split(path, path, "source_id", ["feature"], label_column="feature")
    with pytest.raises(ValueError, match="label column must be its own column"):
        check_split(path, path, "source_id", time_column="observed_at", label_column="observed_at")


def test_without_a_label_column_the_report_carries_null_label_distribution(tmp_path):
    path = write_csv(tmp_path / "data.csv", [("A", "1")])
    report = check_split(path, path, "source_id")
    assert "label_distribution" in report
    assert report["label_distribution"] is None


def test_cli_label_distribution_is_json_and_null_without_label_column(tmp_path):
    header = ("source_id", "feature", "label")
    train = write_csv(
        tmp_path / "train.csv", [("a", "1", "common"), ("b", "2", "rare")], header=header
    )
    test = write_csv(tmp_path / "test.csv", [("c", "3", "common")], header=header)
    base_args = [
        sys.executable,
        "-m",
        "ml_failure_lab",
        "check-split",
        str(train),
        str(test),
        "--id-column",
        "source_id",
    ]

    without_labels = subprocess.run(
        [*base_args, "--json"], text=True, capture_output=True, check=False
    )
    with_labels = subprocess.run(
        [*base_args, "--label-column", "label", "--json"],
        text=True,
        capture_output=True,
        check=False,
    )
    text_without_labels = subprocess.run(base_args, text=True, capture_output=True, check=False)

    assert without_labels.returncode == 0
    assert with_labels.returncode == 0
    assert text_without_labels.returncode == 0
    report_without = json.loads(without_labels.stdout)
    report_with = json.loads(with_labels.stdout)
    assert "label_distribution" in report_without
    assert report_without["label_distribution"] is None
    assert {key: value for key, value in report_with.items() if key != "label_distribution"} == {
        key: value for key, value in report_without.items() if key != "label_distribution"
    }
    assert report_with["label_distribution"] == {
        "column": "label",
        "train_counts": {"common": 1, "rare": 1},
        "test_counts": {"common": 1},
        "train_fractions": {"common": 0.5, "rare": 0.5},
        "test_fractions": {"common": 1.0},
        "missing_in_test": ["rare"],
        "missing_in_train": [],
    }
    assert "Label column:" not in text_without_labels.stdout
    assert "class counts:" not in text_without_labels.stdout
    assert "Classes missing" not in text_without_labels.stdout


def test_label_distribution_fractions_match_hand_computed_shares(tmp_path):
    header = ("source_id", "feature", "label")
    train = write_csv(
        tmp_path / "train.csv",
        [("a", "1", "spam"), ("b", "2", "spam"), ("c", "3", "ham"), ("d", "4", "ham")],
        header=header,
    )
    test = write_csv(
        tmp_path / "test.csv",
        [("e", "5", "spam"), ("f", "6", "ham"), ("g", "7", "ham"), ("h", "8", "ham")],
        header=header,
    )

    distribution = check_split(train, test, "source_id", label_column="label")["label_distribution"]

    assert distribution["train_fractions"] == {"ham": 0.5, "spam": 0.5}
    assert distribution["test_fractions"] == {"ham": 0.75, "spam": 0.25}
    assert sum(distribution["train_fractions"].values()) == 1.0
    assert sum(distribution["test_fractions"].values()) == 1.0


def test_cli_label_distribution_prints_class_percentages(tmp_path):
    header = ("source_id", "feature", "label")
    train = write_csv(
        tmp_path / "train.csv",
        [(f"t{i}", str(i), "spam" if i < 3 else "ham") for i in range(10)],
        header=header,
    )
    test = write_csv(tmp_path / "test.csv", [("e", "1", "spam"), ("f", "2", "ham")], header=header)

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "ml_failure_lab",
            "check-split",
            str(train),
            str(test),
            "--id-column",
            "source_id",
            "--label-column",
            "label",
        ],
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert '  "spam": 3 (30.0%)' in result.stdout
    assert '  "ham": 7 (70.0%)' in result.stdout
    assert '  "spam": 1 (50.0%)' in result.stdout
    assert '  "ham": 1 (50.0%)' in result.stdout


def test_require_all_classes_fails_when_a_class_is_missing_from_test(tmp_path):
    header = ("source_id", "feature", "label")
    train = write_csv(
        tmp_path / "train.csv",
        [("a", "1", "common"), ("b", "2", "rare")],
        header=header,
    )
    test = write_csv(tmp_path / "test.csv", [("c", "3", "common")], header=header)

    report = check_split(train, test, "source_id", label_column="label", require_all_classes=True)

    assert report["status"] == "FAIL"
    assert report["requirement"] == "all classes in both splits"


def test_require_all_classes_fails_when_a_class_is_missing_from_train(tmp_path):
    header = ("source_id", "feature", "label")
    train = write_csv(tmp_path / "train.csv", [("a", "1", "common")], header=header)
    test = write_csv(
        tmp_path / "test.csv",
        [("b", "2", "common"), ("c", "3", "new-class")],
        header=header,
    )

    report = check_split(train, test, "source_id", label_column="label", require_all_classes=True)

    assert report["status"] == "FAIL"
    assert report["label_distribution"]["missing_in_train"] == ["new-class"]


def test_require_all_classes_passes_when_both_splits_have_the_same_classes(tmp_path):
    header = ("source_id", "feature", "label")
    train = write_csv(
        tmp_path / "train.csv",
        [("a", "1", "common"), ("b", "2", "rare")],
        header=header,
    )
    test = write_csv(
        tmp_path / "test.csv",
        [("c", "3", "common"), ("d", "4", "rare")],
        header=header,
    )

    report = check_split(train, test, "source_id", label_column="label", require_all_classes=True)

    assert report["status"] == "PASS"
    assert report["requirement"] == "all classes in both splits"


def test_require_all_classes_without_a_label_column_raises(tmp_path):
    path = write_csv(tmp_path / "data.csv", [("a", "1")])
    with pytest.raises(ValueError, match="require_all_classes needs a label column"):
        check_split(path, path, "source_id", require_all_classes=True)


def test_cli_require_all_classes_exits_1_when_a_class_is_missing(tmp_path):
    header = ("source_id", "feature", "label")
    train = write_csv(
        tmp_path / "train.csv",
        [("a", "1", "common"), ("b", "2", "rare")],
        header=header,
    )
    test = write_csv(tmp_path / "test.csv", [("c", "3", "common")], header=header)
    args = [
        sys.executable,
        "-m",
        "ml_failure_lab",
        "check-split",
        str(train),
        str(test),
        "--id-column",
        "source_id",
        "--label-column",
        "label",
        "--require-all-classes",
        "--json",
    ]

    result = subprocess.run(args, text=True, capture_output=True, check=False)

    assert result.returncode == 1, result.stderr
    assert json.loads(result.stdout)["status"] == "FAIL"


def test_cli_require_all_classes_without_label_column_exits_2(tmp_path):
    path = write_csv(tmp_path / "data.csv", [("a", "1")])
    args = [
        sys.executable,
        "-m",
        "ml_failure_lab",
        "check-split",
        str(path),
        str(path),
        "--id-column",
        "source_id",
        "--require-all-classes",
    ]

    result = subprocess.run(args, text=True, capture_output=True, check=False)

    assert result.returncode == 2
    assert "Traceback" not in result.stderr


def test_without_a_time_column_the_report_carries_no_time_order(tmp_path):
    path = write_csv(tmp_path / "data.csv", [("A", "1")])
    assert check_split(path, path, "source_id")["time_order"] is None


@pytest.mark.parametrize("contents", ["not-a-date", "2026-13-01", "2026-01-32", "31/01/2026"])
def test_unreadable_timestamps_name_the_line(tmp_path, contents):
    header = ("source_id", "feature", "observed_at")
    train = write_csv(
        tmp_path / "train.csv", [("A", "1", "2026-01-01"), ("B", "2", contents)], header=header
    )
    test = write_csv(tmp_path / "test.csv", [("C", "3", "2026-02-01")], header=header)

    with pytest.raises(ValueError, match="unreadable timestamp .* at line 3"):
        check_split(train, test, "source_id", time_column="observed_at")


def test_time_column_cannot_repeat_a_checked_column(tmp_path):
    path = write_csv(tmp_path / "data.csv", [("A", "1")])
    with pytest.raises(ValueError, match="own column"):
        check_split(path, path, "source_id", ["feature"], time_column="feature")


def test_bom_and_crlf_csv_matches_plain_utf8(tmp_path):
    # A UTF-8 BOM before the header and Windows line endings must not change
    # how the first column or a non-ASCII quoted ID is read (issue #37).
    bom_path = tmp_path / "bom.csv"
    bom_path.write_bytes(b"\xef\xbb\xbf" + 'source_id,feature\r\n"café,α",ok\r\n'.encode())
    plain_path = tmp_path / "plain.csv"
    plain_path.write_text('source_id,feature\n"café,α",ok\n', encoding="utf-8")
    test = write_csv(tmp_path / "test.csv", [("café,α", "ok")])

    bom_report = check_split(bom_path, test, "source_id", ["feature"])
    plain_report = check_split(plain_path, test, "source_id", ["feature"])

    assert bom_report == plain_report
    assert bom_report["train_rows"] == 1
    assert bom_report["shared_ids"] == 1
    assert bom_report["affected_test_rows"] == 1


def time_split(tmp_path, train_day, test_day, train_id="train-1", test_id="test-1"):
    header = ("source_id", "observed_at")
    train = write_csv(tmp_path / "train.csv", [(train_id, train_day)], header=header)
    test = write_csv(tmp_path / "test.csv", [(test_id, test_day)], header=header)
    return train, test


def test_time_order_failure_sets_status_and_requirement(tmp_path):
    train, test = time_split(tmp_path, "2026-05-02", "2026-05-01")

    report = check_split(train, test, "source_id", time_column="observed_at")

    assert report["requirement"] == "time order"
    assert report["status"] == "FAIL"


def test_time_order_pass_sets_status(tmp_path):
    train, test = time_split(tmp_path, "2026-05-01", "2026-05-02")

    report = check_split(train, test, "source_id", time_column="observed_at")

    assert report["requirement"] == "time order"
    assert report["status"] == "PASS"


@pytest.mark.parametrize(
    ("train_day", "test_id", "status"),
    [
        ("2026-05-01", "test-1", "PASS"),
        ("2026-05-03", "test-1", "FAIL"),
        ("2026-05-01", "train-1", "FAIL"),
    ],
)
def test_combined_requirements_fail_if_either_is_violated(tmp_path, train_day, test_id, status):
    train, test = time_split(tmp_path, train_day, "2026-05-02", test_id=test_id)

    report = check_split(train, test, "source_id", require_new_ids=True, time_column="observed_at")

    assert report["requirement"] == "new IDs and time order"
    assert report["status"] == status


def test_cli_exit_code_matches_json_status_for_time_order(tmp_path):
    train, test = time_split(tmp_path, "2026-05-02", "2026-05-01")
    args = ["check-split", str(train), str(test), "--id-column", "source_id"]
    args += ["--time-column", "observed_at", "--json"]

    result = subprocess.run(
        [sys.executable, "-m", "ml_failure_lab", *args],
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 1
    assert json.loads(result.stdout)["status"] == "FAIL"


@pytest.mark.parametrize(
    ("train_ids", "test_ids", "expected"),
    [
        (["a", "b"], ["c", "d"], []),
        (
            ["id-c", "id-a", "id-b", "train-only"],
            ["id-b", "id-c", "id-a", "test-only"],
            ["id-a", "id-b", "id-c"],
        ),
        (
            ["id-7", "id-2", "id-5", "id-1", "id-6", "id-3", "id-4"],
            ["id-4", "id-6", "id-1", "id-3", "id-7", "id-2", "id-5", "id-0"],
            ["id-1", "id-2", "id-3", "id-4", "id-5"],
        ),
    ],
)
def test_shared_id_examples_are_sorted_and_capped_at_five(tmp_path, train_ids, test_ids, expected):
    train = write_csv(tmp_path / "train.csv", [(identifier, "1") for identifier in train_ids])
    test = write_csv(tmp_path / "test.csv", [(identifier, "2") for identifier in test_ids])

    report = check_split(train, test, "source_id")

    assert report["shared_id_examples"] == expected


@pytest.mark.parametrize(
    ("test_ids", "expected"),
    [
        (["id-c", "id-d"], []),
        (["id-b", "id-a"], ["id-a", "id-b"]),
    ],
)
def test_cli_json_and_text_report_shared_id_examples(tmp_path, test_ids, expected):
    train = write_csv(tmp_path / "train.csv", [("id-a", "1"), ("id-b", "2")])
    test = write_csv(tmp_path / "test.csv", [(identifier, "3") for identifier in test_ids])
    base_args = [
        sys.executable,
        "-m",
        "ml_failure_lab",
        "check-split",
        str(train),
        str(test),
        "--id-column",
        "source_id",
    ]

    json_result = subprocess.run(
        [*base_args, "--json"], text=True, capture_output=True, check=False
    )
    text_result = subprocess.run(base_args, text=True, capture_output=True, check=False)

    assert json_result.returncode == 0, json_result.stderr
    assert text_result.returncode == 0, text_result.stderr
    assert json.loads(json_result.stdout)["shared_id_examples"] == expected

    lines = text_result.stdout.splitlines()
    shared_line_index = lines.index(f"Shared IDs: {len(expected)}")
    if expected:
        assert lines[shared_line_index + 1] == f"Example shared IDs: {', '.join(expected)}"
    else:
        assert "Example shared IDs:" not in text_result.stdout


def test_normalize_features_matches_rows_that_differ_only_by_case_and_spacing(tmp_path):
    header = ("source_id", "name", "city")
    train = write_csv(tmp_path / "train.csv", [("train-1", "Alice Smith ", "NYC")], header=header)
    test = write_csv(tmp_path / "test.csv", [("test-1", "alice  smith", "nyc")], header=header)

    exact = check_split(train, test, "source_id", ["name", "city"])
    normalized = check_split(train, test, "source_id", ["name", "city"], normalize_features=True)

    assert exact["exact_feature_overlap"]["distinct_shared_rows"] == 0
    assert normalized["exact_feature_overlap"] == {
        "columns": ["name", "city"],
        "round_decimals": None,
        "distinct_shared_rows": 1,
        "affected_test_rows": 1,
        "affected_test_fraction": 1.0,
        "matching_train_test_pairs": 1,
        "conflicting_label_rows": None,
        "examples": [["alice smith", "nyc"]],
    }


def test_normalize_features_does_not_match_rows_that_still_differ(tmp_path):
    header = ("source_id", "name", "city")
    train = write_csv(tmp_path / "train.csv", [("train-1", "Alice Smith", "NYC")], header=header)
    test = write_csv(tmp_path / "test.csv", [("test-1", "alice smyth", "nyc")], header=header)

    report = check_split(train, test, "source_id", ["name", "city"], normalize_features=True)

    assert report["exact_feature_overlap"]["distinct_shared_rows"] == 0


def test_cli_normalize_features_flag_is_used_in_json_and_text_output(tmp_path):
    header = ("source_id", "name", "city")
    train = write_csv(tmp_path / "train.csv", [("train-1", "Alice Smith ", "NYC")], header=header)
    test = write_csv(tmp_path / "test.csv", [("test-1", "alice  smith", "nyc")], header=header)
    base_args = [
        sys.executable,
        "-m",
        "ml_failure_lab",
        "check-split",
        str(train),
        str(test),
        "--id-column",
        "source_id",
        "--features",
        "name",
        "city",
        "--json",
    ]

    exact = subprocess.run(base_args, text=True, capture_output=True, check=False)
    normalized = subprocess.run(
        [*base_args, "--normalize-features"], text=True, capture_output=True, check=False
    )
    text = subprocess.run(
        [*base_args[:-1], "--normalize-features"], text=True, capture_output=True, check=False
    )

    assert exact.returncode == 0, exact.stderr
    assert normalized.returncode == 0, normalized.stderr
    assert text.returncode == 0, text.stderr
    assert json.loads(exact.stdout)["exact_feature_overlap"]["distinct_shared_rows"] == 0
    assert json.loads(normalized.stdout)["exact_feature_overlap"]["distinct_shared_rows"] == 1
    assert "Exact shared feature rows (normalized): 1" in text.stdout


def test_feature_overlap_examples_are_capped_and_follow_requested_column_order(tmp_path):
    header = ("source_id", "color", "rank")
    features = [
        (" Blue ", "7"),
        ("Red", "2"),
        ("Green", "6"),
        ("Red", "5"),
        ("Green", "1"),
        (" Blue ", "4"),
        ("Red", "3"),
    ]
    train = write_csv(
        tmp_path / "train.csv",
        [(f"train-{i}", *row) for i, row in enumerate(features)],
        header=header,
    )
    test = write_csv(
        tmp_path / "test.csv",
        [(f"test-{i}", *row) for i, row in enumerate(reversed(features))]
        + [("duplicate", "Green", "1")],
        header=header,
    )

    overlap = check_split(train, test, "source_id", ["rank", "color"])["exact_feature_overlap"]

    assert overlap["distinct_shared_rows"] == 7
    assert overlap["affected_test_rows"] == 8
    assert overlap["examples"] == [
        ["1", "Green"],
        ["2", "Red"],
        ["3", "Red"],
        ["4", " Blue "],
        ["5", "Red"],
    ]


@pytest.mark.parametrize(
    ("test_value", "normalize", "expected"),
    [
        ("blue", False, []),
        (" Red\nblue ", False, [[" Red\nblue "]]),
        ("red blue", True, [["red blue"]]),
    ],
)
def test_cli_reports_shared_feature_examples_in_json_and_text(
    tmp_path, test_value, normalize, expected
):
    train = write_csv(tmp_path / "train.csv", [("train", " Red\nblue ")])
    test = write_csv(tmp_path / "test.csv", [("test", test_value)])
    argv = [
        sys.executable,
        "-m",
        "ml_failure_lab",
        "check-split",
        str(train),
        str(test),
        "--id-column",
        "source_id",
        "--features",
        "feature",
    ]
    if normalize:
        argv.append("--normalize-features")

    json_result = subprocess.run([*argv, "--json"], text=True, capture_output=True, check=True)
    text_result = subprocess.run(argv, text=True, capture_output=True, check=True)

    assert json.loads(json_result.stdout)["exact_feature_overlap"]["examples"] == expected
    matching = [
        line
        for line in text_result.stdout.splitlines()
        if line.startswith("Example shared feature rows:")
    ]
    assert matching == (
        [f"Example shared feature rows: {json.dumps(expected)}"] if expected else []
    )


@pytest.mark.parametrize(
    "left,right,expected",
    [
        ("1", "1.0", 1),
        ("100", "100.0", 1),
        ("1e309", "10e308", 1),
        ("1e999999999", "10e999999998", 1),
        ("1e-999999999", "10e-1000000000", 1),
        ("1e999999999", "2e999999999", 0),
        ("0.50", "0.5", 1),
        ("1a", "1", 0),
        ("1__0", "10", 0),
        ("_10", "10", 0),
        ("10_", "10", 0),
        ("1_0", "10", 1),
        ("0.5", "0.50001", 0),
        ("-0.00", "0", 1),
        ("1e2", "100.00", 1),
        ("NaN", "1", 0),
        ("inf", "Infinity", 0),
        ("123456789012345678901234567890", "123456789012345678901234567891", 0),
    ],
)
def test_numeric_feature_normalization(tmp_path, left, right, expected):
    train = write_csv(tmp_path / "train.csv", [("1", left, "1")], ("id", "feature", "label"))
    test = write_csv(tmp_path / "test.csv", [("1.0", right, "1.0")], ("id", "feature", "label"))
    exact = check_split(train, test, "id", ["feature"], label_column="label")
    normalized = check_split(
        train, test, "id", ["feature"], label_column="label", normalize_features=True
    )
    assert exact["exact_feature_overlap"]["distinct_shared_rows"] == 0
    assert normalized["exact_feature_overlap"]["distinct_shared_rows"] == expected
    assert normalized["shared_ids"] == 0
    assert normalized["label_distribution"]["missing_in_test"] == ["1"]


@pytest.mark.parametrize(
    "left,right,expected",
    [
        ("1.00", "1", "1"),
        ("100", "100.0", "100"),
        ("10", "10.0", "10"),
        ("1e309", "10e308", "1" + "0" * 309),
        ("1e999999999", "10e999999998", "1E+999999999"),
        ("1e-999999999", "10e-1000000000", "1E-999999999"),
    ],
)
def test_cli_numeric_normalization_json(tmp_path, left, right, expected):
    train = write_csv(tmp_path / "train.csv", [("A", left)])
    test = write_csv(tmp_path / "test.csv", [("B", right)])
    args = [
        sys.executable,
        "-m",
        "ml_failure_lab",
        "check-split",
        str(train),
        str(test),
        "--id-column",
        "source_id",
        "--features",
        "feature",
        "--json",
    ]
    result = subprocess.run(
        [*args, "--normalize-features"], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
    overlap = json.loads(result.stdout)["exact_feature_overlap"]
    assert overlap["distinct_shared_rows"] == 1
    assert overlap["examples"] == [[expected]]
    text_result = subprocess.run(
        [*args[:-1], "--normalize-features"], capture_output=True, text=True, check=False
    )
    assert text_result.returncode == 0, text_result.stderr
    assert f"Example shared feature rows: {json.dumps([[expected]])}" in text_result.stdout


@pytest.mark.parametrize(
    "value,expected",
    [
        ("1e309", "1" + "0" * 309),
        ("1e1000", "1" + "0" * 1000),
        ("1e1001", "1E+1001"),
        ("1e-1000", "0." + "0" * 999 + "1"),
        ("1e-1001", "1E-1001"),
        ("1e999999999", "1E+999999999"),
        ("10e999999998", "1E+999999999"),
        ("1e-999999999", "1E-999999999"),
        ("10e-1000000000", "1E-999999999"),
        ("-2.50e999999999", "-2.5E+999999999"),
        ("0e999999999", "0"),
        ("NaN", "nan"),
        ("INF", "inf"),
    ],
)
def test_normalize_feature_extreme_exponents(value, expected):
    assert normalize_feature(value) == expected


@pytest.mark.parametrize("stamp", ["0001-01-01T00:00:00+01:00", "9999-12-31T23:59:59-01:00"])
def test_timestamp_outside_utc_range_reports_csv_location(tmp_path, stamp):
    train = write_csv(tmp_path / "train.csv", [("A", stamp)], header=("id", "time"))
    test = write_csv(tmp_path / "test.csv", [("B", "2026-01-01")], header=("id", "time"))
    with pytest.raises(ValueError, match=r"train\.csv: unreadable timestamp .* at line 2"):
        check_split(train, test, "id", time_column="time")


@pytest.mark.parametrize(
    ("test_time", "minimum", "gap_seconds", "status"),
    [
        ("2026-05-03T01:00:00Z", 2.0, 176400.0, "PASS"),
        ("2026-05-02T14:00:00+02:00", 1.5, 129600.0, "PASS"),
        ("2026-05-02T11:59:59Z", 1.5, 129599.0, "FAIL"),
        ("2026-05-01T02:00:00+02:00", 0.0, 0.0, "FAIL"),
        ("2026-04-30T23:59:59Z", 0.0, -1.0, "FAIL"),
    ],
)
def test_minimum_time_gap(tmp_path, test_time, minimum, gap_seconds, status):
    header = ("source_id", "observed_at")
    train = write_csv(tmp_path / "train.csv", [("t", "2026-05-01T00:00:00Z")], header=header)
    test = write_csv(tmp_path / "test.csv", [("s", test_time)], header=header)

    result = check_split(train, test, "source_id", time_column="observed_at", min_gap_days=minimum)
    order = result["time_order"]

    assert order["gap_seconds"] == gap_seconds
    assert order["min_gap_days"] == minimum
    assert order["overlapping"] is (gap_seconds <= 0)
    assert order["affected_test_rows"] == int(gap_seconds <= 0)
    assert result["status"] == status
    assert result["requirement"] == f"time order and minimum time gap of {minimum} days"


@pytest.mark.parametrize("value", ["-1", "nan", "inf", "-inf"])
def test_cli_rejects_invalid_minimum_time_gap(value, capsys):
    from ml_failure_lab.cli import main

    with pytest.raises(SystemExit) as exc:
        main(
            [
                "check-split",
                "train.csv",
                "test.csv",
                "--id-column=source_id",
                "--time-column=observed_at",
                f"--min-gap-days={value}",
            ]
        )
    assert exc.value.code == 2
    assert "--min-gap-days must be finite and nonnegative" in capsys.readouterr().err


def test_cli_requires_time_column_for_minimum_gap(capsys):
    from ml_failure_lab.cli import main

    with pytest.raises(SystemExit) as exc:
        main(["check-split", "train.csv", "test.csv", "--id-column=source_id", "--min-gap-days=0"])
    assert exc.value.code == 2
    assert "--min-gap-days needs --time-column" in capsys.readouterr().err


def test_cli_reports_minimum_time_gap_in_text_and_json(tmp_path, capsys):
    from ml_failure_lab.cli import main

    header = ("source_id", "observed_at")
    train = write_csv(tmp_path / "train.csv", [("t", "2026-05-01")], header=header)
    test = write_csv(tmp_path / "test.csv", [("s", "2026-05-02")], header=header)
    args = [
        "check-split",
        str(train),
        str(test),
        "--id-column=source_id",
        "--time-column=observed_at",
        "--min-gap-days=1.5",
    ]

    assert main(args) == 1
    assert "Time gap: 86400.0 seconds (minimum 1.5 days)" in capsys.readouterr().out
    assert main([*args, "--json"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["time_order"]["gap_seconds"] == 86400.0
    assert report["time_order"]["min_gap_days"] == 1.5
    assert report["time_order"]["overlapping"] is False
    assert report["status"] == "FAIL"


def test_time_order_reports_all_four_bounds(tmp_path):
    header = ("source_id", "feature", "observed_at")
    train = write_csv(
        tmp_path / "train.csv",
        [("train-1", "1", "2026-01-01"), ("train-2", "2", "2026-03-15T12:00:00Z")],
        header=header,
    )
    test = write_csv(
        tmp_path / "test.csv",
        [("test-1", "3", "2026-04-01T08:00:00+02:00"), ("test-2", "4", "2026-05-01")],
        header=header,
    )

    order = check_split(train, test, "source_id", time_column="observed_at")["time_order"]

    assert order["earliest_train"] == "2026-01-01T00:00:00+00:00"
    assert order["latest_train"] == "2026-03-15T12:00:00+00:00"
    assert order["earliest_test"] == "2026-04-01T06:00:00+00:00"  # the +02:00 offset, in UTC
    assert order["latest_test"] == "2026-05-01T00:00:00+00:00"
    assert order["overlapping"] is False
    assert order["affected_test_rows"] == 0
    assert order["affected_test_fraction"] == 0.0


def test_time_order_reports_all_four_bounds_when_overlapping(tmp_path):
    header = ("source_id", "feature", "observed_at")
    train = write_csv(
        tmp_path / "train.csv",
        [("train-1", "1", "2026-01-01"), ("train-2", "2", "2026-06-01")],
        header=header,
    )
    test = write_csv(
        tmp_path / "test.csv",
        [("test-1", "3", "2026-03-01"), ("test-2", "4", "2026-04-01")],
        header=header,
    )

    order = check_split(train, test, "source_id", time_column="observed_at")["time_order"]

    # The test period sits entirely inside the training period: the new keys
    # are what tell that apart from a one-day touch.
    assert order["overlapping"] is True
    assert order["affected_test_rows"] == 2
    assert order["affected_test_fraction"] == 1.0
    assert order["earliest_train"] == "2026-01-01T00:00:00+00:00"
    assert order["latest_train"] == "2026-06-01T00:00:00+00:00"
    assert order["earliest_test"] == "2026-03-01T00:00:00+00:00"
    assert order["latest_test"] == "2026-04-01T00:00:00+00:00"
    assert (
        order["earliest_train"]
        <= order["earliest_test"]
        <= order["latest_test"]
        <= order["latest_train"]
    )


def test_cli_prints_all_four_bounds_in_text_and_json(tmp_path):
    header = ("source_id", "feature", "observed_at")
    train = write_csv(
        tmp_path / "train.csv",
        [("train-1", "1", "2026-01-01"), ("train-2", "2", "2026-02-01")],
        header=header,
    )
    test = write_csv(
        tmp_path / "test.csv",
        [("test-1", "3", "2026-03-01"), ("test-2", "4", "2026-04-01")],
        header=header,
    )
    base = [
        "check-split",
        str(train),
        str(test),
        "--id-column",
        "source_id",
        "--time-column",
        "observed_at",
    ]

    text = subprocess.run(
        [sys.executable, "-m", "ml_failure_lab", *base], capture_output=True, text=True
    )
    assert "Earliest training time: 2026-01-01T00:00:00+00:00" in text.stdout
    assert "Latest training time: 2026-02-01T00:00:00+00:00" in text.stdout
    assert "Earliest test time: 2026-03-01T00:00:00+00:00" in text.stdout
    assert "Latest test time: 2026-04-01T00:00:00+00:00" in text.stdout
    assert "Test rows at or before the latest training time" not in text.stdout

    as_json = subprocess.run(
        [sys.executable, "-m", "ml_failure_lab", *base, "--json"], capture_output=True, text=True
    )
    order = json.loads(as_json.stdout)["time_order"]
    assert set(order) == {
        "column",
        "earliest_train",
        "latest_train",
        "earliest_test",
        "latest_test",
        "overlapping",
        "values_without_offset",
        "gap_seconds",
        "min_gap_days",
        "affected_test_rows",
        "affected_test_fraction",
    }
    assert order["latest_test"] == "2026-04-01T00:00:00+00:00"

    assert order["min_gap_days"] is None
    assert order["gap_seconds"] == 2419200.0
    assert "Time gap:" not in text.stdout

    # without --time-column none of the four bounds is printed
    no_time = subprocess.run(
        [
            sys.executable,
            "-m",
            "ml_failure_lab",
            "check-split",
            str(train),
            str(test),
            "--id-column",
            "source_id",
        ],
        capture_output=True,
        text=True,
    )
    for label in (
        "Earliest training time",
        "Latest training time",
        "Earliest test time",
        "Latest test time",
    ):
        assert label not in no_time.stdout


@pytest.mark.parametrize(
    "train_pairs,test_pairs,normalize,expected",
    [
        ([("same", "spam")], [("same", "spam")], False, 0),
        ([("same", "spam")], [("same", "ham")], False, 1),
        ([("same", "spam"), ("same", "ham")], [("same", "spam")], False, 1),
        ([("same", "spam")], [("same", "spam"), ("same", "ham")], False, 1),
        ([("one", "spam"), ("two", "ham")], [("one", "ham"), ("two", "spam")], False, 2),
        ([("other", "spam"), ("other", "ham")], [("different", "spam")], False, 0),
        ([("Same", "spam")], [(" same ", "ham")], False, 0),
        ([("Same", "spam")], [(" same ", "ham")], True, 1),
        ([("Same", "Spam")], [(" same ", "spam")], True, 1),
        ([("Same", "spam ")], [(" same ", "spam")], True, 1),
    ],
)
def test_shared_features_with_conflicting_labels(
    tmp_path, train_pairs, test_pairs, normalize, expected
):
    header = ("source_id", "feature", "label")
    train = write_csv(
        tmp_path / "train.csv",
        [(f"train-{i}", feature, label) for i, (feature, label) in enumerate(train_pairs)],
        header,
    )
    test = write_csv(
        tmp_path / "test.csv",
        [(f"test-{i}", feature, label) for i, (feature, label) in enumerate(test_pairs)],
        header,
    )
    report = check_split(
        train,
        test,
        "source_id",
        ["feature"],
        require_new_ids=True,
        label_column="label",
        normalize_features=normalize,
    )
    assert report["exact_feature_overlap"]["conflicting_label_rows"] == expected
    assert report["status"] == "PASS"  # Conflicts do not change the ID requirement.


def test_shared_feature_label_conflicts_are_null_without_labels(tmp_path):
    train = write_csv(tmp_path / "train.csv", [("a", "same")])
    test = write_csv(tmp_path / "test.csv", [("b", "same")])
    report = check_split(train, test, "source_id", ["feature"])
    assert report["exact_feature_overlap"]["conflicting_label_rows"] is None


@pytest.mark.parametrize("test_label, expected", [("spam", 0), ("ham", 1)])
@pytest.mark.parametrize("with_labels", [False, True])
@pytest.mark.parametrize("as_json", [False, True])
def test_cli_reports_conflicting_label_rows(tmp_path, with_labels, as_json, test_label, expected):
    header = ("source_id", "feature", "label")
    train = write_csv(tmp_path / "train.csv", [("a", "same", "spam")], header)
    test = write_csv(tmp_path / "test.csv", [("b", "same", test_label)], header)
    args = [
        sys.executable,
        "-m",
        "ml_failure_lab",
        "check-split",
        str(train),
        str(test),
        "--id-column",
        "source_id",
        "--features",
        "feature",
    ]
    if with_labels:
        args.extend(["--label-column", "label"])
    if as_json:
        args.append("--json")
    result = subprocess.run(args, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    if as_json:
        report = json.loads(result.stdout)
        assert report["exact_feature_overlap"]["conflicting_label_rows"] == (
            expected if with_labels else None
        )
    elif with_labels:
        assert f"Shared feature rows with conflicting labels: {expected}" in result.stdout
    else:
        assert "Shared feature rows with conflicting labels:" not in result.stdout


@pytest.mark.parametrize("as_json", [False, True])
@pytest.mark.parametrize("require_new", [False, True])
def test_cli_no_examples_preserves_report_without_values(tmp_path, as_json, require_new):
    header = ("source_id", "feature", "label")
    train = write_csv(
        tmp_path / "train.csv",
        [
            ("private-exact-id", "private-feature-value", "class-a"),
            ("Private-Near-ID", "other-feature", "class-b"),
        ],
        header,
    )
    test = write_csv(
        tmp_path / "test.csv",
        [
            ("private-exact-id", "private-feature-value", "class-b"),
            ("private-near-id ", "test-feature", "class-a"),
        ],
        header,
    )
    args = [
        sys.executable,
        "-m",
        "ml_failure_lab",
        "check-split",
        str(train),
        str(test),
        "--id-column",
        "source_id",
        "--features",
        "feature",
        "--label-column",
        "label",
    ]
    if require_new:
        args.extend(["--require-new-ids", "--require-new-features"])
    if as_json:
        args.append("--json")
    default = subprocess.run(args, text=True, capture_output=True, check=False)
    hidden = subprocess.run([*args, "--no-examples"], text=True, capture_output=True, check=False)
    assert default.returncode == hidden.returncode == int(require_new), hidden.stderr
    assert default.stderr == hidden.stderr == ""
    for value in (
        "private-exact-id",
        "Private-Near-ID",
        "private-near-id",
        "private-feature-value",
    ):
        assert value in default.stdout
        assert value not in hidden.stdout
    # Suppression does not remove class names or the corresponding counts.
    assert "class-a" in hidden.stdout
    assert "class-b" in hidden.stdout
    if as_json:
        expected = json.loads(default.stdout)
        assert expected["shared_id_examples"] == ["private-exact-id"]
        assert expected["near_match_ids"]["examples"] == [["Private-Near-ID", "private-near-id "]]
        assert expected["exact_feature_overlap"]["examples"] == [["private-feature-value"]]
        expected["shared_id_examples"] = None
        expected["near_match_ids"]["examples"] = None
        expected["exact_feature_overlap"]["examples"] = None
        assert json.loads(hidden.stdout) == expected
    else:
        expected_lines = [
            line
            for line in default.stdout.splitlines()
            if not line.startswith(("Example shared IDs:", "Example shared feature rows:"))
        ]
        near_index = next(
            i for i, line in enumerate(expected_lines) if line.startswith("Near match IDs")
        )
        expected_lines[near_index] = "Near match IDs (case or space only): 1"
        assert hidden.stdout.splitlines() == expected_lines


@pytest.mark.parametrize("features", [None, ["feature"]])
def test_no_examples_distinguishes_hidden_from_empty(tmp_path, features):
    train = write_csv(tmp_path / "train.csv", [("train-only", "one")])
    test = write_csv(tmp_path / "test.csv", [("test-only", "two")])
    default = check_split(train, test, "source_id", features, require_new_ids=True)
    hidden = check_split(train, test, "source_id", features, require_new_ids=True, no_examples=True)
    assert default["status"] == "PASS"
    assert default["shared_id_examples"] == []
    assert default["near_match_ids"] == {"count": 0, "examples": []}
    default["shared_id_examples"] = None
    default["near_match_ids"]["examples"] = None
    if features:
        assert default["exact_feature_overlap"]["examples"] == []
        default["exact_feature_overlap"]["examples"] = None
    else:
        assert default["exact_feature_overlap"] is None
    assert hidden == default


def test_cli_all_features_uses_training_order_and_excludes_metadata(tmp_path):
    train = write_csv(
        tmp_path / "train.csv",
        [("A", " Red ", "yes", "2026-01-01", "1.0")],
        ("id", "shade", "label", "when", "amount"),
    )
    test = write_csv(
        tmp_path / "test.csv",
        [("1", "2026-02-01", "no", "red", "B")],
        ("amount", "when", "label", "shade", "id"),
    )
    args = [
        sys.executable,
        "-m",
        "ml_failure_lab",
        "check-split",
        str(train),
        str(test),
        "--id-column",
        "id",
        "--time-column",
        "when",
        "--label-column",
        "label",
        "--normalize-features",
        "--require-new-features",
        "--json",
    ]
    auto = subprocess.run([*args, "--all-features"], text=True, capture_output=True)
    explicit = subprocess.run(
        [*args, "--features", "shade", "amount"], text=True, capture_output=True
    )
    assert auto.returncode == explicit.returncode == 1
    assert json.loads(auto.stdout) == json.loads(explicit.stdout)
    overlap = json.loads(auto.stdout)["exact_feature_overlap"]
    assert overlap["columns"] == ["shade", "amount"]
    assert overlap["examples"] == [["red", "1"]]


@pytest.mark.parametrize(
    "train_header,test_header,flags,error",
    [
        (("id", "x"), ("id", "x"), ["--features", "x"], "--features"),
        (("id",), ("id",), [], "no feature columns"),
        (("id", "x"), ("id", "x", "y"), [], "same columns"),
        (("id", "x", "y"), ("id", "x"), [], "same columns"),
    ],
)
def test_cli_all_features_invalid_input(tmp_path, train_header, test_header, flags, error):
    train = write_csv(tmp_path / "train.csv", [train_header], train_header)
    test = write_csv(tmp_path / "test.csv", [test_header], test_header)
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "ml_failure_lab",
            "check-split",
            str(train),
            str(test),
            "--id-column",
            "id",
            "--all-features",
            *flags,
        ],
        text=True,
        capture_output=True,
    )
    assert result.returncode == 2
    assert error in result.stderr


def test_round_decimals_matches_only_after_rounding(tmp_path):
    train = write_csv(tmp_path / "train.csv", [("train-1", "0.5")])
    test = write_csv(tmp_path / "test.csv", [("test-1", "0.50001")])
    plain = check_split(train, test, "source_id", ["feature"], normalize_features=True)
    rounded = check_split(
        train,
        test,
        "source_id",
        ["feature"],
        normalize_features=True,
        round_decimals=2,
    )
    assert plain["exact_feature_overlap"]["distinct_shared_rows"] == 0
    assert plain["exact_feature_overlap"]["round_decimals"] is None
    assert rounded["exact_feature_overlap"]["distinct_shared_rows"] == 1
    assert rounded["exact_feature_overlap"]["round_decimals"] == 2


def test_round_decimals_close_pair_rounds_apart_half_even():
    assert normalize_feature("0.5049", 2) == "0.5"
    assert normalize_feature("0.5051", 2) == "0.51"


def test_round_decimals_negative_near_zero_and_large_exponent():
    assert normalize_feature("-0.001", 2) == "0"
    assert normalize_feature("1e10000", 2) == normalize_feature("1e10000")
    assert normalize_feature("1e100", 2) == normalize_feature("1e100")
    assert normalize_feature("1e-2000", 2) == "0"
    assert normalize_feature("nan", 2) == "nan"
    assert normalize_feature("inf", 2) == "inf"
    assert normalize_feature("Hello", 2) == "hello"


def test_round_decimals_invalid_inputs_exit_2(tmp_path):
    train = write_csv(tmp_path / "train.csv", [("train-1", "0.5")])
    test = write_csv(tmp_path / "test.csv", [("test-1", "0.5")])
    base = [
        sys.executable,
        "-m",
        "ml_failure_lab",
        "check-split",
        str(train),
        str(test),
        "--id-column",
        "source_id",
    ]
    cases = [
        [
            *base,
            "--features",
            "feature",
            "--normalize-features",
            "--round-decimals",
            "-1",
        ],
        [*base, "--features", "feature", "--round-decimals", "2"],
        [*base, "--normalize-features", "--round-decimals", "2"],
    ]
    for args in cases:
        result = subprocess.run(args, text=True, capture_output=True, check=False)
        assert result.returncode == 2, result.stdout + result.stderr
    ok = subprocess.run(
        [
            *base,
            "--features",
            "feature",
            "--normalize-features",
            "--round-decimals",
            "2",
        ],
        text=True,
        capture_output=True,
        check=False,
    )
    assert ok.returncode == 0, ok.stderr
    assert "rounded to 2 decimals" in ok.stdout


@pytest.mark.parametrize("delimiter,cli_value", [("\t", "tab"), (";", ";")])
def test_delimited_split_includes_headers_and_quoted_feature(
    tmp_path, capsys, delimiter, cli_value
):
    train = tmp_path / "train.txt"
    test = tmp_path / "test.txt"
    feature = f"left{delimiter}right"
    train.write_text(f'id{delimiter}feature\nA{delimiter}"{feature}"\n', encoding="utf-8")
    test.write_text(f'feature{delimiter}id\n"{feature}"{delimiter}B\n', encoding="utf-8")

    report = check_split(train, test, "id", all_features=True, delimiter=delimiter)
    assert report["shared_ids"] == 0
    assert report["exact_feature_overlap"]["columns"] == ["feature"]
    assert report["exact_feature_overlap"]["examples"] == [[feature]]
    code = main(
        [
            "check-split",
            str(train),
            str(test),
            "--id-column",
            "id",
            "--all-features",
            "--delimiter",
            cli_value,
            "--json",
        ]
    )
    assert code == 0
    assert json.loads(capsys.readouterr().out) == report


@pytest.mark.parametrize("delimiter", ["", "ab", '"', "\r", "\n"])
def test_invalid_split_delimiter_exits_two(tmp_path, capsys, delimiter):
    train = write_csv(tmp_path / "train.csv", [("A", "1")])
    test = write_csv(tmp_path / "test.csv", [("B", "2")])
    with pytest.raises(ValueError, match="delimiter"):
        check_split(train, test, "source_id", delimiter=delimiter)
    with pytest.raises(SystemExit) as exc:
        main(
            [
                "check-split",
                str(train),
                str(test),
                "--id-column",
                "source_id",
                "--delimiter",
                delimiter,
            ]
        )
    assert exc.value.code == 2
    error = capsys.readouterr().err
    assert "delimiter" in error
    assert "Traceback" not in error


def test_check_split_unicode_report_survives_cp1252_stdout(tmp_path):
    env = {k: v for k, v in os.environ.items() if k != "PYTHONUTF8"}
    env["PYTHONIOENCODING"] = "cp1252"
    label_header = ("source_id", "feature", "label")
    label_train = write_csv(tmp_path / "train_label.csv", [("A", "1", "ok")], label_header)
    label_test = write_csv(tmp_path / "test_label.csv", [("B", "2", "\u732b")], label_header)
    label_run = subprocess.run(
        [
            sys.executable,
            "-m",
            "ml_failure_lab",
            "check-split",
            str(label_train),
            str(label_test),
            "--id-column",
            "source_id",
            "--label-column",
            "label",
            "--require-new-ids",
        ],
        env=env,
        capture_output=True,
        check=False,
    )
    label_out = label_run.stdout.decode("cp1252")
    label_err = label_run.stderr.decode("cp1252", errors="replace")
    assert label_run.returncode == 0, label_err
    assert "Traceback" not in label_err
    assert "Classes missing from training:" in label_out
    assert "\\u732b" in label_out

    id_train = write_csv(tmp_path / "train_id.csv", [("\u732b", "1")])
    id_test = write_csv(tmp_path / "test_id.csv", [("\u732b", "1")])
    id_run = subprocess.run(
        [
            sys.executable,
            "-m",
            "ml_failure_lab",
            "check-split",
            str(id_train),
            str(id_test),
            "--id-column",
            "source_id",
            "--require-new-ids",
        ],
        env=env,
        capture_output=True,
        check=False,
    )
    id_out = id_run.stdout.decode("cp1252")
    id_err = id_run.stderr.decode("cp1252", errors="replace")
    assert id_run.returncode == 1, id_err
    assert "Traceback" not in id_err
    assert "Example shared IDs: \\u732b" in id_out
    assert "Disjoint IDs do not rule out other leakage" in id_out


def test_group_overlap_is_per_column_and_independent_of_record_ids(tmp_path, capsys):
    header = ("id", "site", "device", "reading")
    train = write_csv(
        tmp_path / "train.csv", [("a", "A", "01", "3"), ("b", "B", "02", "4")], header
    )
    test = write_csv(
        tmp_path / "test.csv",
        [("c", "B", "2", "3"), ("d", "B", "01 ", "7"), ("e", "A", "03", "8")],
        header,
    )
    assert check_split(train, test, "id")["group_overlap"] is None
    report = check_split(train, test, "id", group_columns=["site", "device"])
    assert report["status"] == "INFO"
    assert report["shared_ids"] == report["affected_test_rows"] == 0
    assert report["group_overlap"] == {
        "site": {"shared_values": 2, "affected_test_rows": 3, "examples": ["A", "B"]},
        "device": {"shared_values": 0, "affected_test_rows": 0, "examples": []},
    }
    args = ["check-split", str(train), str(test), "--id-column", "id", "--group-columns"]
    assert main([*args, "site", "device", "--require-new-ids"]) == 0
    text = capsys.readouterr().out
    assert "site: 2 shared values, 3 affected test rows" in text
    assert "device: 0 shared values, 0 affected test rows" in text
    assert main([*args, "device", "--require-new-groups"]) == 0
    capsys.readouterr()
    assert main([*args, "device", "site", "--require-new-groups", "--json"]) == 1
    failed = json.loads(capsys.readouterr().out)
    assert failed["status"] == "FAIL"
    assert failed["group_overlap"] == report["group_overlap"]
    assert main([*args, "site", "--no-examples", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["group_overlap"]["site"]["examples"] is None


def test_group_examples_are_sorted_limited_and_optional(tmp_path):
    header = ("id", "device", "feature")
    rows = [(str(i), name, "1") for i, name in enumerate("FEDCBA")]
    train = write_csv(tmp_path / "train.csv", rows, header)
    test = write_csv(tmp_path / "test.csv", [*rows, ("other", "G", "1")], header)
    report = check_split(train, test, "id", group_columns=["device"])
    assert report["group_overlap"]["device"] == {
        "shared_values": 6,
        "affected_test_rows": 6,
        "examples": list("ABCDE"),
    }
    hidden = check_split(
        train, test, "id", group_columns=["device"], all_features=True, no_examples=True
    )
    assert hidden["group_overlap"]["device"]["examples"] is None
    assert hidden["exact_feature_overlap"]["columns"] == ["feature"]
    assert hidden["exact_feature_overlap"]["affected_test_rows"] == 7


def test_feature_normalization_does_not_change_group_values(tmp_path):
    header = ("id", "device", "reading")
    train = write_csv(tmp_path / "train.csv", [("a", "01", "1.0")], header)
    test = write_csv(tmp_path / "test.csv", [("b", "1", "1")], header)
    report = check_split(
        train,
        test,
        "id",
        all_features=True,
        normalize_features=True,
        group_columns=["device"],
        require_new_groups=True,
    )
    assert report["group_overlap"]["device"]["shared_values"] == 0
    assert report["exact_feature_overlap"]["affected_test_rows"] == 1
    assert report["status"] == "PASS"


@pytest.mark.parametrize(
    "options",
    [
        ["--require-new-groups"],
        ["--group-columns", "device", "device"],
        ["--group-columns", "device", "--group-columns", "device"],
        ["--group-columns", "id"],
        ["--group-columns", "device", "--features", "device"],
        ["--group-columns", "device", "--time-column", "device"],
        ["--group-columns", "device", "--label-column", "device"],
        ["--group-columns", "unknown"],
        ["--group-columns", "blank"],
        ["--group-columns", " "],
    ],
)
def test_invalid_groups_are_input_errors(tmp_path, options):
    path = write_csv(tmp_path / "split.csv", [("1", "2026-01-01", "  ")], ("id", "device", "blank"))
    with pytest.raises(SystemExit) as exc:
        main(["check-split", str(path), str(path), "--id-column", "id", *options])
    assert exc.value.code == 2
