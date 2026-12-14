"""Regressions for accuracy reported only on answered records."""

import pytest

from ml_failure_lab.cases import skipped_predictions as case


def test_bad_report_uses_only_answered_records_and_is_rejected():
    result = case.report("bad")
    assert result["accuracy"] == pytest.approx(1.0)
    assert result["correct_records"] == 4
    assert result["answered_records"] == 4
    assert result["total_records"] == 10
    assert "coverage" not in result
    with pytest.raises(ValueError, match="coverage"):
        case.verify("bad")


def test_fixed_report_adds_coverage_and_meets_requirement():
    result = case.report("fixed")
    assert result["accuracy"] == pytest.approx(1.0)
    assert result["coverage"] == pytest.approx(0.4)
    assert result["correct_records"] == 4
    assert result["answered_records"] == 4
    assert result["total_records"] == 10
    assert result["answered_ids"] == [1, 2, 3, 4]
    case.verify("fixed")


def test_predictions_are_aligned_by_original_record_id_not_position():
    record_ids = [10, 20, 30, 40]
    targets = {10: 0, 20: 1, 30: 0, 40: 1}
    predictions = {20: 1, 10: 0}
    result = case.report(
        "fixed",
        [20, 10],
        record_ids=record_ids,
        predictions_by_id=predictions,
        targets_by_id=targets,
    )
    assert result["answered_ids"] == [20, 10]
    assert result["correct_records"] == 2
    assert result["coverage"] == pytest.approx(0.5)
    case.require_coverage(result, record_ids)


def test_skipped_records_are_not_counted_as_answered_or_correct():
    result = case.report("fixed")
    assert set(result["answered_ids"]) == {1, 2, 3, 4}
    assert result["correct_records"] == result["answered_records"]


def test_no_answers_reports_zero_coverage_and_no_accuracy():
    result = case.report("fixed", [])
    assert result["answered_records"] == 0
    assert result["correct_records"] == 0
    assert result["coverage"] == pytest.approx(0.0)
    assert result["accuracy"] is None
    case.verify("fixed", [])

    bad = case.report("bad", [])
    assert bad["answered_records"] == 0
    assert bad["accuracy"] is None
    assert "coverage" not in bad
    with pytest.raises(ValueError, match="undefined"):
        case.require_coverage(result | {"accuracy": 1.0})


def test_coverage_must_match_the_answered_and_original_counts():
    result = case.report("fixed") | {"coverage": 0.5}
    with pytest.raises(ValueError, match="does not match"):
        case.require_coverage(result)


def test_run_shows_the_two_reports_side_by_side():
    bad, fixed = case.run()["measurements"]
    assert bad["accuracy"] == fixed["accuracy"] == pytest.approx(1.0)
    assert "coverage" not in bad
    assert fixed["coverage"] == pytest.approx(0.4)
