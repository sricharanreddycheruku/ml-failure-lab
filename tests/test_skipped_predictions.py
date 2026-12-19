"""Skipped predictions inflate reported accuracy (#60).

A model that answers 4 of 10 records correctly has 100% accuracy over the
records it answered, but only 40% of the records were answered at all. The
case keeps both numbers next to each other, and matches predictions to the
original record IDs so an unanswered record is never paired with another.
"""

import pytest

from ml_failure_lab.cases import skipped_predictions


def test_fixture_is_ten_records_with_four_answers():
    records = skipped_predictions.fixture()
    assert len(records) == 10
    assert len(set(records)) == 10
    answers = skipped_predictions.answers()
    assert len(answers) == 4
    assert set(answers) <= set(records)


def test_accuracy_on_answered_records_is_one_hundred_percent():
    assert skipped_predictions.answered_accuracy() == pytest.approx(1.0)


def test_coverage_is_forty_percent():
    assert skipped_predictions.coverage() == pytest.approx(0.4)


def test_accuracy_over_all_records_is_forty_percent():
    # The honest headline: 4 correct out of 10 records.
    assert skipped_predictions.overall_accuracy() == pytest.approx(0.4)


def test_predictions_are_matched_by_id_not_by_position():
    records = skipped_predictions.fixture()
    answers = skipped_predictions.answers()
    shuffled = dict(reversed(list(answers.items())))
    assert skipped_predictions.evaluate(records, shuffled) == skipped_predictions.evaluate(
        records, answers
    )


def test_an_answer_for_an_unknown_record_is_rejected():
    with pytest.raises(ValueError, match="unknown record"):
        skipped_predictions.evaluate(skipped_predictions.fixture(), {"nope": 1})


def test_a_model_that_answers_nothing_claims_no_accuracy():
    records = skipped_predictions.fixture()
    result = skipped_predictions.evaluate(records, {})
    assert result["coverage"] == 0.0
    assert result["answered_accuracy"] is None  # not a division by zero


def test_verify_rejects_the_bad_approach_and_accepts_the_fixed_one():
    with pytest.raises(ValueError):
        skipped_predictions.verify("bad")
    skipped_predictions.verify("fixed")
    with pytest.raises(ValueError):
        skipped_predictions.verify("other")
