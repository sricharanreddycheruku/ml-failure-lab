import numpy as np
import pytest

from ml_failure_lab.cases import auc_wrong_axis


def test_fixture_is_a_two_class_score_matrix():
    scores, labels = auc_wrong_axis.fixture()

    assert scores.shape == (4, 2)
    assert np.allclose(scores.sum(axis=1), 1.0)
    assert np.array_equal(labels, [0, 0, 1, 1])


def test_column_average_collapses_every_record_to_a_tie():
    scores, labels = auc_wrong_axis.fixture()

    assert np.allclose(scores.mean(axis=1), 0.5)
    assert auc_wrong_axis.auc_averaged_over_columns(scores, labels) == pytest.approx(0.5)


def test_positive_class_column_recovers_the_ranking():
    scores, labels = auc_wrong_axis.fixture()

    assert auc_wrong_axis.auc_positive_class(scores, labels) == pytest.approx(1.0)


def test_auc_handles_a_tied_pair_as_one_half():
    # One positive ties one negative: (0 + 0.5 * 1) / (1 * 1) = 0.5.
    assert auc_wrong_axis.auc_from_scores([0.5, 0.5], [0, 1]) == pytest.approx(0.5)
    # A win and a tie out of two pairs: (1 + 0.5) / 2.
    assert auc_wrong_axis.auc_from_scores([0.5, 0.9, 0.5], [0, 1, 1]) == pytest.approx(0.75)


def test_auc_rejects_a_single_class():
    with pytest.raises(ValueError):
        auc_wrong_axis.auc_from_scores([0.1, 0.2], [1, 1])


def test_auc_rejects_mismatched_shapes():
    with pytest.raises(ValueError):
        auc_wrong_axis.auc_from_scores([0.1, 0.2, 0.3], [0, 1])


def test_check_axis_rejects_the_averaged_report():
    scores, labels = auc_wrong_axis.fixture()

    with pytest.raises(ValueError):
        auc_wrong_axis.check_axis(scores, labels)


def test_verify_rejects_the_bad_approach_and_accepts_the_fixed_one():
    with pytest.raises(ValueError):
        auc_wrong_axis.verify("bad")

    auc_wrong_axis.verify("fixed")

    with pytest.raises(ValueError):
        auc_wrong_axis.verify("other")


def test_fixture_returns_two_values():
    # The third value was always discarded; the review asked for the honest shape.
    assert len(auc_wrong_axis.fixture()) == 2


def test_accuracy_at_a_half_threshold_hides_the_collapse():
    # The doc mentions accuracy, so it must be measured, not asserted in prose.
    # Every row averages to exactly 0.5, so `>= 0.5` predicts class 1 everywhere:
    # accuracy is 50% (both labels are half the fixture) and carry no signal.
    scores, labels = auc_wrong_axis.fixture()
    assert auc_wrong_axis.accuracy_at(scores.mean(axis=1), labels) == 0.5
    assert auc_wrong_axis.accuracy_at(scores[:, 1], labels) == 1.0
    # Both accuracies are plausible-looking; only the AUC shows the collapse.
    assert auc_wrong_axis.auc_averaged_over_columns(scores, labels) == 0.5
