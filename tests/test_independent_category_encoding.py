"""Tests for the independent-category-encoding case."""

import pytest

from ml_failure_lab.cases import independent_category_encoding as case


def test_bad_approach_produces_inconsistent_mappings():
    X_train, X_test = case.training_fixture()
    result = case.bad_approach(X_train, X_test)

    assert result["approach"] == "bad"
    assert result["train_b_code"] == 1.0
    assert result["test_b_code"] == 0.0
    assert result["test_c_code"] == 1.0
    assert result["mapping_consistent"] is False
    assert result["train_categories"] == ["a", "b"]
    assert result["test_categories"] == ["b", "c"]

    with pytest.raises(ValueError, match="Category 'b' should map to 1 in test"):
        case.require_consistent_mapping(result)


def test_fixed_approach_produces_consistent_mappings():
    X_train, X_test = case.training_fixture()
    result = case.fixed_approach(X_train, X_test)

    assert result["approach"] == "fixed"
    assert result["train_b_code"] == 1.0
    assert result["test_b_code"] == 1.0
    assert result["test_c_code"] == -1.0
    assert result["mapping_consistent"] is True
    assert result["train_categories"] == ["a", "b"]
    assert result["test_categories"] == ["a", "b"]

    case.require_consistent_mapping(result)


def test_require_consistent_mapping_checks_b_code():
    X_train, X_test = case.training_fixture()
    result = case.fixed_approach(X_train, X_test)

    case.require_consistent_mapping(result)

    bad_result = dict(result)
    bad_result["train_b_code"] = 0.0
    with pytest.raises(ValueError, match="Category 'b' should map to 1 in training"):
        case.require_consistent_mapping(bad_result)


def test_require_consistent_mapping_checks_c_code():
    X_train, X_test = case.training_fixture()
    result = case.fixed_approach(X_train, X_test)

    bad_result = dict(result)
    bad_result["test_c_code"] = 1.0
    with pytest.raises(ValueError, match="Unseen category 'c' should map to -1"):
        case.require_consistent_mapping(bad_result)
