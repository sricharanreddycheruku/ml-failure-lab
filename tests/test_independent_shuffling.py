"""Tests for the independent-shuffling case."""

import numpy as np
import pytest

from ml_failure_lab.cases import independent_shuffling as case


def test_bad_approach_breaks_row_id_pairing_and_is_rejected():
    result = case.report("bad")
    assert result["feature_row_ids"] != result["label_row_ids"]
    assert result["mismatched_rows"] > 0
    assert result["pairing_preserved"] is False

    with pytest.raises(ValueError, match="broke feature/label pairing"):
        case.verify("bad")


def test_fixed_approach_keeps_every_row_id_pair_intact():
    row_ids, features, labels = case.training_fixture()
    assert row_ids.tolist() == ["A", "B", "C", "D"]
    assert labels.tolist() == [0, 1, 0, 1]
    original = {
        str(row_id): (int(feat), int(lbl))
        for row_id, feat, lbl in zip(row_ids, features, labels, strict=True)
    }
    result = case.report("fixed")

    assert result["feature_row_ids"] == result["label_row_ids"]
    assert set(result["feature_row_ids"]) == set(original)
    assert result["mismatched_rows"] == 0
    assert result["pairing_preserved"] is True

    for row in result["shuffled_pairs"]:
        assert (row["feature"], row["label"]) == original[row["feature_row_id"]]

    case.verify("fixed")


@pytest.mark.parametrize("seed", [0, 7, 21, 99])
def test_shared_shuffle_preserves_pairs_across_seeds(seed):
    result = case.report("fixed", seed=seed)
    assert result["feature_row_ids"] == result["label_row_ids"]
    assert result["mismatched_rows"] == 0
    case.require_pairing_preserved(result)


def test_swap_of_same_label_rows_with_different_ids_is_caught():
    result = case.report("fixed")
    # Rows "A" and "C" both have label 0, but different row IDs.
    idx_a = result["label_row_ids"].index("A")
    idx_c = result["label_row_ids"].index("C")
    swapped_label_ids = list(result["label_row_ids"])
    swapped_label_ids[idx_a], swapped_label_ids[idx_c] = (
        swapped_label_ids[idx_c],
        swapped_label_ids[idx_a],
    )
    swapped_pairs = [
        {**row, "label_row_id": swapped_label_ids[i]}
        for i, row in enumerate(result["shuffled_pairs"])
    ]
    tampered = {
        **result,
        "label_row_ids": swapped_label_ids,
        "shuffled_pairs": swapped_pairs,
    }
    with pytest.raises(ValueError, match="broke feature/label pairing"):
        case.require_pairing_preserved(tampered)


def test_require_pairing_preserved_checks_values_not_approach_label():
    result = case.report("fixed")
    tampered = {
        **result,
        "label_row_ids": list(reversed(result["label_row_ids"])),
    }
    with pytest.raises(ValueError, match="broke feature/label pairing"):
        case.require_pairing_preserved(tampered)

    swapped_label = {
        **result,
        "shuffled_pairs": [
            {**row, "label": 1 - row["label"]} if index == 0 else row
            for index, row in enumerate(result["shuffled_pairs"])
        ],
    }
    with pytest.raises(ValueError, match="changed from"):
        case.require_pairing_preserved(swapped_label)

    dropped_row = {
        **result,
        "feature_row_ids": result["feature_row_ids"][:-1],
    }
    with pytest.raises(ValueError, match="does not match label count"):
        case.require_pairing_preserved(dropped_row)


def test_invalid_inputs_raise():
    with pytest.raises(ValueError, match="Choose 'bad' or 'fixed'"):
        case.report("unknown")
    with pytest.raises(ValueError, match="1D arrays"):
        case.report(
            "fixed",
            row_ids=np.array([["A", "B"]]),
            features=np.array([1, 2]),
            labels=np.array([0, 1]),
        )
    with pytest.raises(ValueError, match="non-empty and the same length"):
        case.report(
            "fixed",
            row_ids=np.array(["A", "B"]),
            features=np.array([1]),
            labels=np.array([0, 1]),
        )
    with pytest.raises(ValueError, match="unique"):
        case.report(
            "fixed",
            row_ids=np.array(["A", "A"]),
            features=np.array([1, 2]),
            labels=np.array([0, 1]),
        )
