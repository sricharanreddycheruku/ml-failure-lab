"""Independent shuffling of features and labels breaks row alignment."""

import numpy as np


def training_fixture() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return synthetic rows A-D with features and labels [0, 1, 0, 1]."""
    row_ids = np.array(["A", "B", "C", "D"])
    features = np.array([10, 20, 30, 40])
    labels = np.array([0, 1, 0, 1])
    return row_ids, features, labels


def _pairs(
    feature_row_ids: np.ndarray,
    label_row_ids: np.ndarray,
    features: np.ndarray,
    labels: np.ndarray,
) -> list[dict[str, int | str]]:
    return [
        {
            "feature_row_id": str(f_id),
            "label_row_id": str(y_id),
            "feature": int(feat),
            "label": int(lbl),
        }
        for f_id, y_id, feat, lbl in zip(
            feature_row_ids, label_row_ids, features, labels, strict=True
        )
    ]


def report(
    approach: str,
    row_ids: np.ndarray | None = None,
    features: np.ndarray | None = None,
    labels: np.ndarray | None = None,
    seed: int = 7,
) -> dict:
    """Shuffle features and labels independently ('bad') or with one shared order ('fixed')."""
    if approach not in {"bad", "fixed"}:
        raise ValueError("Choose 'bad' or 'fixed'.")

    if row_ids is None or features is None or labels is None:
        row_ids, features, labels = training_fixture()

    if row_ids.ndim != 1 or features.ndim != 1 or labels.ndim != 1:
        raise ValueError("row_ids, features, and labels must be 1D arrays.")
    if not (len(row_ids) == len(features) == len(labels)) or len(row_ids) == 0:
        raise ValueError("row_ids, features, and labels must be non-empty and the same length.")
    if len(set(row_ids.tolist())) != len(row_ids):
        raise ValueError("row_ids must be unique.")

    if approach == "bad":
        # Separate permutations break the alignment between feature rows and labels.
        feature_order = np.random.default_rng(seed).permutation(len(row_ids))
        label_order = np.random.default_rng(seed + 12).permutation(len(row_ids))
    else:
        # One shared permutation keeps every feature row paired with its own label.
        shared_order = np.random.default_rng(seed).permutation(len(row_ids))
        feature_order = shared_order
        label_order = shared_order

    feature_row_ids = row_ids[feature_order]
    label_row_ids = row_ids[label_order]
    shuffled_features = features[feature_order]
    shuffled_labels = labels[label_order]

    mismatched_rows = int(np.sum(feature_row_ids != label_row_ids))
    return {
        "approach": approach,
        "original_row_ids": [str(i) for i in row_ids],
        "feature_row_ids": [str(i) for i in feature_row_ids],
        "label_row_ids": [str(i) for i in label_row_ids],
        "original_pairs": _pairs(row_ids, row_ids, features, labels),
        "shuffled_pairs": _pairs(
            feature_row_ids, label_row_ids, shuffled_features, shuffled_labels
        ),
        "mismatched_rows": mismatched_rows,
        "pairing_preserved": mismatched_rows == 0,
    }


def require_pairing_preserved(result: dict) -> None:
    """Reject any shuffle where feature row IDs and label row IDs disagree or drop rows."""
    expected_ids = set(result["original_row_ids"])
    feature_ids = result["feature_row_ids"]
    label_ids = result["label_row_ids"]

    if len(feature_ids) != len(label_ids):
        raise ValueError(
            f"Feature count {len(feature_ids)} does not match label count {len(label_ids)}."
        )
    if set(feature_ids) != expected_ids or set(label_ids) != expected_ids:
        raise ValueError("Shuffled row IDs do not match the original row IDs.")

    original_by_id = {
        row["feature_row_id"]: (row["feature"], row["label"]) for row in result["original_pairs"]
    }
    mismatched = [
        (f_id, y_id) for f_id, y_id in zip(feature_ids, label_ids, strict=True) if f_id != y_id
    ]
    if mismatched:
        raise ValueError(
            f"Independent shuffling broke feature/label pairing on {len(mismatched)} row(s): "
            f"{mismatched}."
        )

    for row in result["shuffled_pairs"]:
        row_id = row["feature_row_id"]
        if row["label_row_id"] != row_id:
            raise ValueError(
                f"Row ID mismatch: feature_row_id={row_id} paired with "
                f"label_row_id={row['label_row_id']}."
            )
        expected_feature, expected_label = original_by_id[row_id]
        if row["feature"] != expected_feature or row["label"] != expected_label:
            raise ValueError(
                f"Row {row_id} changed from ({expected_feature}, {expected_label}) "
                f"to ({row['feature']}, {row['label']})."
            )


def run() -> dict:
    return {
        "case": "independent-shuffling",
        "question": "Do features and labels keep their row pairing after shuffling?",
        "measurements": [report("bad"), report("fixed")],
        "requirement": (
            "After shuffling, every feature row must remain paired with its original "
            "label and the same set of row IDs."
        ),
        "interpretation": (
            "The bad approach calls two separate random permutations on features and "
            "labels, so feature_row_ids and label_row_ids diverge and rows receive the "
            "wrong labels. The fixed approach generates one shared permutation and indexes "
            "row IDs, features, and labels with it, preserving every pair."
        ),
        "limitation": (
            "Checking row ID alignment verifies that shuffling preserved existing pairs. "
            "It does not verify that labels were accurate in the original dataset or that "
            "later splitting avoids group or time leakage."
        ),
    }


def verify(approach: str) -> None:
    require_pairing_preserved(report(approach))
