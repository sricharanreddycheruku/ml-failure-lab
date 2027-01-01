"""Independent category encoding exposes mapping inconsistency between train and test."""

import numpy as np
from sklearn.preprocessing import OrdinalEncoder


def training_fixture() -> tuple[np.ndarray, np.ndarray]:
    """Generate train/test categorical features with an unseen category in test.

    Train: categories 'a' and 'b' (100 each)
    Test: categories 'b' and 'c' (50 each)
    """
    X_train = np.array(["a"] * 100 + ["b"] * 100).reshape(-1, 1)
    X_test = np.array(["b"] * 50 + ["c"] * 50).reshape(-1, 1)
    return X_train, X_test


def bad_approach(X_train: np.ndarray, X_test: np.ndarray) -> dict:
    """Bad approach: fit encoder independently on train and test."""
    encoder_train = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1).fit(
        X_train
    )
    encoder_test = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1).fit(X_test)
    train_enc = encoder_train.transform(X_train)
    test_enc = encoder_test.transform(X_test)

    train_b_code = float(train_enc[X_train == "b"][0])
    test_b_code = float(test_enc[X_test == "b"][0])
    test_c_code = float(test_enc[X_test == "c"][0])

    return {
        "approach": "bad",
        "train_b_code": train_b_code,
        "test_b_code": test_b_code,
        "test_c_code": test_c_code,
        "train_categories": encoder_train.categories_[0].tolist(),
        "test_categories": encoder_test.categories_[0].tolist(),
        "mapping_consistent": train_b_code == test_b_code,
    }


def fixed_approach(X_train: np.ndarray, X_test: np.ndarray) -> dict:
    """Fixed approach: fit encoder on train, transform test with unseen handling."""
    encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1).fit(X_train)
    train_enc = encoder.transform(X_train)
    test_enc = encoder.transform(X_test)

    train_b_code = float(train_enc[X_train == "b"][0])
    test_b_code = float(test_enc[X_test == "b"][0])
    test_c_code = float(test_enc[X_test == "c"][0])

    return {
        "approach": "fixed",
        "train_b_code": train_b_code,
        "test_b_code": test_b_code,
        "test_c_code": test_c_code,
        "train_categories": encoder.categories_[0].tolist(),
        "test_categories": encoder.categories_[0].tolist(),
        "mapping_consistent": train_b_code == test_b_code,
    }


def require_consistent_mapping(result: dict) -> None:
    """Verify that category mappings are consistent between train and test.

    - Category 'b' must retain its training code (1)
    - Unseen category 'c' must get fallback code -1
    """
    if not np.isclose(result["train_b_code"], 1.0):
        raise ValueError(f"Category 'b' should map to 1 in training, got {result['train_b_code']}")
    if not np.isclose(result["test_b_code"], 1.0):
        raise ValueError(
            f"Category 'b' should map to 1 in test (consistent with training), "
            f"got {result['test_b_code']}"
        )
    if not np.isclose(result["test_c_code"], -1.0):
        raise ValueError(f"Unseen category 'c' should map to -1, got {result['test_c_code']}")
    if not result["mapping_consistent"]:
        raise ValueError(
            f"Category 'b' has inconsistent codes: train={result['train_b_code']}, "
            f"test={result['test_b_code']}"
        )


def run() -> dict:
    X_train, X_test = training_fixture()
    measurements = [
        bad_approach(X_train, X_test),
        fixed_approach(X_train, X_test),
    ]
    return {
        "case": "independent-category-encoding",
        "question": (
            "Does independently fitting a category encoder on train and test "
            "produce consistent category mappings?"
        ),
        "measurements": measurements,
        "requirement": (
            "Category 'b' must retain its training integer code (1) in test, "
            "and unseen category 'c' must get the explicit fallback code -1."
        ),
        "interpretation": (
            "The bad approach fits OrdinalEncoder independently on train and test data. "
            "Since test has categories ['b', 'c'] and train has ['a', 'b'], the encoder "
            "learns different mappings: train maps 'b'→1, but test maps 'b'→0 and 'c'→1. "
            "This changes the meaning of the encoded column between train and test. "
            "The fixed approach fits the encoder once on training data and reuses it for "
            "test, with handle_unknown='use_encoded_value' and unknown_value=-1 ensuring "
            "unseen category 'c' gets -1 while 'b' keeps its training code 1."
        ),
        "limitation": (
            "This case demonstrates mapping inconsistency from independent encoder fitting. "
            "Real-world leakage can also occur from target encoding (using label means), "
            "which is covered by the validation-target-encoding case."
        ),
    }


def verify(approach: str) -> None:
    X_train, X_test = training_fixture()
    if approach == "bad":
        result = bad_approach(X_train, X_test)
    else:
        result = fixed_approach(X_train, X_test)
    require_consistent_mapping(result)
