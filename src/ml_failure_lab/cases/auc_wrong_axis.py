"""A ranking metric read off the wrong axis: AUC computed from a column of scores.

The model predicts a probability per record, but the scores are stacked
column-wise (one column per class) and the metric averages over the wrong
axis, so every record gets the same score and AUC collapses to 0.5 while
accuracy looks perfect. The correction picks the positive-class column first.
"""

import numpy as np


def fixture() -> tuple[np.ndarray, np.ndarray]:
    """Two-class scores as an (n, 2) matrix, plus the true labels.

    Column 0 is P(class 0), column 1 is P(class 1); they sum to 1 per row.
    """
    labels = np.array([0, 0, 1, 1])
    scores = np.array(
        [
            [0.9, 0.1],
            [0.8, 0.2],
            [0.2, 0.8],
            [0.1, 0.9],
        ]
    )
    return scores, labels


def auc_from_scores(scores: np.ndarray, labels: np.ndarray) -> float:
    """Rank-based AUC (Mann-Whitney) for one score per record."""
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels)
    if scores.shape != labels.shape:
        raise ValueError("scores and labels must describe the same records")
    positives = scores[labels == 1]
    negatives = scores[labels == 0]
    if positives.size == 0 or negatives.size == 0:
        raise ValueError("AUC needs both classes")
    greater = (positives[:, None] > negatives[None, :]).sum()
    ties = (positives[:, None] == negatives[None, :]).sum()
    return float((greater + 0.5 * ties) / (positives.size * negatives.size))


def auc_averaged_over_columns(scores: np.ndarray, labels: np.ndarray) -> float:
    """The misleading report: mean the (n, 2) matrix over axis 1 by mistake.

    ``scores.mean(axis=1)`` is not a score for the positive class: both
    columns average to the same 0.5, so every record ties and AUC is 0.5.
    """
    collapsed = np.asarray(scores, dtype=float).mean(axis=1)
    return auc_from_scores(collapsed, labels)


def auc_positive_class(scores: np.ndarray, labels: np.ndarray) -> float:
    """The correction: take the positive-class column, then rank it."""
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 2 or scores.shape[1] != 2:
        raise ValueError("expected an (n, 2) score matrix")
    return auc_from_scores(scores[:, 1], labels)


def accuracy_at(scores: np.ndarray, labels: np.ndarray, threshold: float = 0.5) -> float:
    """Share of records whose thresholded score matches the label."""
    predicted = (np.asarray(scores, dtype=float) >= threshold).astype(int)
    return float(np.mean(predicted == np.asarray(labels)))


def check_axis(scores: np.ndarray, labels: np.ndarray) -> None:
    """Raise when the reported AUC comes from the averaged matrix."""
    averaged = auc_averaged_over_columns(scores, labels)
    corrected = auc_positive_class(scores, labels)
    if np.isclose(averaged, corrected):
        return
    raise ValueError(
        "Incorrect approach averages the two class columns, so every record "
        f"ties and AUC is {averaged:.2f}; the positive-class column gives {corrected:.2f}."
    )


def run() -> dict:
    scores, labels = fixture()

    averaged = auc_averaged_over_columns(scores, labels)
    corrected = auc_positive_class(scores, labels)

    return {
        "case": "auc-wrong-axis",
        "question": "Is AUC computed from a score for the positive class?",
        "measurements": [
            {"approach": "bad", "auc": averaged, "collapsed_scores": scores.mean(axis=1).tolist()},
            {"approach": "fixed", "auc": corrected, "positive_class_scores": scores[:, 1].tolist()},
        ],
        "requirement": (
            "A ranking metric must be computed from one score per record for the "
            "positive class, never from a column average of per-class scores."
        ),
        "interpretation": (
            "The scores are an (n, 2) matrix: column 1 is P(class 1), the positive class. "
            "Averaging over axis 1 mixes the two class probabilities, and because they sum "
            "to 1 every record collapses to 0.5, so all records tie and AUC is exactly 0.5 "
            "-- indistinguishable from random ranking, while accuracy at a 0.5 threshold "
            "is a plausible-looking 50%. Selecting column 1 first preserves the ranking and gives "
            "AUC 1.0 for this perfectly separated fixture."
        ),
        "where_it_happens": (
            "The usual shape in real code is `roc_auc_score(y, model.predict_proba(X))`: "
            "predict_proba returns (n, 2) and the metric wants one score per record, so passing "
            "it whole either raises or, after an accidental `.mean(axis=1)`, silently ranks on a "
            "number that is not a probability. The same happens with a softmax output of a "
            "binary classifier, or a DataFrame of per-class columns reduced with `.mean(axis=1)`."
        ),
        "limitation": (
            "The fixture is perfectly separable, so the corrected AUC is 1.0 and the gap is "
            "maximal; a real model with overlapping scores would show a smaller difference. "
            "It shows one wrong axis on a binary matrix, not multiclass averaging or "
            "calibration."
        ),
    }


def verify(approach: str) -> None:
    scores, labels = fixture()

    if approach == "bad":
        check_axis(scores, labels)
        raise ValueError("The fixture no longer shows the axis effect.")
    if approach == "fixed":
        corrected = auc_positive_class(scores, labels)
        if not np.isclose(corrected, 1.0):
            raise ValueError(f"Expected AUC 1.0 on the separated fixture, got {corrected:.4f}.")
        if not np.isclose(auc_averaged_over_columns(scores, labels), 0.5):
            raise ValueError("The averaged report no longer collapses to 0.5.")
        return
    raise ValueError("Choose 'bad' or 'fixed'.")
