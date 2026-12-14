"""Accuracy on answered records can hide the records a model skipped."""

import math
from collections.abc import Mapping, Sequence

ORIGINAL_IDS = tuple(range(1, 11))
ANSWERED_IDS = ORIGINAL_IDS[:4]
RECORD_IDS = ORIGINAL_IDS
ANSWERED_RECORD_IDS = ANSWERED_IDS
TARGETS_BY_ID = {record_id: record_id % 2 for record_id in ORIGINAL_IDS}
PREDICTIONS_BY_ID = {record_id: TARGETS_BY_ID[record_id] for record_id in ANSWERED_IDS}
TARGETS = TARGETS_BY_ID
PREDICTIONS = PREDICTIONS_BY_ID


def report(
    approach: str,
    answered_ids: Sequence[int] | None = None,
    *,
    record_ids: Sequence[int] = ORIGINAL_IDS,
    predictions_by_id: Mapping[int, int] | None = None,
    targets_by_id: Mapping[int, int] | None = None,
) -> dict:
    """Report accuracy on answered IDs and, for the correction, their coverage."""
    if approach not in {"bad", "fixed"}:
        raise ValueError("Choose 'bad' or 'fixed'.")

    original_ids = tuple(record_ids)
    if not original_ids:
        raise ValueError("Evaluation requires at least one original record ID.")
    if len(original_ids) != len(set(original_ids)):
        raise ValueError("Original record IDs must be unique.")

    predictions = dict(PREDICTIONS_BY_ID if predictions_by_id is None else predictions_by_id)
    targets = dict(TARGETS_BY_ID if targets_by_id is None else targets_by_id)

    if answered_ids is None:
        answered = (
            tuple(record_id for record_id in original_ids if record_id in predictions)
            if predictions_by_id is not None
            else ANSWERED_IDS
        )
    else:
        answered = tuple(answered_ids)

    if len(answered) != len(set(answered)):
        raise ValueError("Answered record IDs must be unique.")
    unknown = [record_id for record_id in answered if record_id not in set(original_ids)]
    if unknown:
        raise ValueError(f"Answered record IDs are not in the original records: {unknown}.")
    missing_targets = [record_id for record_id in original_ids if record_id not in targets]
    if missing_targets:
        raise ValueError(f"Missing targets for original record IDs: {missing_targets}.")
    missing_predictions = [record_id for record_id in answered if record_id not in predictions]
    if missing_predictions:
        raise ValueError(f"Missing predictions for answered record IDs: {missing_predictions}.")

    correct = sum(targets[record_id] == predictions[record_id] for record_id in answered)
    accuracy = correct / len(answered) if answered else None
    result = {
        "approach": approach,
        "accuracy": accuracy,
        "correct_records": correct,
        "answered_records": len(answered),
        "total_records": len(original_ids),
        "answered_ids": list(answered),
    }
    if approach == "fixed":
        result["coverage"] = len(answered) / len(original_ids)
    return result


def require_coverage(result: dict, record_ids: Sequence[int] = ORIGINAL_IDS) -> None:
    """Require answered-record accuracy to disclose how much of the data it covers."""
    if "coverage" not in result:
        raise ValueError(
            "An accuracy reported on answered records must also report its coverage of "
            "the original record IDs."
        )

    original_ids = tuple(record_ids)
    if not original_ids:
        raise ValueError("Evaluation requires at least one original record ID.")
    answered = result.get("answered_records")
    if answered is None:
        raise ValueError("The report must include the number of answered records.")

    expected_coverage = answered / len(original_ids)
    if not math.isclose(float(result["coverage"]), expected_coverage, rel_tol=0, abs_tol=1e-12):
        raise ValueError(
            f"Reported coverage {result['coverage']} does not match "
            f"{answered}/{len(original_ids)} = {expected_coverage}."
        )

    accuracy = result.get("accuracy")
    if answered == 0:
        if accuracy is not None:
            raise ValueError("Accuracy is undefined when no records are answered.")
    elif accuracy is None:
        raise ValueError("Accuracy must be reported when records are answered.")


require_answer_coverage = require_coverage
require_answered_coverage = require_coverage
require_prediction_coverage = require_coverage
require_report_coverage = require_coverage


def run() -> dict:
    return {
        "case": "skipped-predictions",
        "question": "Does a perfect accuracy on answered records describe all original records?",
        "measurements": [report("bad"), report("fixed")],
        "requirement": (
            "Report accuracy on answered records together with coverage of the original record IDs."
        ),
        "interpretation": (
            "The model answers four of ten records and gets all four right. Its accuracy on "
            "those records is 100%, but they cover only 40% of the original evaluation. "
            "Without coverage, the perfect answered accuracy looks like performance on all "
            "ten records."
        ),
        "limitation": (
            "Coverage says how many records were answered, not why they were skipped or "
            "whether the answered subset represents the skipped records."
        ),
    }


def verify(approach: str, answered_ids: Sequence[int] | None = None) -> None:
    require_coverage(report(approach, answered_ids))
