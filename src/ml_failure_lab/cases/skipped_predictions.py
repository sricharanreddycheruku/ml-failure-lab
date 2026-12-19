"""Skipped predictions inflate reported accuracy.

A model that answers only the records it is confident about can report 100%
accuracy on the records it answered. That number is true and still misleading:
it says nothing about the records that were never answered. Reporting coverage
next to it makes the gap visible, and matching by record ID keeps an answer
from being paired with the wrong record.
"""

LABELS = {"r1": 1, "r2": 0, "r3": 1, "r4": 0, "r5": 1, "r6": 0, "r7": 1, "r8": 0, "r9": 1, "r10": 0}
ANSWERED = ("r2", "r4", "r7", "r10")


def fixture() -> list[str]:
    """The ten records, in their original order."""
    return list(LABELS)


def answers() -> dict[str, int]:
    """What the model answered: only four records, each one correct."""
    return {record: LABELS[record] for record in ANSWERED}


def evaluate(records: list[str], predictions: dict[str, int]) -> dict:
    """Accuracy on answered records, coverage, and accuracy over all records.

    Answers are matched by record ID, so an unanswered record can never be
    paired with another record's answer.
    """
    unknown = sorted(set(predictions) - set(records))
    if unknown:
        raise ValueError(f"unknown record(s): {', '.join(unknown)}")
    answered = [r for r in records if r in predictions]
    correct = sum(1 for r in answered if predictions[r] == LABELS[r])
    return {
        "records": len(records),
        "answered": len(answered),
        "correct": correct,
        "answered_accuracy": None if not answered else correct / len(answered),
        "coverage": len(answered) / len(records) if records else 0.0,
        "overall_accuracy": correct / len(records) if records else 0.0,
    }


def answered_accuracy() -> float:
    return evaluate(fixture(), answers())["answered_accuracy"]


def coverage() -> float:
    return evaluate(fixture(), answers())["coverage"]


def overall_accuracy() -> float:
    return evaluate(fixture(), answers())["overall_accuracy"]


def check_reported_accuracy() -> None:
    """Raise when the headline accuracy ignores the unanswered records."""
    result = evaluate(fixture(), answers())
    headline = result["answered_accuracy"]
    honest = result["overall_accuracy"]
    if headline == honest:
        return
    raise ValueError(
        f"Reported accuracy {headline:.0%} covers only the {result['answered']} of "
        f"{result['records']} answered records ({result['coverage']:.0%} coverage); "
        f"over all records it is {honest:.0%}."
    )


def run() -> dict:
    records, predictions = fixture(), answers()
    result = evaluate(records, predictions)
    none = evaluate(records, {})
    return {
        "case": "skipped-predictions",
        "question": "Does the reported accuracy describe the records the model skipped?",
        "measurements": [
            {
                "approach": "bad",
                "answered_accuracy": result["answered_accuracy"],
                "headline": f"{result['answered_accuracy']:.0%} accuracy",
            },
            {
                "approach": "fixed",
                "answered_accuracy": result["answered_accuracy"],
                "coverage": result["coverage"],
                "overall_accuracy": result["overall_accuracy"],
            },
            {
                "approach": "fixed",
                "answered_nothing": {
                    "coverage": none["coverage"],
                    "answered_accuracy": none["answered_accuracy"],
                },
            },
        ],
        "requirement": (
            "Accuracy must be reported with the coverage it was computed over, and "
            "predictions must be matched to records by ID."
        ),
        "interpretation": (
            "The model answered 4 of 10 records and got all 4 right, so accuracy over "
            "answered records is 100% while coverage is 40% and accuracy over all records "
            "is 40%. The 100% is arithmetically true and useless as a headline: six of the "
            "ten records were never predicted. A model that answers nothing has 0% coverage "
            "and no accuracy at all (None, not 0% and not a division by zero), which is the "
            "limit of the same mistake."
        ),
        "limitation": (
            "The fixture is synthetic and perfectly correct on the answered records, so it "
            "shows the reporting gap, not how abstention trades accuracy for coverage. It "
            "does not cover selective-prediction risk curves or calibration."
        ),
    }


def verify(approach: str) -> None:
    if approach == "bad":
        check_reported_accuracy()
        raise ValueError("The fixture no longer shows the coverage gap.")
    if approach == "fixed":
        result = evaluate(fixture(), answers())
        if result["answered_accuracy"] != 1.0:
            raise ValueError(
                f"Expected 100% on answered records, got {result['answered_accuracy']}."
            )
        if result["coverage"] != 0.4:
            raise ValueError(f"Expected 40% coverage, got {result['coverage']}.")
        if result["overall_accuracy"] != 0.4:
            raise ValueError(f"Expected 40% overall, got {result['overall_accuracy']}.")
        if evaluate(fixture(), {})["answered_accuracy"] is not None:
            raise ValueError("A model that answered nothing must not claim an accuracy.")
        return
    raise ValueError("Choose 'bad' or 'fixed'.")
