"""Repeated readings from one device are not independent sampling units."""

from collections import Counter
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Reading:
    device_id: str
    reading_id: int
    value: float


def samples() -> list[Reading]:
    """Return four devices with four repeated, mildly noisy readings each."""
    values = {
        "device-a": (9.0, 10.0, 11.0, 10.0),
        "device-b": (19.0, 20.0, 21.0, 20.0),
        "device-c": (29.0, 30.0, 31.0, 30.0),
        "device-d": (39.0, 40.0, 41.0, 40.0),
    }
    return [
        Reading(device_id, reading_id, value)
        for device_id, readings in values.items()
        for reading_id, value in enumerate(readings)
    ]


def _row_resample(rows: list[Reading], rng: np.random.Generator) -> list[Reading]:
    indices = rng.integers(0, len(rows), size=len(rows))
    return [rows[int(index)] for index in indices]


def _device_resample(
    rows: list[Reading],
    rng: np.random.Generator,
) -> tuple[list[str], list[Reading]]:
    device_ids = sorted({row.device_id for row in rows})
    sampled_device_ids = [
        str(device_id) for device_id in rng.choice(device_ids, size=len(device_ids), replace=True)
    ]
    resampled_rows = [
        row for device_id in sampled_device_ids for row in rows if row.device_id == device_id
    ]
    return sampled_device_ids, resampled_rows


def row_bootstrap(rows: list[Reading], seed: int = 42) -> list[Reading]:
    """Incorrectly resample individual readings as if they were independent."""
    return _row_resample(rows, np.random.default_rng(seed))


def device_bootstrap(
    rows: list[Reading],
    seed: int = 42,
) -> tuple[list[str], list[Reading]]:
    """Resample device IDs with replacement and carry every reading along."""
    return _device_resample(rows, np.random.default_rng(seed))


def require_device_resampling(
    source_rows: list[Reading],
    sampled_device_ids: list[str],
    resampled_rows: list[Reading],
) -> None:
    """Require every device draw to include all of that device's source readings."""
    if not source_rows or not sampled_device_ids:
        raise ValueError("A device bootstrap requires source readings and device draws.")

    source_device_ids = {row.device_id for row in source_rows}
    if any(device_id not in source_device_ids for device_id in sampled_device_ids):
        raise ValueError("Every sampled device ID must exist in the source readings.")

    expected = Counter(
        row for device_id in sampled_device_ids for row in source_rows if row.device_id == device_id
    )
    actual = Counter(resampled_rows)
    if actual != expected:
        raise ValueError(
            "Each sampled device draw must include all of its original readings exactly once."
        )


def bootstrap_interval(
    rows: list[Reading],
    unit: str,
    n_resamples: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Return a 95% percentile bootstrap interval for the mean reading."""
    if not rows:
        raise ValueError("At least one reading is required.")
    if n_resamples < 1:
        raise ValueError("n_resamples must be positive.")
    if unit not in {"row", "device"}:
        raise ValueError("Choose 'row' or 'device' as the resampling unit.")

    rng = np.random.default_rng(seed)
    means = np.empty(n_resamples, dtype=float)
    for index in range(n_resamples):
        if unit == "row":
            resampled_rows = _row_resample(rows, rng)
        else:
            _, resampled_rows = _device_resample(rows, rng)
        means[index] = np.mean([row.value for row in resampled_rows])

    lower, upper = np.quantile(means, [0.025, 0.975])
    return {
        "lower": float(lower),
        "upper": float(upper),
        "bootstrap_mean": float(np.mean(means)),
    }


def run() -> dict:
    rows = samples()
    point_estimate = float(np.mean([row.value for row in rows]))
    measurements = []
    for approach, unit in [("bad", "row"), ("fixed", "device")]:
        interval = bootstrap_interval(rows, unit, n_resamples=2000, seed=42)
        lower, upper = interval["lower"], interval["upper"]
        measurements.append(
            {
                "approach": approach,
                "resampling_unit": "reading" if unit == "row" else "device",
                "estimate": round(point_estimate, 3),
                "ci_95": [round(lower, 3), round(upper, 3)],
                "interval_width": round(upper - lower, 3),
                "confidence_level": 0.95,
            }
        )

    sampled_device_ids, resampled_rows = device_bootstrap(rows, seed=0)
    source_counts = Counter(row.device_id for row in rows)
    resampled_counts = Counter(row.device_id for row in resampled_rows)
    return {
        "case": "device-cluster-bootstrap",
        "question": "What is the right resampling unit when readings share a device?",
        "measurements": measurements,
        "device_draw_example": {
            "seed": 0,
            "sampled_device_ids": sampled_device_ids,
            "source_rows_per_device": dict(sorted(source_counts.items())),
            "resampled_rows_per_device": dict(sorted(resampled_counts.items())),
        },
        "requirement": (
            "Sample device IDs with replacement and include every original reading "
            "for each sampled device draw."
        ),
        "interpretation": (
            "Readings from one device share device-specific effects. Row-wise resampling "
            "breaks those clusters; device-level resampling keeps each device's readings "
            "together, including repeated device draws. The point estimate is unchanged; "
            "the uncertainty calculation uses the independent device as its unit. "
            "With seed 0, the example device draws are device-d, device-c, device-c, "
            "device-b; the repeated device-c draw contributes all four readings twice."
        ),
        "limitation": (
            "The exact intervals and their relative widths belong to this synthetic fixture; "
            "a device-level interval is not guaranteed to be wider for every dataset or seed. "
            "Row-wise resampling is appropriate when each reading is genuinely an independent "
            "unit, such as one reading from each different device."
        ),
    }


def verify(approach: str) -> None:
    rows = samples()
    if approach == "bad":
        resampled_rows = row_bootstrap(rows, seed=0)
        sampled_device_ids = [row.device_id for row in resampled_rows]
    elif approach == "fixed":
        sampled_device_ids, resampled_rows = device_bootstrap(rows, seed=0)
    else:
        raise ValueError("Choose 'bad' or 'fixed'.")
    require_device_resampling(rows, sampled_device_ids, resampled_rows)
