from collections import Counter

import numpy as np
import pytest

from ml_failure_lab.cases import device_cluster_bootstrap as case


def test_fixture_has_repeated_readings_from_a_small_number_of_devices():
    rows = case.samples()
    assert len({row.device_id for row in rows}) == 4
    assert set(Counter(row.device_id for row in rows).values()) == {4}


def test_row_bootstrap_is_reproducible():
    rows = case.samples()
    assert case.row_bootstrap(rows, seed=0) == case.row_bootstrap(rows, seed=0)


def test_device_bootstrap_keeps_every_reading_for_repeated_device_draws():
    rows = case.samples()
    sampled_device_ids, resampled_rows = case.device_bootstrap(rows, seed=0)

    assert sampled_device_ids == ["device-d", "device-c", "device-c", "device-b"]
    source_counts = Counter(row.device_id for row in rows)
    draw_counts = Counter(sampled_device_ids)
    actual_counts = Counter(row.device_id for row in resampled_rows)
    assert actual_counts == {
        device_id: source_counts[device_id] * draws for device_id, draws in draw_counts.items()
    }

    expected_readings = Counter(
        row for device_id in sampled_device_ids for row in rows if row.device_id == device_id
    )
    actual_readings = Counter(resampled_rows)
    assert actual_readings == expected_readings


def test_device_requirement_rejects_row_bootstrap_and_accepts_cluster_bootstrap():
    with pytest.raises(ValueError, match="all of its original readings"):
        case.verify("bad")
    case.verify("fixed")


def test_device_requirement_rejects_a_missing_reading():
    rows = case.samples()
    sampled_device_ids, resampled_rows = case.device_bootstrap(rows, seed=0)
    with pytest.raises(ValueError, match="all of its original readings"):
        case.require_device_resampling(rows, sampled_device_ids, resampled_rows[:-1])


def test_bootstrap_intervals_are_deterministic_and_finite():
    rows = case.samples()
    first = case.bootstrap_interval(rows, "device", n_resamples=200, seed=7)
    second = case.bootstrap_interval(rows, "device", n_resamples=200, seed=7)
    assert first == second
    assert np.isfinite(list(first.values())).all()
    assert first["lower"] <= first["upper"]


def test_run_reports_both_resampling_units_and_is_reproducible():
    result = case.run()
    assert result == case.run()
    assert [row["approach"] for row in result["measurements"]] == ["bad", "fixed"]
    assert [row["resampling_unit"] for row in result["measurements"]] == ["reading", "device"]
    assert all(row["ci_95"][0] <= row["ci_95"][1] for row in result["measurements"])
    assert result["device_draw_example"]["sampled_device_ids"].count("device-c") == 2


def test_bootstrap_interval_rejects_invalid_inputs():
    with pytest.raises(ValueError, match="At least one reading"):
        case.bootstrap_interval([], "row")
    with pytest.raises(ValueError, match="positive"):
        case.bootstrap_interval(case.samples(), "row", n_resamples=0)
    with pytest.raises(ValueError, match="Choose 'row' or 'device'"):
        case.bootstrap_interval(case.samples(), "measurement")


def test_verify_rejects_unknown_approach():
    with pytest.raises(ValueError, match="Choose 'bad' or 'fixed'"):
        case.verify("unknown")
