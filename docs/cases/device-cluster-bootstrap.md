# Device-cluster bootstrap

## Question

What is the right resampling unit when several readings come from the same device?

## The fixture

Four devices have four repeated readings each. Each device has a different baseline and small within-device variation:

| Device | Readings | Mean |
|---|---|---:|
| device-a | 9, 10, 11, 10 | 10 |
| device-b | 19, 20, 21, 20 | 20 |
| device-c | 29, 30, 31, 30 | 30 |
| device-d | 39, 40, 41, 40 | 40 |

The overall point estimate is 25. Readings from one device share device-specific effects, so they are not four independent devices.

## Incorrect approach: resample readings

The bad approach draws 16 individual readings with replacement. It can select one reading from a device and omit the others, breaking the clusters and treating correlated measurements as independent.

## Correction: resample devices

The fixed approach draws four device IDs with replacement. Every selected device draw carries all four original readings. If a device is drawn twice, all four readings appear twice.

A fixed-seed example draws `device-d`, `device-c`, `device-c`, `device-b`:

| Device | Source rows | Resampled rows |
|---|---:|---:|
| device-a | 4 | 0 |
| device-b | 4 | 4 |
| device-c | 4 | 8 |
| device-d | 4 | 4 |

The repeated `device-c` draw contributes eight rows.

## Run

```bash
python -m ml_failure_lab run device-cluster-bootstrap
```

## Output

```text
What is the right resampling unit when readings share a device?

approach=bad | resampling_unit=reading | estimate=25.0 | ci_95=[19.375, 30.5] | interval_width=11.125 | confidence_level=0.95
approach=fixed | resampling_unit=device | estimate=25.0 | ci_95=[15.0, 35.0] | interval_width=20.0 | confidence_level=0.95

Requirement: Sample device IDs with replacement and include every original reading for each sampled device draw.
Readings from one device share device-specific effects. Row-wise resampling breaks those clusters; device-level resampling keeps each device's readings together, including repeated device draws. The point estimate is unchanged; the uncertainty calculation uses the independent device as its unit. With seed 0, the example device draws are device-d, device-c, device-c, device-b; the repeated device-c draw contributes all four readings twice.

Limit: The exact intervals and their relative widths belong to this synthetic fixture; a device-level interval is not guaranteed to be wider for every dataset or seed. Row-wise resampling is appropriate when each reading is genuinely an independent unit, such as one reading from each different device.
```

## Verify the requirement

```bash
python -m ml_failure_lab verify device-cluster-bootstrap --approach bad
# FAIL: Each sampled device draw must include all of its original readings exactly once.

python -m ml_failure_lab verify device-cluster-bootstrap --approach fixed
# PASS: device-cluster-bootstrap meets its declared requirement.
```

The test fixes the seed, includes a repeated device draw, and compares resampled `(device_id, reading_id)` counts with the source readings for every selected device.

## When row-wise resampling is appropriate

Row-wise resampling is appropriate when each reading is an independent sampling unit, such as one reading from each different device. When several readings share a device, patient, site, household, or other sampled source, preserve that cluster structure (or use a method suited to the actual sampling design).
