# Independent category encoding

## Question and prerequisites

Does independently fitting a category encoder on train and test produce consistent category mappings? This case demonstrates mapping inconsistency: if you fit an `OrdinalEncoder` independently on train and test data, the encoder learns different category-to-integer mappings when the category sets differ. This changes the meaning of the encoded column between train and test. You need basic familiarity with categorical encoding and scikit-learn's `OrdinalEncoder` to follow this example.

## Original synthetic input

The training fixture generates:
- **Train**: 200 samples with categories 'a' and 'b' (100 each)
- **Test**: 100 samples with categories 'b' and 'c' (50 each) — category 'c' is unseen in training

```
Train: X ∈ {'a', 'b'}^200
Test:  X ∈ {'b', 'c'}^100
```

## Misleading operation and correction

In the incorrect workflow, the `OrdinalEncoder` is fitted **independently on train and test**:

```python
encoder_train = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1).fit(X_train)
encoder_test = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1).fit(X_test)
train_enc = encoder_train.transform(X_train)
test_enc = encoder_test.transform(X_test)
```

Since train has categories `['a', 'b']` and test has `['b', 'c']`, the encoders learn different mappings:
- Train encoder: `'a' → 0`, `'b' → 1`
- Test encoder: `'b' → 0`, `'c' → 1`

Category `'b'` gets code `1` in training but `0` in test — **the meaning of the encoded column changes**. A model trained on train encodings will misinterpret test encodings.

The correction fits the encoder **once on training data** and reuses it for test:

```python
encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1).fit(X_train)
train_enc = encoder.transform(X_train)
test_enc = encoder.transform(X_test)
```

Now:
- `'b'` retains code `1` in both train and test
- Unseen `'c'` gets the explicit fallback code `-1`
- The encoded column has consistent meaning across train and test

## When separate encoding is fine

Fitting an encoder separately is only harmless when both splits are guaranteed to contain the exact same category set under the same deterministic ordering (for example, a fixed enum passed explicitly via `categories=...`), or when the downstream step never compares codes learned on one split against another. Even then, reusing the training-fitted encoder avoids drift if a category ever disappears from a batch.

## Run and verification

```text
python -m ml_failure_lab run independent-category-encoding
python -m ml_failure_lab verify independent-category-encoding --approach bad
python -m ml_failure_lab verify independent-category-encoding --approach fixed
```

The `bad` verification exits with code 1 and reports `FAIL: Category 'b' should map to 1 in test (consistent with training), got 0.0`. The `fixed` verification exits with code 0. Tests verify that the fixed approach produces consistent mappings with `'b' → 1` and `'c' → -1`.

## Output

Exact output of `python -m ml_failure_lab run independent-category-encoding`:

```text
Does independently fitting a category encoder on train and test produce consistent category mappings?

approach=bad | train_b_code=1.0 | test_b_code=0.0 | test_c_code=1.0 | train_categories=['a', 'b'] | test_categories=['b', 'c'] | mapping_consistent=False
approach=fixed | train_b_code=1.0 | test_b_code=1.0 | test_c_code=-1.0 | train_categories=['a', 'b'] | test_categories=['a', 'b'] | mapping_consistent=True

Requirement: Category 'b' must retain its training integer code (1) in test, and unseen category 'c' must get the explicit fallback code -1.
The bad approach fits OrdinalEncoder independently on train and test data. Since test has categories ['b', 'c'] and train has ['a', 'b'], the encoder learns different mappings: train maps 'b'→1, but test maps 'b'→0 and 'c'→1. This changes the meaning of the encoded column between train and test. The fixed approach fits the encoder once on training data and reuses it for test, with handle_unknown='use_encoded_value' and unknown_value=-1 ensuring unseen category 'c' gets -1 while 'b' keeps its training code 1.

Limit: This case demonstrates mapping inconsistency from independent encoder fitting. Real-world leakage can also occur from target encoding (using label means), which is covered by the validation-target-encoding case.
```

## Limits and reference

This case demonstrates mapping inconsistency from independent encoder fitting. Real-world leakage can also occur from target encoding (using label means), which is covered by the [validation-target-encoding](validation-target-encoding.md) case.

Reference: [scikit-learn OrdinalEncoder documentation](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.OrdinalEncoder.html).
