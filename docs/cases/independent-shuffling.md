# Independent shuffling

## Question and prerequisites

Do features and labels keep their row pairing after shuffling? When you shuffle a dataset before splitting or batching, features and labels must move together. Calling a random shuffle separately on features and labels silently pairs feature rows with another row's label. You need basic familiarity with NumPy indexing and permutations to follow this example.

## Original synthetic input

The fixture creates four rows with explicit row IDs A to D, one numeric feature, and binary labels `[0, 1, 0, 1]`:

| `row_id` | `feature` | `label` |
|---|---:|---:|
| A | 10 | 0 |
| B | 20 | 1 |
| C | 30 | 0 |
| D | 40 | 1 |

Every `row_id` uniquely identifies one `(feature, label)` pair.

## Misleading operation and correction

In the incorrect workflow, two separate permutations are generated for features and labels:

```python
feature_order = np.random.default_rng(7).permutation(len(row_ids))
label_order = np.random.default_rng(19).permutation(len(row_ids))

feature_row_ids = row_ids[feature_order]
label_row_ids = row_ids[label_order]
shuffled_features = features[feature_order]
shuffled_labels = labels[label_order]
```

This produces `feature_row_ids=['A', 'C', 'B', 'D']` and `label_row_ids=['D', 'B', 'A', 'C']`, breaking all 4 of 4 rows. For example, row `A` (`feature=10`, originally `label=0`) is paired with row `D`'s label (`1`), and row `B` (`feature=20`, originally `label=1`) is paired with row `A`'s label (`0`).

The correction generates one shared permutation and indexes row IDs, features, and labels with it:

```python
shared_order = np.random.default_rng(7).permutation(len(row_ids))

feature_row_ids = row_ids[shared_order]
label_row_ids = row_ids[shared_order]
shuffled_features = features[shared_order]
shuffled_labels = labels[shared_order]
```

Now both `feature_row_ids` and `label_row_ids` are `['A', 'C', 'B', 'D']`, and every feature row keeps its original label.

## Run and verification

```text
python -m ml_failure_lab run independent-shuffling
python -m ml_failure_lab verify independent-shuffling --approach bad
python -m ml_failure_lab verify independent-shuffling --approach fixed
```

Expected verification lines:

```text
FAIL: Independent shuffling broke feature/label pairing on 4 row(s): [('A', 'D'), ('C', 'B'), ('B', 'A'), ('D', 'C')].
PASS: independent-shuffling meets its declared requirement.
```

The `bad` verification exits with code 1 because `feature_row_ids` and `label_row_ids` disagree on 4 rows. The `fixed` verification exits with code 0. Tests check row ID equality, preserved `(feature, label)` pairs across multiple seeds, a swap of two same-label rows with different IDs (`A` and `C`), and tampered inputs.

## Output

Exact output of `python -m ml_failure_lab run independent-shuffling`:

```text
Do features and labels keep their row pairing after shuffling?

approach=bad | original_row_ids=['A', 'B', 'C', 'D'] | feature_row_ids=['A', 'C', 'B', 'D'] | label_row_ids=['D', 'B', 'A', 'C'] | original_pairs=[{'feature_row_id': 'A', 'label_row_id': 'A', 'feature': 10, 'label': 0}, {'feature_row_id': 'B', 'label_row_id': 'B', 'feature': 20, 'label': 1}, {'feature_row_id': 'C', 'label_row_id': 'C', 'feature': 30, 'label': 0}, {'feature_row_id': 'D', 'label_row_id': 'D', 'feature': 40, 'label': 1}] | shuffled_pairs=[{'feature_row_id': 'A', 'label_row_id': 'D', 'feature': 10, 'label': 1}, {'feature_row_id': 'C', 'label_row_id': 'B', 'feature': 30, 'label': 1}, {'feature_row_id': 'B', 'label_row_id': 'A', 'feature': 20, 'label': 0}, {'feature_row_id': 'D', 'label_row_id': 'C', 'feature': 40, 'label': 0}] | mismatched_rows=4 | pairing_preserved=False
approach=fixed | original_row_ids=['A', 'B', 'C', 'D'] | feature_row_ids=['A', 'C', 'B', 'D'] | label_row_ids=['A', 'C', 'B', 'D'] | original_pairs=[{'feature_row_id': 'A', 'label_row_id': 'A', 'feature': 10, 'label': 0}, {'feature_row_id': 'B', 'label_row_id': 'B', 'feature': 20, 'label': 1}, {'feature_row_id': 'C', 'label_row_id': 'C', 'feature': 30, 'label': 0}, {'feature_row_id': 'D', 'label_row_id': 'D', 'feature': 40, 'label': 1}] | shuffled_pairs=[{'feature_row_id': 'A', 'label_row_id': 'A', 'feature': 10, 'label': 0}, {'feature_row_id': 'C', 'label_row_id': 'C', 'feature': 30, 'label': 0}, {'feature_row_id': 'B', 'label_row_id': 'B', 'feature': 20, 'label': 1}, {'feature_row_id': 'D', 'label_row_id': 'D', 'feature': 40, 'label': 1}] | mismatched_rows=0 | pairing_preserved=True

Requirement: After shuffling, every feature row must remain paired with its original label and the same set of row IDs.
The bad approach calls two separate random permutations on features and labels, so feature_row_ids and label_row_ids diverge and rows receive the wrong labels. The fixed approach generates one shared permutation and indexes row IDs, features, and labels with it, preserving every pair.

Limit: Checking row ID alignment verifies that shuffling preserved existing pairs. It does not verify that labels were accurate in the original dataset or that later splitting avoids group or time leakage.
```

## Limits and reference

Independently permuting labels is intentionally valid for a **permutation test**, where the goal is to construct a null distribution with no relationship between features and labels. For normal training, validation, or batch shuffling, features and labels must always share the same permutation.

Checking row ID alignment proves that shuffling preserved existing pairs; it does not check whether the original labels were correct or whether later splitting introduces group or time leakage.

References:
- [numpy.random.Generator.permutation](https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.permutation.html)
- [sklearn.utils.shuffle](https://scikit-learn.org/stable/modules/generated/sklearn.utils.shuffle.html)
