# ml-failure-lab

Small, runnable ML evaluation failures. Each case shows a mistake that makes a score look better than it is, the correction, and a test that checks the actual requirement. Every case runs in seconds on synthetic data.

## Install and run

```text
pip install ml-failure-lab
ml-failure-lab list
ml-failure-lab run group-leakage
ml-failure-lab verify group-leakage --approach bad
```

`run` prints the incorrect and corrected measurements. `verify` exits 1 when the approach breaks the declared requirement and 0 when it meets it. To inspect your own train and test CSV files, see [Check your split](checking-your-split.md) ([open in Colab](https://colab.research.google.com/github/sricharanreddycheruku/ml-failure-lab/blob/main/notebooks/check-your-split.ipynb)).

## Cases

| Case | Question |
|---|---|
| [group-leakage](cases/group-leakage.md) | Are test entities really absent from training? |
| [training-as-test](cases/training-as-test.md) | Did a generalization score use only unseen records? |
| [feature-selection](cases/feature-selection.md) | Did choosing features use held-out labels? |
| [validation-target-encoding](cases/validation-target-encoding.md) | Can validation labels change the values given to the model? |
| [tuning-on-test](cases/tuning-on-test.md) | Did the final test records choose the hyperparameter they then report? |
| [minority-recall](cases/minority-recall.md) | Does the model detect the rare target class? |
| [subgroup-reporting](cases/subgroup-reporting.md) | Does the aggregate describe each predefined group? |
| [source-image-split](cases/source-image-split.md) | Do augmented versions of the same source image leak across the train/test split? |
| [different-comparison-records](cases/different-comparison-records.md) | Were candidates evaluated on the same held-out records? |
| [device-cluster-bootstrap](cases/device-cluster-bootstrap.md) | Does uncertainty resampling keep repeated readings from the same device together? |
| [resampled-test-population](cases/resampled-test-population.md) | Was the report measured on the original test population? |
| [unequal-batch-metrics](cases/unequal-batch-metrics.md) | Does the batch mean measure accuracy over all records? |
| [numeric-feature-order](cases/numeric-feature-order.md) | Does passing a NumPy array preserve the meaning of numeric columns? |
| [future-rolling-feature](cases/future-rolling-feature.md) | Was every observation in a rolling feature available at prediction time? |
| [post-outcome-feature](cases/post-outcome-feature.md) | Was every input available when the prediction was made? |
| [test-scaler-refit](cases/test-scaler-refit.md) | Did test preprocessing preserve the training scale and origin? |
| [training-only-imputation](cases/training-only-imputation.md) | Did missing-value imputation fit statistics on training rows only? |
| [fold-local-scaling](cases/fold-local-scaling.md) | Did each scaler exclude the fold’s validation IDs? |
| [future-period-split](cases/future-period-split.md) | Does the evaluation describe a model frozen before a future period? |
| [positive-class-column](cases/positive-class-column.md) | Do predicted event probabilities correspond to the declared positive class? |
| [mse-broadcasting](cases/mse-broadcasting.md) | Does MSE compare each target with its own prediction? |

Source, issues and releases are on [GitHub](https://github.com/sricharanreddycheruku/ml-failure-lab). To add a case, start with the [contribution map](contribution-map.md).
