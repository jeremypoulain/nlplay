# Data and experiment tools

## Dataset report

`dataset_report` is a focused EDA check for text classification: class balance and length statistics per partition,
train vocabulary and out-of-vocabulary rates, texts shared between train and the other partitions (leakage),
labels absent from train, common data problems as warnings, and a suggested `max_len` from the train lengths.
Partitions are DataFrames or csv paths, and a `Partitions` unpacks into it. Downloading IMDB from the
Hugging Face Hub needs `pip install "nlplay-ml[hf]"`:

```python
from nlplay.data import DSManager, dataset_report

report = dataset_report(*DSManager("IMDB").get_partition_paths(), plot_path="eda_token_lengths.png")
print(report.to_frame())
print(report.suggested_max_len, report.truncated_share)  # train p95 token length, and the share it truncates
for warning in report.warnings:
    print(warning)
```

## Cross-validation

`cross_validate_torch` trains one model per stratified fold with the same `build` as the benchmark `run_torch`:
early stopping uses a validation split of each fold's training part, the held-out fold is scored once with the
restored best model, and every item gets one out-of-fold prediction.

```python
from nlplay.experiments import cross_validate_torch

result = cross_validate_torch(build, dataset, labels, cv=5, epochs=10, batch_size=32, results_file="cv_folds.csv")
print(result.summary().loc["accuracy"])  # mean +- std over the folds
print((result.oof_pred == labels).mean())  # out-of-fold accuracy
```

## Error analysis

With `pip install "nlplay-ml[explore]"` (the interactive Embedding Atlas step needs Python 3.11 or later), the
out-of-fold predictions become a per-example table (add one embedding per text first — the model's pooled
representation, or `LeafMTEncoder` embeddings — for the interactive step). An encoder passed to
`prediction_table_from_cv` fills the token lengths and unknown counts that expose truncation and unseen-token
effects:

```python
from nlplay.experiments import accuracy_by_length, confused_pairs, explore, label_issues, prediction_table_from_cv

table = prediction_table_from_cv(
    result, texts, labels, encoder=encoder, max_len=400, embeddings=embeddings
)
print(confused_pairs(table))      # which classes are confused, in both directions
print(accuracy_by_length(table))  # accuracy and loss by token-length quantile
table = label_issues(table)       # cleanlab label quality, from the out-of-fold probabilities
explore(table, path="errors.parquet")  # Embedding Atlas: filter and color the errors
```

## Other utilities

- [**tuning**](https://github.com/jeremypoulain/nlplay/blob/master/nlplay/experiments/tuning.py) : [Optuna](https://optuna.org/) hyperparameter search of PytorchModelTrainer models and scikit-learn estimators (multivariate TPE or Gaussian process sampling, Hyperband or median pruning on the epoch or fold scores, SQLite storage to resume a study). The trials share one seed and are ranked on the validation split only, the best values are then retrained with several seeds and reported on test, see `scripts/optuna_search_script.py`
- [**parlib**](https://github.com/jeremypoulain/nlplay/blob/master/nlplay/utils/parlib.py)    : Parallel Processing for large lists (ie corpus pre-processing), Pandas DataFrames or Series, using [joblib](https://joblib.readthedocs.io/en/latest/)
