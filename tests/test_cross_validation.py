import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.model_selection import StratifiedKFold
from torch import nn
from torch.utils.data import Subset, TensorDataset

import nlplay.experiments.cross_validation as cross_validation_module
from nlplay.experiments import CrossValidationResult, cross_validate_torch
from nlplay.models.pytorch.sequence_dataset import SequenceDataset
from nlplay.models.pytorch.trainer import PytorchModelTrainer


def _datasets(n=96):
    torch.manual_seed(0)
    x = torch.randn(n, 4)
    y = (x[:, 0] + x[:, 1] > 0).long()
    return TensorDataset(x, y), y.numpy()


def _build():
    model = nn.Linear(4, 2)
    return model, torch.optim.SGD(model.parameters(), lr=0.5)


def _options(tmp_path, **overrides):
    options = dict(
        cv=3, val_size=0.25, seed=7, epochs=2, batch_size=16, device="cpu",
        report_train_accuracy=False, model_output_folder=str(tmp_path / "models"),
    )
    options.update(overrides)
    return options


def _indices(dataset):
    return list(dataset.indices) if isinstance(dataset, Subset) else list(range(len(dataset)))


def test_reexports_are_the_cross_validation_objects():
    assert cross_validate_torch is cross_validation_module.cross_validate_torch
    assert CrossValidationResult is cross_validation_module.CrossValidationResult


def test_importing_experiments_does_not_import_cross_validation():
    code = (
        "import sys; import nlplay.experiments; "
        "print(sorted(m for m in ('torch', 'nlplay.experiments.cross_validation') if m in sys.modules))"
    )
    output = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert output.strip() == "[]"


def test_folds_oof_predictions_metrics_and_results_file(tmp_path, monkeypatch):
    dataset, labels = _datasets()
    seen = []

    class RecordingTrainer(PytorchModelTrainer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            seen.append((self.train_ds, self.val_ds, self.test_ds))

    monkeypatch.setattr(cross_validation_module, "PytorchModelTrainer", RecordingTrainer)
    builds = []

    def build():
        builds.append(1)
        return _build()

    results_file = tmp_path / "folds.csv"
    result = cross_validate_torch(
        build, dataset, labels, results_file=str(results_file), **_options(tmp_path)
    )

    # One fresh model per fold, the folds are the seeded stratified folds, and they partition the items
    expected_folds = list(StratifiedKFold(3, shuffle=True, random_state=7).split(np.arange(len(labels)), labels))
    assert len(builds) == 3 and len(seen) == 3
    for fold, (_, test_index) in enumerate(expected_folds):
        assert np.array_equal(np.where(result.fold_of == fold)[0], np.sort(test_index))
    held_out = np.concatenate([test for _, test in expected_folds])
    assert sorted(held_out.tolist()) == list(range(len(labels)))  # every item held out exactly once

    # The held-out fold never reaches the trainer: its train/val Subsets are disjoint from it and cover the rest
    for (_, test_index), (train_ds, val_ds, test_ds) in zip(expected_folds, seen, strict=True):
        assert test_ds is None
        train_index, val_index = _indices(train_ds), _indices(val_ds)
        assert not set(train_index) & set(test_index)
        assert not set(val_index) & set(test_index)
        assert sorted(train_index + val_index) == sorted(set(range(len(labels))) - set(test_index.tolist()))

    # Out-of-fold probabilities: one prediction per item, rows sum to 1, predictions are the argmax
    assert result.oof_proba.shape == (len(labels), 2)
    assert not np.isnan(result.oof_proba).any()
    np.testing.assert_allclose(result.oof_proba.sum(axis=1), 1.0, atol=1e-6)
    np.testing.assert_array_equal(result.oof_pred, result.oof_proba.argmax(axis=1))
    assert (result.oof_pred == labels).mean() > 0.6

    # Per-fold metrics of the held-out fold, plus best epoch, epochs run and training time
    assert result.folds["fold"].tolist() == [0, 1, 2]
    for column in ("accuracy", "f1_macro", "best_epoch", "epochs_run", "train_seconds"):
        assert column in result.folds.columns
    assert ((result.folds["best_epoch"] >= 1) & (result.folds["best_epoch"] <= result.folds["epochs_run"])).all()
    assert (result.folds["train_seconds"] >= 0).all()
    for fold, (_, test_index) in enumerate(expected_folds):
        accuracy = (result.oof_pred[test_index] == labels[test_index]).mean()
        assert result.folds.loc[fold, "accuracy"] == pytest.approx(accuracy)

    summary = result.summary()
    assert summary.loc["accuracy", "mean"] == pytest.approx(result.folds["accuracy"].mean())
    assert summary.loc["accuracy", "std"] == pytest.approx(result.folds["accuracy"].std())
    assert summary.loc["train_seconds", "mean"] == pytest.approx(result.folds["train_seconds"].mean())

    # Fold rows were appended to the results file, and the checkpoints were deleted
    written = pd.read_csv(results_file)
    assert written["fold"].tolist() == [0, 1, 2]
    assert written["accuracy"].tolist() == pytest.approx(result.folds["accuracy"].tolist())
    assert list((tmp_path / "models").glob("*.pt")) == []


def test_stratification_keeps_class_proportions_in_every_fold(tmp_path):
    torch.manual_seed(0)
    labels = np.array([0] * 75 + [1] * 25)
    x = torch.randn(100, 4) + torch.where(
        torch.tensor(labels).unsqueeze(1) == 1, torch.tensor(2.0), torch.tensor(-2.0)
    )
    dataset = TensorDataset(x, torch.tensor(labels))
    result = cross_validate_torch(_build, dataset, labels, **_options(tmp_path, cv=4, epochs=1, val_size=0.2))
    for fold in range(4):
        held_out_labels = labels[result.fold_of == fold]
        assert len(held_out_labels) == 25
        assert held_out_labels.sum() in (6, 7)  # a quarter of the 25 positives, up to rounding


def test_determinism_for_a_fixed_seed(tmp_path):
    dataset, labels = _datasets(64)
    results_file = str(tmp_path / "folds.csv")
    first = cross_validate_torch(_build, dataset, labels, results_file=results_file, **_options(tmp_path / "a", cv=2, seed=3))
    second = cross_validate_torch(_build, dataset, labels, results_file=results_file, **_options(tmp_path / "b", cv=2, seed=3))
    # The second run appended its folds to the same results file instead of replacing the first run's rows
    assert len(pd.read_csv(results_file)) == 4
    np.testing.assert_array_equal(first.fold_of, second.fold_of)
    np.testing.assert_array_equal(first.oof_pred, second.oof_pred)
    np.testing.assert_allclose(first.oof_proba, second.oof_proba, rtol=0, atol=0)
    assert first.folds["accuracy"].tolist() == pytest.approx(second.folds["accuracy"].tolist())


def test_a_sklearn_splitter_object_is_accepted_and_checkpoints_can_be_kept(tmp_path):
    dataset, labels = _datasets(64)
    splitter = StratifiedKFold(2, shuffle=True, random_state=123)
    result = cross_validate_torch(
        _build, dataset, labels, keep_checkpoints=True,
        **_options(tmp_path, cv=splitter, epochs=1, seed=5),
    )
    expected = np.full(len(labels), -1)
    for fold, (_, test_index) in enumerate(splitter.split(np.arange(len(labels)), labels)):
        expected[test_index] = fold
    np.testing.assert_array_equal(result.fold_of, expected)
    names = sorted(path.name for path in (tmp_path / "models").glob("*.pt"))
    assert len(names) == 2
    assert names[0].endswith("_cv_fold0.pt") and names[1].endswith("_cv_fold1.pt")
    # Both folds of one call share that call's checkpoint namespace.
    assert names[0].removesuffix("_cv_fold0.pt") == names[1].removesuffix("_cv_fold1.pt")


def test_concurrent_calls_in_the_same_folder_do_not_share_checkpoints(tmp_path):
    dataset, labels = _datasets(64)
    options = _options(tmp_path, cv=2, epochs=1)
    cross_validate_torch(_build, dataset, labels, keep_checkpoints=True, **options)
    first = {path.name: path.read_bytes() for path in (tmp_path / "models").glob("*.pt")}
    assert len(first) == 2

    cross_validate_torch(_build, dataset, labels, keep_checkpoints=True, **options)
    all_names = {path.name for path in (tmp_path / "models").glob("*.pt")}
    # The second call kept its own cv_fold0/cv_fold1 checkpoints instead of overwriting the first's.
    assert len(all_names) == 4
    assert all((tmp_path / "models" / name).read_bytes() == content for name, content in first.items())


def test_scheduler_custom_criterion_and_log_loss_monitor(tmp_path):
    dataset, labels = _datasets(64)
    criteria = []

    def build():
        model = nn.Linear(4, 2)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
        return model, optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)

    def criterion_factory():
        criteria.append(1)
        return nn.CrossEntropyLoss(label_smoothing=0.1)

    result = cross_validate_torch(
        build, dataset, labels, monitor="log_loss", criterion_factory=criterion_factory,
        **_options(tmp_path, cv=2, seed=2),
    )
    assert len(criteria) == 2  # one fresh criterion per fold
    assert result.folds["monitor"].tolist() == ["log_loss", "log_loss"]
    assert result.folds["monitor_value"].tolist() == pytest.approx(result.folds["log_loss"].tolist())
    assert result.summary().loc["log_loss", "mean"] == pytest.approx(result.folds["log_loss"].mean())


class _BagModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.EmbeddingBag(10, 2, padding_idx=0)
        nn.init.normal_(self.embedding.weight, std=0.1)
        with torch.no_grad():
            self.embedding.weight[0].zero_()

    def forward(self, x):
        return self.embedding(x)


def test_a_bucketed_sequence_dataset_works(tmp_path):
    rng = np.random.default_rng(0)
    labels = np.array([0] * 30 + [1] * 30)
    rng.shuffle(labels)
    sequences = [
        rng.choice([1, 2, 3] if label == 0 else [4, 5, 6], size=int(rng.integers(2, 7)), replace=True)
        for label in labels
    ]
    dataset = SequenceDataset(sequences, labels, padding_idx=0, bucket=True)
    assert dataset.bucket

    def build():
        model = _BagModel()
        return model, torch.optim.Adam(model.parameters(), lr=0.05)

    result = cross_validate_torch(
        build, dataset, labels, **_options(tmp_path, cv=2, epochs=3, batch_size=8, seed=1)
    )
    assert result.oof_proba.shape == (60, 2)
    np.testing.assert_allclose(result.oof_proba.sum(axis=1), 1.0, atol=1e-6)
    assert sorted(result.fold_of.tolist()) == [0] * 30 + [1] * 30
    # Predictions in dataset order despite the length bucketing: a scrambled order would score like chance
    assert (result.oof_pred == labels).mean() > 0.75


@pytest.mark.parametrize(
    "overrides,labels_override,match",
    [
        (dict(cv=1), None, "cv must be at least 2"),
        (dict(cv=0), None, "cv must be at least 2"),
        (dict(cv=-2), None, "cv must be at least 2"),
        (dict(cv=2.5), None, "cv must be"),
        (dict(val_size=0.0), None, "val_size must be in"),
        (dict(val_size=1.0), None, "val_size must be in"),
        (dict(val_size=1.5), None, "val_size must be in"),
        (dict(val_size=-0.1), None, "val_size must be in"),
        (dict(monitor="nope"), None, "monitor must be one of"),
        (dict(), "short", "labels has"),
        (dict(), "long", "labels has"),
    ],
)
def test_invalid_arguments_raise_before_any_training(tmp_path, overrides, labels_override, match):
    dataset, labels = _datasets(32)
    builds = []

    def build():
        builds.append(1)
        return _build()

    given_labels = labels
    if labels_override == "short":
        given_labels = labels[:-1]
    elif labels_override == "long":
        given_labels = np.append(labels, 0)
    with pytest.raises(ValueError, match=match):
        cross_validate_torch(build, dataset, given_labels, **_options(tmp_path, **overrides))
    assert builds == []
