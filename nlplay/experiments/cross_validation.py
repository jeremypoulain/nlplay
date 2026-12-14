"""
Stratified cross-validation of PyTorch models: one freshly built model per fold, early stopping and best-epoch
selection on a stratified validation split taken from the fold's training part, and a single scoring of the
held-out fold with the restored best model. Out-of-fold probabilities therefore come from a model that never
trained on, validated on or selected an epoch from the items it predicts.
"""
import logging
import numbers
import os
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from uuid import uuid4

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch import nn
from torch.utils.data import Dataset, Subset

from nlplay.models.pytorch.metrics import MONITOR_METRICS, compute_metrics
from nlplay.models.pytorch.trainer import PytorchModelTrainer
from nlplay.models.pytorch.utils import set_seed

logger = logging.getLogger(__name__)

# Scalar metrics of compute_metrics reported per fold, in row order (per_class and the confusion matrix are
# dropped: one row per fold stays a flat, csv-friendly table)
METRIC_COLUMNS = (
    "accuracy", "balanced_accuracy", "f1_macro", "f1_weighted", "precision_macro", "recall_macro",
    "precision_weighted", "recall_weighted", "mcc", "roc_auc", "log_loss",
)

# Rows of summary(): the fold metrics plus the cost of each fold
SUMMARY_COLUMNS = METRIC_COLUMNS + ("best_epoch", "epochs_run", "train_seconds")

# PytorchModelTrainer parameters that cross_validate_torch sets itself
_RESERVED_TRAINER_KWARGS = (
    "model", "criterion", "optimizer", "lr_scheduler", "train_ds", "val_ds", "test_ds", "monitor",
    "model_output_folder", "checkpoint_file_suffix",
)


@dataclass
class CrossValidationResult:
    """Result of cross_validate_torch: one row per fold, the out-of-fold probabilities and their fold of origin."""

    folds: pd.DataFrame
    oof_proba: np.ndarray
    oof_pred: np.ndarray
    fold_of: np.ndarray
    monitor: str = "accuracy"
    labels: np.ndarray | None = None

    def __post_init__(self):
        self.oof_proba = np.asarray(self.oof_proba)
        self.oof_pred = np.asarray(self.oof_pred) if self.oof_pred is not None else self.oof_proba.argmax(axis=1)
        self.fold_of = np.asarray(self.fold_of, dtype=int)
        if self.labels is not None:
            self.labels = np.asarray(self.labels)

    def summary(self) -> pd.DataFrame:
        """Mean and (sample) standard deviation of the fold metrics, one row per metric."""
        columns = [column for column in SUMMARY_COLUMNS if column in self.folds.columns]
        if not columns:
            return pd.DataFrame(columns=["mean", "std"])
        values = self.folds[columns].apply(pd.to_numeric, errors="coerce")
        return pd.DataFrame({"mean": values.mean(), "std": values.std()})


def _append_rows(path: str | os.PathLike | None, rows: list[dict]) -> None:
    # Appended after every fold, so that an interrupted cross-validation keeps its finished folds. The fold
    # rows have their own schema, so this cannot reuse benchmark._append_rows, which reindexes to the
    # benchmark columns and would drop the fold metrics.
    if path is None:
        return
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    pd.DataFrame(rows).to_csv(path, mode="a", header=not os.path.isfile(path), index=False)


def _validate_labels(labels, n_items: int) -> np.ndarray:
    labels = np.asarray(labels)
    if labels.ndim != 1:
        raise ValueError(f"labels must be a one-dimensional array of class indices, got shape {labels.shape}")
    if len(labels) != n_items:
        raise ValueError(f"labels has {len(labels)} entries but the dataset has {n_items} items")
    if labels.dtype.kind == "f" and np.isfinite(labels).all() and np.equal(labels, np.round(labels)).all():
        labels = labels.astype(np.int64)
    if labels.dtype.kind not in "iu":
        raise ValueError("labels must contain integer class indices >= 0")
    if len(labels) and labels.min() < 0:
        raise ValueError("labels must contain integer class indices >= 0")
    return labels.astype(np.int64, copy=False)


def _fold_indices(cv, labels: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """(train, held-out) index pairs of every fold, checked to partition the items exactly once."""
    n_items = len(labels)
    # An integer cv never reaches this helper: the caller builds its seeded StratifiedKFold itself
    if hasattr(cv, "split"):
        splits = list(cv.split(np.arange(n_items), labels))
    elif isinstance(cv, Iterable) and not isinstance(cv, (str, bytes)):
        splits = list(cv)
    else:
        raise ValueError("cv must be an integer >= 2, a scikit-learn splitter or an iterable of (train, test) folds")
    folds = []
    for train_index, test_index in splits:
        train_index, test_index = np.asarray(train_index, dtype=int), np.asarray(test_index, dtype=int)
        if not len(train_index) or not len(test_index):
            raise ValueError("every fold needs a nonempty training part and a nonempty held-out part")
        if np.intersect1d(train_index, test_index).size:
            raise ValueError("a fold's held-out part overlaps its training part")
        if train_index.min() < 0 or train_index.max() >= n_items or test_index.min() < 0 or test_index.max() >= n_items:
            raise ValueError("fold indices must be in range of the dataset")
        if len(np.unique(train_index)) != len(train_index):
            raise ValueError("a fold's training part repeats items")
        folds.append((train_index, test_index))
    held_out = np.concatenate([test_index for _, test_index in folds]) if folds else np.array([], dtype=int)
    if len(held_out) != n_items or not np.array_equal(np.sort(held_out), np.arange(n_items)):
        raise ValueError(
            "the folds must be disjoint and cover every item exactly once, otherwise out-of-fold predictions "
            "would miss or repeat items"
        )
    return folds


def cross_validate_torch(
    build: Callable[[], tuple],
    dataset: Dataset,
    labels,
    cv=5,
    val_size: float = 0.1,
    seed: int = 0,
    monitor: str = "accuracy",
    criterion_factory: Callable[[], nn.Module] = nn.CrossEntropyLoss,
    model_output_folder: str | os.PathLike = "",
    keep_checkpoints: bool = False,
    results_file: str | os.PathLike | None = None,
    **trainer_kwargs,
) -> CrossValidationResult:
    """
    Train one model per fold on the folds of a stratified cross-validation and score every item once, with the
    model of the fold that held it out.

    :param build: called after seeding, returns (model, optimizer) or (model, optimizer, lr_scheduler), exactly
        like the build of nlplay.experiments.benchmark.run_torch. Called once per fold, so it must build fresh
        model and optimizer instances.
    :param dataset: any map-style torch Dataset. Folds are Subsets of it (the trainer's bucketing batch samplers
        support them), the data is not copied.
    :param labels: class index of every item of dataset, used for stratification and the inner validation split.
        The dataset is not iterated to read them.
    :param cv: number of folds (StratifiedKFold with shuffle, random_state=seed), a scikit-learn splitter object,
        or an iterable of (train, held-out) index pairs. The held-out folds must partition the items.
    :param val_size: share of each fold's training part held out, stratified, for early stopping and best-epoch
        selection, the trainer's validation set. The held-out fold itself is never used for model selection.
    :param seed: seed of the folds, the inner splits and every fold's training.
    :param monitor: validation metric of the trainer, also logged as mean +- std over the folds.
    :param criterion_factory: builds the trainer criterion of every fold.
    :param model_output_folder: folder of the fold checkpoints, named with a run id unique to this
        call followed by cv_fold<fold>, so concurrent calls in the same folder cannot overwrite or
        delete each other's checkpoints.
    :param keep_checkpoints: keep the best-epoch checkpoint of every fold, deleted after its scoring by default.
    :param results_file: csv file the fold rows are appended to after every fold.
    :param trainer_kwargs: other PytorchModelTrainer parameters, e.g. batch_size, epochs, device.
        train_ds/val_ds/test_ds/monitor/model_output_folder/checkpoint_file_suffix are set by this function.
    :returns: a CrossValidationResult with the per-fold metrics (those of compute_metrics on the held-out fold,
        plus best_epoch, epochs_run and train_seconds), the out-of-fold probabilities and predictions, and the
        fold index of every item.
    """
    reserved = [name for name in _RESERVED_TRAINER_KWARGS if name in trainer_kwargs]
    if reserved:
        raise ValueError(f"{', '.join(reserved)} are set by cross_validate_torch and cannot be passed as trainer_kwargs")
    if isinstance(val_size, bool) or not isinstance(val_size, numbers.Real) or not 0 < val_size < 1:
        raise ValueError(f"val_size must be in (0, 1), got {val_size!r}")
    if monitor not in MONITOR_METRICS:
        raise ValueError(f"monitor must be one of {MONITOR_METRICS}, got {monitor!r}")
    try:
        n_items = len(dataset)
    except TypeError as error:
        raise ValueError("dataset must be a sized map-style torch Dataset") from error
    if not n_items:
        raise ValueError("dataset must be nonempty")
    labels = _validate_labels(labels, n_items)
    n_classes = int(labels.max()) + 1

    if isinstance(cv, numbers.Integral) and not isinstance(cv, bool):
        if cv < 2:
            raise ValueError(f"cv must be at least 2, got {cv}")
        folds = list(StratifiedKFold(n_splits=int(cv), shuffle=True, random_state=seed).split(np.arange(n_items), labels))
    else:
        folds = _fold_indices(cv, labels)
    folds = [(np.asarray(train_index, dtype=int), np.asarray(test_index, dtype=int)) for train_index, test_index in folds]

    # Unique to this call: two concurrent cross-validations in the same folder must not share
    # checkpoint paths (cv_fold<fold> alone collides), or one could restore or delete the other's.
    run_id = uuid4().hex
    oof_proba = np.full((n_items, n_classes), np.nan)
    fold_of = np.full(n_items, -1, dtype=int)
    for fold, (_, test_index) in enumerate(folds):
        fold_of[test_index] = fold

    rows = []
    for fold, (train_index, test_index) in enumerate(folds):
        try:
            inner_train_index, inner_val_index = train_test_split(
                train_index, test_size=val_size, shuffle=True, random_state=seed, stratify=labels[train_index]
            )
        except ValueError as error:
            raise ValueError(
                f"cannot make a stratified inner validation split (val_size={val_size}) of fold {fold}: {error}"
            ) from error
        set_seed(seed)
        model, optimizer, *scheduler = build()
        trainer = PytorchModelTrainer(
            model, criterion_factory(), optimizer, lr_scheduler=scheduler[0] if scheduler else None,
            train_ds=Subset(dataset, inner_train_index.tolist()), val_ds=Subset(dataset, inner_val_index.tolist()),
            monitor=monitor, model_output_folder=model_output_folder,
            checkpoint_file_suffix=f"{run_id}_cv_fold{fold}",
            **trainer_kwargs,
        )
        try:
            trainer.train_evaluate(seed=seed, check_dl=False)
            # The trainer has restored its best epoch by now: the held-out fold is scored exactly once, here,
            # and through the trainer's loader so that its collate_fn and bucketing sampler apply to the Subset.
            held_out_dl = trainer._data_loader(Subset(dataset, test_index.tolist()), shuffle=False)
            y_true, y_pred, y_prob = trainer.predict(held_out_dl)
            # Keep the model's dtype for compute_metrics: casting float32 probabilities to float64 first makes
            # scikit-learn's log_loss reject rows that sum to 1 only up to float32 rounding
            y_prob = np.asarray(y_prob)
            if y_prob.shape != (len(test_index), n_classes):
                raise ValueError(
                    f"fold {fold}: the model predicted probabilities of shape {y_prob.shape}, "
                    f"expected ({len(test_index)}, {n_classes}) from the labels"
                )
            oof_proba[test_index] = y_prob
            metrics = compute_metrics(y_true, y_pred, y_prob)
        finally:
            if not keep_checkpoints and os.path.isfile(trainer.checkpoint_path):
                os.remove(trainer.checkpoint_path)
        row = {
            "fold": fold,
            "seed": seed,
            # Trainer train/val split of the fold's training part, and the held-out fold
            "n_train": len(inner_train_index),
            "n_val": len(inner_val_index),
            "n_test": len(test_index),
            "best_epoch": trainer.best_epoch,
            "epochs_run": len(trainer.history),
            "train_seconds": sum(e["train_seconds"] for e in trainer.history),
            **{name: metrics.get(name) for name in METRIC_COLUMNS},
            "monitor": monitor,
            "monitor_value": metrics.get(monitor),
        }
        rows.append(row)
        _append_rows(results_file, [row])
        logger.info(
            "Cross-validation fold %d/%d: %s %s", fold + 1, len(folds), monitor,
            "n/a" if row["monitor_value"] is None else f"{row['monitor_value']:.4f}",
        )

    result = CrossValidationResult(
        folds=pd.DataFrame(rows), oof_proba=oof_proba, oof_pred=oof_proba.argmax(axis=1),
        fold_of=fold_of, monitor=monitor, labels=labels,
    )
    summary = result.summary()
    if monitor in summary.index and np.isfinite(summary.loc[monitor, "mean"]):
        logger.info(
            "Cross-validation (%d folds): %s %.4f +- %.4f",
            len(folds), monitor, summary.loc[monitor, "mean"], summary.loc[monitor, "std"],
        )
    else:
        logger.info("Cross-validation (%d folds): %s n/a", len(folds), monitor)
    return result
