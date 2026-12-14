"""
Benchmark harness: several seeds per model, quality and cost metrics per run, mean and std per model, and the
tokenizer statistics that go with each tokenizer. PyTorch models go through the PytorchModelTrainer, scikit-learn
baselines (e.g. NBSVM, fastText) through fit / predict, so that both land in the same results table.
"""
import json
import logging
import os
import time
from collections.abc import Callable, Sequence
from uuid import uuid4

import numpy as np
import pandas as pd
import torch
from torch import nn

from nlplay.features.sequence_encoders import SequenceEncoder
from nlplay.models.pytorch.metrics import LOWER_IS_BETTER, MONITOR_METRICS, compute_metrics
from nlplay.models.pytorch.trainer import PytorchModelTrainer
from nlplay.models.pytorch.utils import set_seed

logger = logging.getLogger(__name__)

# Metrics summarised as mean and std over the seeds
SUMMARY_METRICS = (
    "accuracy", "f1_macro", "train_seconds", "time_to_target", "tokens_per_second", "peak_vram_mb",
    "params_total", "params_embedding", "params_encoder_head",
)

# Columns of every results row, in order, so that PyTorch and scikit-learn rows share one csv file
RESULT_COLUMNS = (
    "model", "tokenizer", "seed", "accuracy", "f1_macro", "reported_on", "best_epoch", "epochs_run",
    "train_seconds", "time_to_target", "tokens_per_second", "peak_vram_mb",
    "params_total", "params_embedding", "params_encoder_head", "history",
)


def count_parameters(model: nn.Module) -> dict:
    """
    :returns: total, embedding (nn.Embedding / nn.EmbeddingBag tables) and encoder + head parameter counts.
    """
    total = sum(p.numel() for p in model.parameters())
    embedding = sum(
        p.numel()
        for m in model.modules() if isinstance(m, (nn.Embedding, nn.EmbeddingBag))
        for p in m.parameters(recurse=False)
    )
    return {"params_total": total, "params_embedding": embedding, "params_encoder_head": total - embedding}


def tokenizer_report(
    encoder: SequenceEncoder,
    texts: Sequence[str],
    sequences: Sequence[np.ndarray] | None = None,
    fit_seconds: float | None = None,
    embedding_dim: int | None = None,
    truncation_lengths: Sequence[int] = (128, 256, 512),
) -> dict:
    """
    :param texts: texts to measure, e.g. the train partition.
    :param sequences: their untruncated token ids, encoded here if None.
    :param fit_seconds: tokenizer training time, reported as is.
    :param embedding_dim: embedding size, to report the embedding table parameters.
    :returns: vocabulary size, embedding parameters, bytes per token, tokens per document percentiles and share of
        documents truncated at each of truncation_lengths.
    """
    if sequences is None:
        sequences = encoder.encode(texts)
    lengths = np.array([len(s) for s in sequences])
    n_bytes = sum(len(t.encode("utf8")) for t in texts)
    report = {
        "tokenizer": encoder.name,
        "vocab_size": encoder.vocab_size,
        "embedding_params": None if embedding_dim is None else encoder.vocab_size * embedding_dim,
        "bytes_per_token": n_bytes / max(1, lengths.sum()),
        "fit_seconds": fit_seconds,
    }
    for q in (50, 90, 95, 99):
        report[f"tokens_p{q}"] = float(np.percentile(lengths, q)) if len(lengths) else 0.0
    for max_len in truncation_lengths:
        report[f"truncated_at_{max_len}"] = float(np.mean(lengths > max_len)) if len(lengths) else 0.0
    return report


def time_to_target(
    history: Sequence[dict],
    target: float | None,
    lower_is_better: bool = False,
    monitor: str | None = None,
) -> float | None:
    """
    :param lower_is_better: the target is reached from below, e.g. for log_loss.
    :param monitor: trainer monitor metric giving the direction (``log_loss`` is reached with
        ``score <= target``, the other monitors with ``score >= target``); overrides
        lower_is_better when given.
    :returns: training seconds (evaluation excluded) until the validation score first reached target, None if it
        never did.
    """
    if target is None:
        return None
    if isinstance(lower_is_better, str) and monitor is None:
        # A monitor name passed positionally where the direction flag belongs.
        monitor, lower_is_better = lower_is_better, False
    if monitor is not None:
        if monitor not in MONITOR_METRICS:
            raise ValueError(f"monitor must be one of {MONITOR_METRICS}, got {monitor!r}")
        lower_is_better = monitor in LOWER_IS_BETTER
    for entry in history:
        score = entry["score"]
        if score is None:
            continue
        if score <= target if lower_is_better else score >= target:
            return entry["cumulated_train_seconds"]
    return None


def _trainer_device(trainer, trainer_kwargs) -> torch.device:
    """Device the trainer trains on: its explicit device, else CUDA when available, else CPU.

    Mirrors PytorchModelTrainer.train_evaluate so that the memory statistics are read from the
    device the training actually used.
    """
    requested = getattr(trainer, "device", None)
    if requested is None:
        requested = trainer_kwargs.get("device") if trainer_kwargs else None
    if requested is not None:
        return torch.device(requested)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _append_rows(path: str | None, rows: Sequence[dict]) -> None:
    # Appended after every run, so that an interrupted benchmark keeps its finished runs
    if path is None:
        return
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    df = pd.DataFrame(rows).reindex(columns=RESULT_COLUMNS)
    df.to_csv(path, mode="a", header=not os.path.isfile(path), index=False)


def run_torch(
    name: str,
    build: Callable[[], tuple],
    train_ds,
    val_ds,
    test_ds=None,
    seeds: Sequence[int] = (0, 1, 2),
    tokenizer: str | None = None,
    target: float | None = None,
    results_file: str | None = None,
    **trainer_kwargs,
) -> list[dict]:
    """
    Train one model per seed and report the metrics of its best epoch.
    :param build: called after seeding, returns (model, optimizer) or (model, optimizer, lr_scheduler).
    :param val_ds: selects the best epoch, reported when there is no test_ds.
    :param test_ds: reported set, so that the reported score is not the one used for model selection.
    :param target: validation score for time_to_target, in the direction of the trainer monitor
        (a ``monitor="log_loss"`` trainer reaches the target from above).
    :param results_file: csv file the rows are appended to.
    :param trainer_kwargs: PytorchModelTrainer parameters, e.g. batch_size, epochs, model_output_folder.
    :returns: one row per seed.
    """
    rows = []
    # Unique to this call: name and seed alone collide between repeated or concurrent calls
    # sharing an output folder, whose checkpoints would overwrite each other.
    run_id = uuid4().hex
    monitor = trainer_kwargs.get("monitor", "accuracy")
    for run_index, seed in enumerate(seeds):
        set_seed(seed)
        model, optimizer, *scheduler = build()
        trainer = PytorchModelTrainer(
            model, nn.CrossEntropyLoss(), optimizer, lr_scheduler=scheduler[0] if scheduler else None,
            train_ds=train_ds, val_ds=val_ds, test_ds=test_ds,
            checkpoint_file_suffix=f"{run_id}_{run_index}_{name}_seed{seed}", **trainer_kwargs,
        )
        device = _trainer_device(trainer, trainer_kwargs)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        trainer.train_evaluate(seed=seed, check_dl=False)

        metrics = trainer.test_metrics if test_ds is not None else trainer.val_metrics
        train_seconds = sum(e["train_seconds"] for e in trainer.history)
        lengths = getattr(train_ds, "lengths", None)
        tokens_per_second = (
            float(lengths.sum()) * len(trainer.history) / train_seconds if lengths is not None and train_seconds else None
        )
        row = {
            "model": name,
            "tokenizer": tokenizer,
            "seed": seed,
            "accuracy": metrics["accuracy"],
            "f1_macro": metrics["f1_macro"],
            "reported_on": "test" if test_ds is not None else "val",
            "best_epoch": trainer.best_epoch,
            "epochs_run": len(trainer.history),
            "train_seconds": train_seconds,
            "time_to_target": time_to_target(trainer.history, target, monitor=monitor),
            "tokens_per_second": tokens_per_second,
            "peak_vram_mb": torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None,
            **count_parameters(model),
            "history": json.dumps(trainer.history),
        }
        rows.append(row)
        _append_rows(results_file, [row])
        logger.info("Benchmark %s seed %d: accuracy %.4f", name, seed, row["accuracy"])
    return rows


def run_sklearn(
    name: str,
    build: Callable[[int], object],
    X_train,
    y_train,
    X_test,
    y_test,
    seeds: Sequence[int] = (0, 1, 2),
    tokenizer: str | None = None,
    results_file: str | None = None,
) -> list[dict]:
    """
    Fit one estimator per seed, e.g. the NBSVM and fastText baselines.
    :param build: returns an estimator (or pipeline) for a seed.
    :returns: one row per seed.
    """
    rows = []
    for seed in seeds:
        set_seed(seed)
        estimator = build(seed)
        start = time.time()
        estimator.fit(X_train, y_train)
        train_seconds = time.time() - start
        metrics = compute_metrics(np.asarray(y_test), np.asarray(estimator.predict(X_test)))
        row = {
            "model": name,
            "tokenizer": tokenizer,
            "seed": seed,
            "accuracy": metrics["accuracy"],
            "f1_macro": metrics["f1_macro"],
            "reported_on": "test",
            "train_seconds": train_seconds,
        }
        rows.append(row)
        _append_rows(results_file, [row])
        logger.info("Benchmark %s seed %d: accuracy %.4f", name, seed, row["accuracy"])
    return rows


def summarize(rows: Sequence[dict] | pd.DataFrame) -> pd.DataFrame:
    """
    :returns: one line per (model, tokenizer), the number of seeds and the mean and std of SUMMARY_METRICS.
    """
    df = pd.DataFrame(rows)
    df["tokenizer"] = df["tokenizer"].astype(object).fillna("-")
    metrics = [m for m in SUMMARY_METRICS if m in df.columns and df[m].notna().any()]
    grouped = df.groupby(["model", "tokenizer"], sort=False)
    summary = grouped[metrics].agg(["mean", "std"])
    summary.columns = [f"{m}_{stat}" for m, stat in summary.columns]
    summary.insert(0, "seeds", grouped.size())
    return summary.reset_index()
