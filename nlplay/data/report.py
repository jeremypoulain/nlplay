"""
Automatic EDA report for text classification datasets: per-partition class balance, text lengths, duplicates and
conflicting labels, plus the cross-partition checks that matter before training: train vocabulary and
out-of-vocabulary rates of the other partitions, exact-duplicate texts shared with train (leakage), labels absent
from train, and a suggested max_len from the train token lengths. Partition order is train, val, test everywhere.
"""
import logging
import os
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from nlplay.utils.plotting import SERIES_COLORS, percent_axis, plot_axes

logger = logging.getLogger(__name__)

PARTITIONS = ("train", "val", "test")

# Percentiles of the length statistics, beyond mean and extremes
_LENGTH_PERCENTILES = (50, 90, 95, 99)


def _default_tokenizer(text: str) -> list[str]:
    return text.lower().split()


def _length_stats(values: Iterable[int]) -> dict[str, Any]:
    values = np.asarray(list(values), dtype=float)
    if not len(values):
        return {"mean": 0.0, "min": 0, **{f"p{q}": 0.0 for q in _LENGTH_PERCENTILES}, "max": 0}
    return {
        "mean": float(values.mean()),
        "min": int(values.min()),
        **{f"p{q}": float(np.percentile(values, q)) for q in _LENGTH_PERCENTILES},
        "max": int(values.max()),
    }


def _plain_label(value):
    return value.item() if isinstance(value, np.generic) else value


def _is_missing(value) -> bool:
    if value is None:
        return True
    try:
        result = pd.isna(value)
    except (TypeError, ValueError):
        return False
    return bool(result) if np.isscalar(result) else False


def _plain_token(token) -> str:
    if isinstance(token, bytes):
        return token.decode("utf8", errors="replace")
    return token if isinstance(token, str) else str(token)


def _sorted_labels(labels: Iterable) -> list:
    labels = list(dict.fromkeys(labels))
    try:
        return sorted(labels)
    except TypeError:
        return sorted(labels, key=lambda value: (type(value).__name__, str(value)))


def _partition_frame(partition, name: str) -> pd.DataFrame | None:
    if partition is None:
        return None
    if isinstance(partition, pd.DataFrame):
        return partition
    if isinstance(partition, (str, os.PathLike)):
        # Header row, like the DSManager csv files: column positions refer to that header
        return pd.read_csv(partition, header=0, encoding="utf8")
    raise TypeError(f"{name} partition must be a pandas DataFrame, a csv path or None, got {type(partition).__name__}")


def _column(df: pd.DataFrame, col, kind: str, partition: str) -> pd.Series:
    n_columns = len(df.columns)
    if isinstance(col, bool):
        raise ValueError(f"{kind} column of the {partition} partition must be a position or a name, got {col!r}")
    if isinstance(col, (int, np.integer)):
        position = int(col)
        if not -n_columns <= position < n_columns:
            raise ValueError(f"{kind} column position {col} is out of range for the {partition} partition ({n_columns} columns)")
        return df.iloc[:, position]
    if col not in df.columns:
        raise ValueError(
            f"{kind} column {col!r} is not in the {partition} partition (columns: {list(df.columns)!r})"
        )
    return df.iloc[:, list(df.columns).index(col)]


@dataclass
class DatasetReport:
    """
    Numbers of a dataset_report call: per-partition statistics in ``partitions`` (class counts and proportions,
    imbalance ratio, empty/missing texts, token and character length statistics, duplicates and conflicting
    labels, vocabulary, top tokens), the cross-partition numbers (train vocabulary size, out-of-vocabulary rates,
    texts shared with train, labels missing from train) and the train-based ``suggested_max_len``.
    """

    partitions: dict[str, dict[str, Any]] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    class_counts: dict[str, dict[Any, int]] = field(default_factory=dict)
    class_proportions: dict[str, dict[Any, float]] = field(default_factory=dict)
    vocabulary_size: int = 0
    oov_rates: dict[str, float] = field(default_factory=dict)
    leakage: dict[str, dict[str, Any]] = field(default_factory=dict)
    missing_labels_from_train: dict[str, list[Any]] = field(default_factory=dict)
    suggested_max_len: int = 0
    truncated_share: float = 0.0
    top_tokens: dict[str, list[tuple[str, int]]] = field(default_factory=dict)

    def to_frame(self) -> pd.DataFrame:
        """Per-partition summary table: one row per partition given, flat scalar statistics."""
        rows = []
        for name, stats in self.partitions.items():
            row = {
                "partition": name,
                "rows": stats.get("rows", 0),
                "n_classes": stats.get("n_classes", 0),
                "imbalance_ratio": stats.get("imbalance_ratio", 1.0),
                "n_empty_texts": stats.get("n_empty_texts", 0),
                "n_missing_texts": stats.get("n_missing_texts", 0),
                "n_duplicate_texts": stats.get("n_duplicate_texts", 0),
                "n_duplicate_rows": stats.get("n_duplicate_rows", 0),
                "n_conflicting_label_texts": stats.get("n_conflicting_label_texts", 0),
                "vocab_size": stats.get("vocab_size", 0),
                "oov_rate": stats.get("oov_rate", 0.0),
                "oov_type_rate": stats.get("oov_type_rate", 0.0),
                "n_texts_shared_with_train": stats.get("n_texts_shared_with_train", 0),
                "leakage_share_of_texts": stats.get("leakage_share_of_texts", 0.0),
                "n_labels_missing_from_train": len(stats.get("labels_missing_from_train", [])),
            }
            for prefix, key in (("token_length", "token_length"), ("char_length", "char_length")):
                for stat, value in stats.get(key, {}).items():
                    row[f"{prefix}_{stat}"] = value
            rows.append(row)
        if not rows:
            return pd.DataFrame(columns=["partition", "rows"])
        return pd.DataFrame(rows)

    def __str__(self) -> str:
        lines = ["Dataset report:"]
        for name, stats in self.partitions.items():
            lines.append(
                f"  {name}: {stats.get('rows', 0)} rows, {stats.get('n_classes', 0)} classes, "
                f"imbalance {stats.get('imbalance_ratio', 1.0):.2f}, "
                f"mean tokens {stats.get('token_length', {}).get('mean', 0.0):.1f}, vocab {stats.get('vocab_size', 0)}"
            )
        lines.append(
            f"  Train vocabulary: {self.vocabulary_size} tokens; suggested max_len={self.suggested_max_len} "
            f"(truncates {self.truncated_share:.1%} of train texts)"
        )
        if self.oov_rates:
            lines.append("  OOV token rate: " + ", ".join(f"{name}={rate:.1%}" for name, rate in self.oov_rates.items()))
        if self.leakage:
            lines.append(
                "  Texts shared with train (leakage): "
                + ", ".join(f"{name}={info.get('n_texts', 0)}" for name, info in self.leakage.items())
            )
        if self.warnings:
            lines.append("  Warnings:")
            lines.extend(f"    - {warning}" for warning in self.warnings)
        else:
            lines.append("  Warnings: none")
        return "\n".join(lines)

    def log(self) -> None:
        """Log the compact summary of __str__ through the module logger, one line per record."""
        for line in str(self).splitlines():
            logger.info("%s", line)


def _plot_token_lengths(plot_path, token_lengths: dict[str, list[int]]) -> None:
    present = {name: np.asarray(lengths, dtype=float) for name, lengths in token_lengths.items() if len(lengths)}
    # A few very long documents would squash the distribution into the left edge: the axis stops at the 99th
    # percentile of all lengths, and the legend gives each partition's median and 95th percentile
    every = np.concatenate(list(present.values())) if present else np.zeros(1)
    limit = max(float(np.percentile(every, 99)), 1.0)
    cut = bool(every.max() > limit)
    bins = np.linspace(0, limit, int(min(50, max(10, limit))) + 1)
    path = Path(plot_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # plot_axes draws on a pyplot-free Figure: no backend switch, no global state
    with plot_axes(output_path=path) as ax:
        for i, (name, lengths) in enumerate(present.items()):
            color = SERIES_COLORS[i % len(SERIES_COLORS)]
            # Shares, not counts: partitions of different sizes stay comparable
            share, edges = np.histogram(lengths, bins=bins)
            share = share / len(lengths)
            label = f"{name}  median {np.median(lengths):,.0f} · p95 {np.percentile(lengths, 95):,.0f}"
            ax.stairs(share, edges, color=color, linewidth=1.5, label=label)
            if i == 0:
                ax.stairs(share, edges, color=color, alpha=0.10, fill=True)
        ax.set_xlim(0, limit)
        ax.set_ylim(bottom=0)
        percent_axis(ax.yaxis)
        ax.set_xlabel(f"Tokens per document (axis cut at the 99th percentile, {limit:,.0f})" if cut
                      else "Tokens per document")
        ax.set_ylabel("Documents")
        ax.set_title("Token length per partition")
        if present:
            ax.legend(loc="upper right")
    logger.info("Dataset report token length histogram saved to %s", plot_path)


def dataset_report(
    train,
    val=None,
    test=None,
    *,
    text_col=0,
    label_col=1,
    tokenizer: Callable[[str], Iterable[str]] | None = None,
    top_k: int | None = 10,
    plot_path: str | os.PathLike | None = None,
) -> DatasetReport:
    """
    EDA report of a text classification dataset, in train, val, test order.

    :param train: pandas DataFrame or csv path (header row, like the DSManager files). Unpack a
        nlplay.data.Partitions into this function: dataset_report(*DSManager("IMDB").get_partition_paths()).
    :param val: validation partition, same forms as train, None when not given.
    :param test: test partition, same forms as train, None when not given.
    :param text_col: text column position or name, in every partition.
    :param label_col: label column position or name, in every partition.
    :param tokenizer: callable text -> tokens, a whitespace split after lowercasing by default.
    :param top_k: number of most frequent tokens kept per partition (ties broken by token, for determinism),
        None for all of them.
    :param plot_path: when given, save a histogram of the token lengths per partition there (png, pdf, svg... from its extension).
    :returns: a DatasetReport. Empty or missing texts (after stripping) count for neither duplicates, conflicting
        labels nor leakage: an empty string shared by two partitions is not duplicated content.
    """
    if train is None:
        raise ValueError("train partition is required")
    if isinstance(top_k, bool) or (top_k is not None and (not isinstance(top_k, (int, np.integer)) or top_k < 0)):
        raise ValueError(f"top_k must be a non-negative integer or None, got {top_k!r}")
    tokenize = tokenizer if tokenizer is not None else _default_tokenizer

    frames = {}
    for name, partition in (("train", train), ("val", val), ("test", test)):
        frame = _partition_frame(partition, name)
        if frame is not None:
            frames[name] = frame

    partitions: dict[str, dict[str, Any]] = {}
    token_lengths_by_partition: dict[str, list[int]] = {}
    text_sets: dict[str, set[str]] = {}
    text_counters: dict[str, Counter] = {}
    token_counters: dict[str, Counter] = {}
    for name, df in frames.items():
        texts = _column(df, text_col, "text", name).tolist()
        labels = [_plain_label(value) for value in _column(df, label_col, "label", name).tolist()]

        label_counts: Counter = Counter()
        n_missing_labels = 0
        for label in labels:
            if _is_missing(label):
                n_missing_labels += 1
            else:
                label_counts[label] += 1
        ordered_labels = _sorted_labels(label_counts)
        class_counts = {label: int(label_counts[label]) for label in ordered_labels}
        n_rows = len(df)
        class_proportions = {
            label: (count / n_rows if n_rows else 0.0) for label, count in class_counts.items()
        }
        imbalance_ratio = (
            max(class_counts.values()) / min(class_counts.values()) if len(class_counts) > 1 else 1.0
        )

        n_empty = n_missing = 0
        token_lengths: list[int] = []
        char_lengths: list[int] = []
        token_counter: Counter = Counter()
        text_counter: Counter = Counter()
        first_label_by_text: dict[str, Any] = {}
        conflicting_texts: set[str] = set()
        for text_value, label in zip(texts, labels, strict=True):
            missing = _is_missing(text_value)
            text = "" if missing else str(text_value)
            if missing:
                n_missing += 1
            elif not text.strip():
                n_empty += 1
            raw_tokens = tokenize(text)
            if raw_tokens is None:
                tokens: list[str] = []
            elif isinstance(raw_tokens, str):
                tokens = [raw_tokens] if raw_tokens else []
            else:
                tokens = [_plain_token(token) for token in raw_tokens]
            token_counter.update(tokens)
            token_lengths.append(len(tokens))
            char_lengths.append(len(text))
            if not missing and text.strip():
                text_counter[text] += 1
                if not _is_missing(label):
                    if text in first_label_by_text:
                        if first_label_by_text[text] != label:
                            conflicting_texts.add(text)
                    else:
                        first_label_by_text[text] = label

        n_duplicate_texts = sum(1 for count in text_counter.values() if count > 1)
        top_tokens = sorted(token_counter.items(), key=lambda item: (-item[1], item[0]))[:top_k]
        partitions[name] = {
            "rows": n_rows,
            "n_classes": len(class_counts),
            "labels": ordered_labels,
            "class_counts": class_counts,
            "class_proportions": class_proportions,
            "imbalance_ratio": float(imbalance_ratio),
            "n_missing_labels": n_missing_labels,
            "n_empty_texts": n_empty,
            "n_missing_texts": n_missing,
            "n_empty_or_missing_texts": n_empty + n_missing,
            "token_length": _length_stats(token_lengths),
            "char_length": _length_stats(char_lengths),
            "n_tokens": int(sum(token_counter.values())),
            "vocab_size": len(token_counter),
            "top_tokens": [(token, int(count)) for token, count in top_tokens],
            "n_duplicate_texts": n_duplicate_texts,
            "n_duplicate_rows": int(sum(count - 1 for count in text_counter.values() if count > 1)),
            "n_conflicting_label_texts": len(conflicting_texts),
        }
        token_lengths_by_partition[name] = token_lengths
        text_sets[name] = set(text_counter)
        text_counters[name] = text_counter
        token_counters[name] = token_counter

    train_vocab = set(token_counters["train"])
    vocabulary_size = len(train_vocab)
    train_labels = set(partitions["train"]["class_counts"])
    train_texts = text_sets["train"]

    oov_rates: dict[str, float] = {}
    leakage: dict[str, dict[str, Any]] = {}
    missing_labels_from_train: dict[str, list[Any]] = {}
    for name in PARTITIONS:
        if name not in partitions:
            continue
        stats = partitions[name]
        counter = token_counters[name]
        n_tokens = sum(counter.values())
        n_oov_tokens = sum(count for token, count in counter.items() if token not in train_vocab)
        oov_rate = n_oov_tokens / n_tokens if n_tokens else 0.0
        n_oov_types = sum(1 for token in counter if token not in train_vocab)
        oov_type_rate = n_oov_types / len(counter) if counter else 0.0
        stats["oov_rate"] = float(oov_rate)
        stats["oov_type_rate"] = float(oov_type_rate)
        if name != "train":
            oov_rates[name] = float(oov_rate)

        if name == "train":
            shared_texts: set[str] = set()
            shared_rows = 0
        else:
            shared_texts = text_sets[name] & train_texts
            shared_rows = sum(text_counters[name][text] for text in shared_texts)
            n_nonempty_rows = stats["rows"] - stats["n_empty_or_missing_texts"]
            leakage[name] = {
                "n_texts": len(shared_texts),
                "n_rows": int(shared_rows),
                "share_of_texts": len(shared_texts) / len(text_sets[name]) if text_sets[name] else 0.0,
                "share_of_rows": shared_rows / n_nonempty_rows if n_nonempty_rows else 0.0,
            }
        stats["n_texts_shared_with_train"] = len(shared_texts)
        stats["leakage_share_of_texts"] = leakage[name]["share_of_texts"] if name != "train" else 0.0
        stats["leakage_share_of_rows"] = leakage[name]["share_of_rows"] if name != "train" else 0.0

        missing_labels = [] if name == "train" else _sorted_labels(
            label for label in partitions[name]["labels"] if label not in train_labels
        )
        stats["labels_missing_from_train"] = missing_labels
        stats["n_labels_missing_from_train"] = len(missing_labels)
        if name != "train":
            missing_labels_from_train[name] = missing_labels

    train_lengths = np.asarray(token_lengths_by_partition["train"], dtype=float)
    if len(train_lengths):
        suggested_max_len = int(np.percentile(train_lengths, 95))
        truncated_share = float(np.mean(train_lengths > suggested_max_len))
    else:
        suggested_max_len, truncated_share = 0, 0.0

    warnings: list[str] = []
    for name, stats in partitions.items():
        if stats["n_empty_or_missing_texts"]:
            warnings.append(
                f"{name} partition has {stats['n_empty_or_missing_texts']} empty or missing text(s) "
                f"({stats['n_empty_texts']} empty, {stats['n_missing_texts']} missing)"
            )
        if stats["n_conflicting_label_texts"]:
            warnings.append(
                f"{name} partition has {stats['n_conflicting_label_texts']} text(s) with conflicting labels"
            )
        if stats["imbalance_ratio"] > 10:
            warnings.append(
                f"{name} partition is severely imbalanced: imbalance ratio {stats['imbalance_ratio']:.1f} (> 10)"
            )
    for name in ("val", "test"):
        if name not in partitions:
            continue
        if leakage[name]["n_texts"]:
            warnings.append(
                f"Data leakage: {leakage[name]['n_texts']} text(s) shared between train and {name} partitions"
            )
        if missing_labels_from_train.get(name):
            labels_text = ", ".join(str(label) for label in missing_labels_from_train[name])
            warnings.append(f"{name} partition has label(s) missing from train: {labels_text}")

    if plot_path is not None:
        _plot_token_lengths(plot_path, token_lengths_by_partition)

    return DatasetReport(
        partitions=partitions,
        warnings=warnings,
        class_counts={name: stats["class_counts"] for name, stats in partitions.items()},
        class_proportions={name: stats["class_proportions"] for name, stats in partitions.items()},
        vocabulary_size=vocabulary_size,
        oov_rates=oov_rates,
        leakage=leakage,
        missing_labels_from_train=missing_labels_from_train,
        suggested_max_len=suggested_max_len,
        truncated_share=truncated_share,
        top_tokens={name: stats["top_tokens"] for name, stats in partitions.items()},
    )
