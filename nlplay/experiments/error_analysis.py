"""
Error analysis on top of a prediction table: confusion pairs, accuracy by token length and truncation impact,
cleanlab label-quality scoring, and interactive exploration of errors with Embedding Atlas.

IMPORTANT: the cleanlab diagnostics assume OUT-OF-FOLD probabilities, e.g. ``CrossValidationResult.oof_proba``
from ``nlplay.experiments.cross_validate_torch``. In-sample probabilities are overfitted to the given labels, so
cleanlab would mostly confirm them and planted label errors would stay invisible. ``label_issues`` and
``overlapping_classes`` warn when the table has no ``fold`` column to vouch for their provenance.
"""
import logging
import re
import tempfile
import warnings
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from nlplay.features.sequence_encoders import UNK_TOKEN, SequenceEncoder

logger = logging.getLogger(__name__)

# Tolerance on probability rows: float32 softmax rows can be off by about 1e-7, anything larger is not a
# probability distribution a model plausibly produced
_PROBA_ATOL = 1e-6


def _cleanlab():
    # cleanlab is optional (the nlplay-ml[explore] extra): importing this module must not require it, only the
    # cleanlab diagnostics do (see nlplay.experiments.tuning._optuna, same pattern).
    try:
        import cleanlab
    except ImportError as error:
        raise ImportError(
            'nlplay.experiments.error_analysis requires cleanlab: pip install "nlplay-ml[explore]"'
        ) from error
    return cleanlab


def _embedding_atlas():
    # embedding-atlas is optional (the nlplay-ml[explore] extra, Python >= 3.11): same lazy pattern as _cleanlab.
    try:
        import embedding_atlas
    except ImportError as error:
        raise ImportError(
            'nlplay.experiments.error_analysis requires embedding-atlas: pip install "nlplay-ml[explore]"'
        ) from error
    return embedding_atlas


def _embedding_atlas_cli():
    try:
        import embedding_atlas.cli as cli
    except ImportError as error:
        raise ImportError(
            'nlplay.experiments.error_analysis requires embedding-atlas: pip install "nlplay-ml[explore]"'
        ) from error
    return cli


def _embedding_atlas_widget():
    try:
        import embedding_atlas.widget as widget
    except ImportError as error:
        raise ImportError(
            'The Embedding Atlas notebook widget requires anywidget and embedding-atlas: pip install "nlplay-ml[explore]"'
        ) from error
    return widget


def _embedding_atlas_projection():
    try:
        import embedding_atlas.projection as projection
    except ImportError as error:
        raise ImportError(
            'nlplay.experiments.error_analysis requires embedding-atlas: pip install "nlplay-ml[explore]"'
        ) from error
    return projection


def _sequence_items(name: str, values) -> list:
    if isinstance(values, (str, bytes)):
        raise ValueError(f"{name} must be a sequence of values, not a single string")
    try:
        return list(values)
    except TypeError as error:
        raise ValueError(f"{name} must be a sequence of values") from error


def _int_vector(name: str, values, n_items: int, *, minimum: int | None = None) -> np.ndarray:
    values = _sequence_items(name, values)
    if len(values) != n_items:
        raise ValueError(f"{name} has {len(values)} entries but there are {n_items} examples")
    array = np.asarray(values)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {array.shape}")
    if array.dtype == bool:
        raise ValueError(f"{name} must contain integers, not booleans")
    if array.dtype.kind == "f":
        if not np.isfinite(array).all() or not np.equal(array, np.round(array)).all():
            raise ValueError(f"{name} must contain integers")
        array = array.astype(np.int64)
    elif array.dtype.kind not in "iu":
        raise ValueError(f"{name} must contain integers")
    array = array.astype(np.int64, copy=False)
    if minimum is not None and len(array) and array.min() < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return array


def _validate_proba(proba, n_items: int) -> np.ndarray:
    """Probability matrix of shape (n_items, n_classes), rows summing to 1."""
    array = np.asarray(proba)
    if array.ndim != 2:
        raise ValueError(f"proba must be two-dimensional (n_items, n_classes), got shape {array.shape}")
    if array.shape[0] != n_items:
        raise ValueError(f"proba has {array.shape[0]} rows but there are {n_items} examples")
    if array.shape[1] < 2:
        raise ValueError(f"proba must have at least 2 columns (classes), got {array.shape[1]}")
    if array.dtype.kind == "b" or array.dtype.kind not in "fiu":
        raise ValueError("proba must contain numeric probabilities")
    if array.dtype.kind in "iu":
        array = array.astype(float)
    if not np.isfinite(array).all():
        raise ValueError("proba must contain only finite values")
    if len(array) and (array.min() < -1e-9 or array.max() > 1 + 1e-9):
        raise ValueError("proba values must lie in [0, 1]")
    array = np.clip(array, 0.0, 1.0)
    row_sums = array.sum(axis=1)
    if len(row_sums) and not np.allclose(row_sums, 1.0, atol=_PROBA_ATOL, rtol=0):
        worst = int(np.argmax(np.abs(row_sums - 1.0)))
        raise ValueError(
            f"proba rows must sum to 1 within {_PROBA_ATOL:g} (row {worst} sums to {row_sums[worst]:.6f})"
        )
    return array


def _embedding_rows(embeddings, n_items: int) -> list | None:
    if embeddings is None:
        return None
    if isinstance(embeddings, np.ndarray):
        if embeddings.ndim != 2:
            raise ValueError(f"embeddings array must be two-dimensional (n_items, dim), got shape {embeddings.shape}")
        if embeddings.shape[0] != n_items:
            raise ValueError(f"embeddings has {embeddings.shape[0]} rows but there are {n_items} examples")
        items = list(embeddings)
    else:
        items = _sequence_items("embeddings", embeddings)
        if len(items) != n_items:
            raise ValueError(f"embeddings has {len(items)} entries but there are {n_items} examples")
    rows = []
    for index, item in enumerate(items):
        if item is None:
            rows.append(None)
            continue
        try:
            vector = np.asarray(item, dtype=float)
        except (TypeError, ValueError) as error:
            raise ValueError(f"embedding {index} is not a numeric vector") from error
        if vector.ndim != 1:
            raise ValueError(f"embedding {index} must be one-dimensional, got shape {vector.shape}")
        if not np.isfinite(vector).all():
            raise ValueError(f"embedding {index} contains non-finite values")
        rows.append(vector.tolist())
    return rows


def sequence_stats(encoder: SequenceEncoder, texts: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """
    Token lengths and unknown-token counts of texts under a fitted nlplay encoder.

    :param encoder: a fitted SequenceEncoder, e.g. WordEncoder (unknown words map to its ``unk_idx``) or
        ByteBPEEncoder (byte level, no unknown tokens ever: the counts are zero).
    :param texts: the texts, encoded once with encoder.encode, untruncated and unpadded.
    :returns: (lengths, n_unknown) integer arrays, one entry per text.
    """
    if encoder is None:
        raise ValueError("encoder is required")
    texts = _sequence_items("texts", texts)
    sequences = encoder.encode(texts)
    if len(sequences) != len(texts):
        raise ValueError(f"the encoder returned {len(sequences)} sequences for {len(texts)} texts")
    lengths = np.array([len(sequence) for sequence in sequences], dtype=np.int64)
    unk_idx = getattr(encoder, "unk_idx", None)
    if unk_idx is None:
        vocab = getattr(encoder, "vocab", None)
        if isinstance(vocab, dict):
            unk_idx = vocab.get(UNK_TOKEN)
    if unk_idx is None:
        n_unknown = np.zeros(len(texts), dtype=np.int64)
    else:
        n_unknown = np.array(
            [int(np.sum(np.asarray(sequence) == unk_idx)) for sequence in sequences], dtype=np.int64
        )
    return lengths, n_unknown


def prediction_table(
    texts,
    labels,
    proba,
    *,
    class_names=None,
    lengths=None,
    max_len=None,
    truncating: str = "post",
    n_unknown=None,
    fold_of=None,
    embeddings=None,
) -> pd.DataFrame:
    """
    One row per example with everything error analysis needs: the prediction, its confidence and margin, the
    per-example loss, and (when the inputs are given) token lengths, truncation against ``max_len``,
    unknown-token counts, the fold that produced the prediction and one embedding vector.

    Columns whose inputs are missing are left out: ``label_name``/``pred_name`` without ``class_names``,
    ``n_tokens`` without ``lengths``, ``truncated``/``tokens_lost`` without both ``lengths`` and ``max_len``,
    ``n_unknown`` without ``n_unknown``, ``unknown_rate`` without both counts, ``fold`` without ``fold_of``
    and ``embedding`` without ``embeddings``. The full ``proba`` row is kept as a list column so that the
    cleanlab diagnostics can score the table directly.

    :param texts: one text per example.
    :param labels: class index of every example, in ``[0, n_classes)``.
    :param proba: class probabilities of shape (n_items, n_classes); rows must sum to 1.
    :param class_names: name of every class, in proba column order.
    :param lengths: token count of every text before truncation, e.g. from sequence_stats.
    :param max_len: truncation length the model was trained or evaluated with; ``truncated`` counts the texts
        longer than it and ``tokens_lost`` the tokens beyond it, on either side.
    :param truncating: "post" (the beginning is kept, the end is lost) or "pre" (the end is kept, as in
        SequenceDataset), the side that was truncated at ``max_len``. It does not change the counts, only
        which tokens were lost, so it is recorded for the interpretation of truncation_impact.
    :param n_unknown: unknown-token count of every text, e.g. from sequence_stats.
    :param fold_of: fold index that produced each prediction, e.g. CrossValidationResult.fold_of. Its
        presence marks the probabilities as out-of-fold for the cleanlab diagnostics.
    :param embeddings: one vector per example, a 2d array or a sequence of vectors, e.g. the pooled
        representation of the model on the text, for Embedding Atlas exploration.
    """
    texts = _sequence_items("texts", texts)
    n_items = len(texts)
    proba = _validate_proba(proba, n_items)
    n_classes = proba.shape[1]
    labels = _int_vector("labels", labels, n_items, minimum=0)
    if len(labels) and labels.max() >= n_classes:
        raise ValueError(f"labels must be class indices in [0, {n_classes}), got {labels.max()}")

    if class_names is not None:
        class_names = _sequence_items("class_names", class_names)
        if len(class_names) != n_classes:
            entries = "entry" if len(class_names) == 1 else "entries"
            raise ValueError(f"class_names has {len(class_names)} {entries} but proba has {n_classes} columns")

    if truncating not in ("pre", "post"):
        raise ValueError(f'truncating must be "pre" or "post", got {truncating!r}')
    if max_len is not None:
        if isinstance(max_len, bool) or not isinstance(max_len, (int, np.integer)) or max_len < 0:
            raise ValueError(f"max_len must be a non-negative integer or None, got {max_len!r}")
        max_len = int(max_len)

    lengths_array = None if lengths is None else _int_vector("lengths", lengths, n_items, minimum=0)
    n_unknown_array = None if n_unknown is None else _int_vector("n_unknown", n_unknown, n_items, minimum=0)
    if lengths_array is not None and n_unknown_array is not None and (n_unknown_array > lengths_array).any():
        raise ValueError("n_unknown cannot exceed lengths")
    fold_array = None if fold_of is None else _int_vector("fold_of", fold_of, n_items)

    pred = proba.argmax(axis=1)
    rows = np.arange(n_items)
    confidence = proba[rows, pred]
    rest = proba.copy()
    if n_items:
        rest[rows, pred] = -np.inf
    second_pred = rest.argmax(axis=1)
    second_proba = rest[rows, second_pred] if n_items else np.array([])
    # sklearn log_loss clips to [eps, 1 - eps] with eps the machine precision of the proba dtype
    eps = np.finfo(proba.dtype).eps if proba.dtype.kind == "f" else np.finfo(float).eps
    loss = -np.log(np.clip(proba[rows, labels], eps, 1.0 - eps)) if n_items else np.array([])

    table = {
        "text": texts,
        "label": labels,
        "pred": pred.astype(np.int64, copy=False),
    }
    if class_names is not None:
        table["label_name"] = [class_names[label] for label in labels]
        table["pred_name"] = [class_names[p] for p in pred]
    table.update({
        "correct": pred == labels,
        "confidence": confidence,
        "second_pred": second_pred.astype(np.int64, copy=False),
        "margin": confidence - second_proba,
        "loss": loss,
        "proba": proba.tolist(),
    })
    if lengths_array is not None:
        table["n_tokens"] = lengths_array
        if max_len is not None:
            table["truncated"] = lengths_array > max_len
            table["tokens_lost"] = np.maximum(lengths_array - max_len, 0)
    if n_unknown_array is not None:
        table["n_unknown"] = n_unknown_array
        if lengths_array is not None:
            table["unknown_rate"] = np.divide(
                n_unknown_array, lengths_array, out=np.zeros(n_items, dtype=float), where=lengths_array > 0
            )
    if fold_array is not None:
        table["fold"] = fold_array
    embedding_rows = _embedding_rows(embeddings, n_items)
    if embedding_rows is not None:
        table["embedding"] = embedding_rows
    return pd.DataFrame(table)


def prediction_table_from_cv(result, texts, labels=None, encoder=None, **kwargs) -> pd.DataFrame:
    """
    prediction_table of a CrossValidationResult: out-of-fold probabilities and fold indices straight from the
    result, which is exactly the provenance the cleanlab diagnostics want.

    :param result: a CrossValidationResult (anything with ``oof_proba`` and ``fold_of``).
    :param texts: the texts in dataset order.
    :param labels: class index of every text; falls back to ``result.labels`` when the result carries them.
    :param encoder: a fitted encoder; fills ``lengths``/``n_unknown`` from sequence_stats unless the caller
        passes them explicitly.
    :param kwargs: prediction_table arguments, e.g. class_names, max_len, truncating, embeddings. ``fold_of``
        defaults to the result's fold of every item.
    """
    proba = getattr(result, "oof_proba", None)
    if proba is None:
        raise ValueError("result must provide oof_proba, e.g. a CrossValidationResult of cross_validate_torch")
    if labels is None:
        labels = getattr(result, "labels", None)
    if labels is None:
        raise ValueError("labels are required: pass them or use a result that carries its labels")
    fold_of = kwargs.pop("fold_of", getattr(result, "fold_of", None))
    if encoder is not None:
        stats_lengths, stats_unknown = sequence_stats(encoder, texts)
        kwargs.setdefault("lengths", stats_lengths)
        kwargs.setdefault("n_unknown", stats_unknown)
    return prediction_table(texts, labels, proba, fold_of=fold_of, **kwargs)


def _require_table(table, columns: Sequence[str], function: str) -> None:
    if not isinstance(table, pd.DataFrame):
        raise TypeError(f"{function} expects a pandas DataFrame, got {type(table).__name__}")
    missing = [column for column in columns if column not in table.columns]
    if missing:
        raise ValueError(
            f"table is missing column(s) {missing} for {function}; build it with prediction_table, "
            "which provides text, label, pred, correct, confidence, margin, loss and proba"
        )


def _sorted_classes(values) -> list:
    classes = list(dict.fromkeys(values))
    try:
        return sorted(classes)
    except TypeError:
        return sorted(classes, key=lambda value: (type(value).__name__, str(value)))


def confused_pairs(table: pd.DataFrame, top_k: int | None = 10, normalize: bool = True) -> pd.DataFrame:
    """
    Unordered class pairs ranked by confusion: for every pair (a, b) with errors in at least one direction, the
    counts a->b and b->a, their total, and (with normalize=True) each count divided by the support of its true
    class. Ties are broken by the class pair, deterministically. ``class_a_name``/``class_b_name`` columns are
    added when the table carries label names.

    :param table: a prediction table (label and pred columns).
    :param top_k: keep the top_k pairs by total confusion, None for all of them.
    :param normalize: add the per-direction rates a_to_b_rate / b_to_a_rate.
    """
    _require_table(table, ("label", "pred"), "confused_pairs")
    if isinstance(top_k, bool) or (top_k is not None and (not isinstance(top_k, (int, np.integer)) or top_k < 0)):
        raise ValueError(f"top_k must be a non-negative integer or None, got {top_k!r}")
    labels = table["label"].tolist()
    preds = table["pred"].tolist()
    classes = _sorted_classes(set(labels) | set(preds))
    has_names = "label_name" in table.columns or "pred_name" in table.columns
    names = {}
    if "label_name" in table.columns:
        names.update(dict(zip(labels, table["label_name"].tolist(), strict=True)))
    if "pred_name" in table.columns:
        for klass, name in zip(preds, table["pred_name"].tolist(), strict=True):
            names.setdefault(klass, name)
    supports = Counter(labels)
    pair_counts = Counter(zip(labels, preds, strict=True))

    rows = []
    for i, class_a in enumerate(classes):
        for class_b in classes[i + 1:]:
            a_to_b = pair_counts.get((class_a, class_b), 0)
            b_to_a = pair_counts.get((class_b, class_a), 0)
            if not a_to_b and not b_to_a:
                continue
            row = {
                "class_a": class_a,
                "class_b": class_b,
                "a_to_b": a_to_b,
                "b_to_a": b_to_a,
                "total": a_to_b + b_to_a,
            }
            if has_names:
                row["class_a_name"] = names.get(class_a, class_a)
                row["class_b_name"] = names.get(class_b, class_b)
            if normalize:
                row["a_to_b_rate"] = a_to_b / supports.get(class_a, 0) if supports.get(class_a, 0) else 0.0
                row["b_to_a_rate"] = b_to_a / supports.get(class_b, 0) if supports.get(class_b, 0) else 0.0
            rows.append(row)
    columns = ["class_a", "class_b", "a_to_b", "b_to_a", "total"]
    if has_names:
        columns += ["class_a_name", "class_b_name"]
    if normalize:
        columns += ["a_to_b_rate", "b_to_a_rate"]
    result = pd.DataFrame(rows, columns=columns)
    if len(result):
        result = result.sort_values(
            ["total", "class_a", "class_b"], ascending=[False, True, True], kind="stable"
        ).head(top_k)
    return result.reset_index(drop=True)


def _correct_values(table: pd.DataFrame) -> np.ndarray:
    return table["correct"].astype(bool).to_numpy()


def _loss_values(table: pd.DataFrame) -> np.ndarray:
    if "loss" not in table.columns:
        return np.full(len(table), np.nan)
    return pd.to_numeric(table["loss"], errors="coerce").to_numpy(dtype=float)


def accuracy_by_length(table: pd.DataFrame, bins: int = 10) -> pd.DataFrame:
    """
    Accuracy, count and mean loss per token-length quantile bin of the table's ``n_tokens``.

    The truncated/not-truncated comparison is separate: truncation_impact, because length and truncation are
    confounded (truncated texts are the long ones) and a flat table of both would invite reading one as the
    other. Together they show whether errors concentrate on long texts, on texts the max_len cut, or both.

    :param table: a prediction table with n_tokens and correct columns (loss optional, NaN when absent).
    :param bins: number of quantile bins; fewer are returned when lengths repeat.
    """
    _require_table(table, ("n_tokens", "correct"), "accuracy_by_length")
    if isinstance(bins, bool) or not isinstance(bins, (int, np.integer)) or bins < 1:
        raise ValueError(f"bins must be a positive integer, got {bins!r}")
    columns = ["bin", "count", "accuracy", "mean_loss", "n_tokens_min", "n_tokens_max", "lower", "upper"]
    if not len(table):
        return pd.DataFrame(columns=columns)
    try:
        lengths = pd.to_numeric(table["n_tokens"]).to_numpy(dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError("n_tokens must be numeric token counts") from error
    if not np.isfinite(lengths).all() or (lengths < 0).any():
        raise ValueError("n_tokens must be finite and >= 0")
    correct = _correct_values(table)
    losses = _loss_values(table)

    edges = np.unique(np.quantile(lengths, np.linspace(0.0, 1.0, int(bins) + 1)))
    if len(edges) < 2:
        codes = np.zeros(len(lengths), dtype=int)
        lowers = uppers = np.full(len(lengths), edges[0] if len(edges) else 0.0)
    else:
        codes = pd.cut(lengths, bins=edges, include_lowest=True, labels=False)
        codes = np.asarray(codes, dtype=int)
        lowers = edges[np.minimum(codes, len(edges) - 2)]
        uppers = edges[np.minimum(codes + 1, len(edges) - 1)]

    rows = []
    for code in sorted(set(codes.tolist())):
        mask = codes == code
        rows.append({
            "bin": int(code),
            "count": int(mask.sum()),
            "accuracy": float(correct[mask].mean()),
            "mean_loss": float(np.nanmean(losses[mask])) if not np.isnan(losses[mask]).all() else np.nan,
            "n_tokens_min": float(lengths[mask].min()),
            "n_tokens_max": float(lengths[mask].max()),
            "lower": float(lowers[mask][0]),
            "upper": float(uppers[mask][0]),
        })
    return pd.DataFrame(rows, columns=columns)


def truncation_impact(table: pd.DataFrame) -> pd.DataFrame:
    """
    Accuracy and mean loss of the truncated vs not-truncated examples of a prediction table, one row per group
    present. Truncated texts are longer by construction, so read this with accuracy_by_length: a drop confined
    to truncated texts suggests raising max_len (or checking the truncating side: "pre" keeps the end of the
    text), a drop spread over long texts suggests length itself is the difficulty.

    :param table: a prediction table with truncated and correct columns (loss, n_tokens and tokens_lost
        optional, summarised when present).
    """
    _require_table(table, ("truncated", "correct"), "truncation_impact")
    columns = ["truncated", "count", "accuracy", "mean_loss"]
    if "n_tokens" in table.columns:
        columns.append("mean_n_tokens")
    if "tokens_lost" in table.columns:
        columns.append("mean_tokens_lost")
    if not len(table):
        return pd.DataFrame(columns=columns)
    truncated = table["truncated"].astype(bool).to_numpy()
    correct = _correct_values(table)
    losses = _loss_values(table)
    rows = []
    for value in (False, True):
        mask = truncated == value
        if not mask.any():
            continue
        row = {
            "truncated": bool(value),
            "count": int(mask.sum()),
            "accuracy": float(correct[mask].mean()),
            "mean_loss": float(np.nanmean(losses[mask])) if not np.isnan(losses[mask]).all() else np.nan,
        }
        if "n_tokens" in table.columns:
            row["mean_n_tokens"] = float(pd.to_numeric(table["n_tokens"]).to_numpy(dtype=float)[mask].mean())
        if "tokens_lost" in table.columns:
            row["mean_tokens_lost"] = float(pd.to_numeric(table["tokens_lost"]).to_numpy(dtype=float)[mask].mean())
        rows.append(row)
    return pd.DataFrame(rows, columns=columns)


def _warn_if_no_fold(table: pd.DataFrame) -> None:
    if "fold" not in table.columns:
        warnings.warn(
            "This table has no 'fold' column: cleanlab diagnostics need out-of-fold probabilities "
            "(OUT-OF-FOLD, e.g. CrossValidationResult.oof_proba from cross_validate_torch), not in-sample ones, "
            "or the labels will mostly confirm themselves and label errors will stay invisible.",
            UserWarning, stacklevel=3,
        )


def _proba_from_table(table: pd.DataFrame, proba, function: str) -> tuple[np.ndarray, np.ndarray]:
    """Validated (labels, proba) of a table, from the proba argument or the table's proba/proba_* columns."""
    _require_table(table, ("label",), function)
    if proba is None:
        if "proba" in table.columns:
            proba = table["proba"].tolist()
        else:
            proba_columns = [
                column for column in table.columns if re.fullmatch(r"proba_\d+", str(column))
            ]
            proba_columns.sort(key=lambda column: int(str(column).rsplit("_", 1)[1]))
            if not proba_columns:
                raise ValueError(
                    "the table carries no probabilities: pass proba=... with out-of-fold probabilities "
                    "(e.g. CrossValidationResult.oof_proba), or build the table with prediction_table, "
                    "which keeps a proba column"
                )
            proba = table[proba_columns].to_numpy()
    proba = _validate_proba(proba, len(table))
    labels = _int_vector("label", table["label"].tolist(), len(table), minimum=0)
    if len(labels) and labels.max() >= proba.shape[1]:
        raise ValueError(f"label must be a class index in [0, {proba.shape[1]}), got {labels.max()}")
    return labels, proba


def label_issues(
    table: pd.DataFrame,
    proba=None,
    *,
    method: str = "self_confidence",
    filter_by: str = "prune_by_noise_rate",
    frac_noise: float = 1.0,
    adjust_pred_probs: bool = False,
) -> pd.DataFrame:
    """
    Cleanlab label-quality score and label-issue flag per example, added as ``label_quality`` and
    ``label_issue`` columns to a copy of the table. Lower quality means more likely mislabeled.

    IMPORTANT: the probabilities must be OUT-OF-FOLD (CrossValidationResult.oof_proba from
    cross_validate_torch), not in-sample. In-sample probabilities have memorized the given labels, so
    cleanlab scores them as clean almost by construction. A warning is issued when the table has no
    ``fold`` column to document the provenance of its probabilities.

    :param table: a prediction table (label column; proba column or proba_* columns).
    :param proba: class probabilities of shape (n_items, n_classes), overriding the table's own.
    :param method: cleanlab.rank.get_label_quality_scores method ("self_confidence", "normalized_margin"
        or "confidence_weighted_entropy").
    :param filter_by: cleanlab.filter.find_label_issues strategy flagging ``label_issue``.
    :param frac_noise: share of the estimated label issues to flag, in [0, 1].
    :param adjust_pred_probs: cleanlab's confident-threshold adjustment of the probabilities for imbalance.
    """
    cleanlab = _cleanlab()
    if isinstance(frac_noise, bool) or not isinstance(frac_noise, (int, float, np.floating)) or not 0 <= frac_noise <= 1:
        raise ValueError(f"frac_noise must be in [0, 1], got {frac_noise!r}")
    _warn_if_no_fold(table)
    labels, proba = _proba_from_table(table, proba, "label_issues")
    quality = cleanlab.rank.get_label_quality_scores(
        labels, proba, method=method, adjust_pred_probs=adjust_pred_probs
    )
    # n_jobs=1: the scoring is vectorized, parallel workers would only fork the (often notebook) process
    issues = cleanlab.filter.find_label_issues(
        labels, proba, filter_by=filter_by, frac_noise=float(frac_noise), n_jobs=1
    )
    result = table.copy()
    result["label_quality"] = np.asarray(quality, dtype=float)
    result["label_issue"] = np.asarray(issues, dtype=bool)
    return result


def overlapping_classes(
    table: pd.DataFrame,
    class_names=None,
    top_k: int | None = 10,
    *,
    proba=None,
) -> pd.DataFrame:
    """
    Cleanlab's overlapping-class analysis (cleanlab.dataset.find_overlapping_classes): the class pairs whose
    examples are most often confused as one another in the given labels, candidates for merging or for clearer
    definitions. The cleanlab DataFrame is returned as-is (``Class Index A/B``, ``Num Overlapping Examples``,
    ``Joint Probability``, plus name columns when class names are known), best pairs first.

    IMPORTANT: the probabilities must be OUT-OF-FOLD, as in label_issues.

    :param table: a prediction table (label column; proba column or proba_* columns). Its ``label_name``
        column supplies the class names when ``class_names`` is not given.
    :param class_names: name of every class, in proba column order.
    :param top_k: keep the top_k pairs, None for all of them.
    :param proba: class probabilities, overriding the table's own.
    """
    cleanlab = _cleanlab()
    if isinstance(top_k, bool) or (top_k is not None and (not isinstance(top_k, (int, np.integer)) or top_k < 0)):
        raise ValueError(f"top_k must be a non-negative integer or None, got {top_k!r}")
    _warn_if_no_fold(table)
    labels, proba = _proba_from_table(table, proba, "overlapping_classes")
    n_classes = proba.shape[1]
    present = set(labels.tolist())
    missing = [klass for klass in range(n_classes) if klass not in present]
    if missing:
        raise ValueError(f"labels must contain every class 0..{n_classes - 1} for overlapping classes, missing {missing}")
    if class_names is None and "label_name" in table.columns:
        names = {}
        for label, name in zip(table["label"].tolist(), table["label_name"].tolist(), strict=True):
            names.setdefault(label, name)
        if all(klass in names for klass in range(n_classes)):
            class_names = [names[klass] for klass in range(n_classes)]
    if class_names is not None:
        class_names = _sequence_items("class_names", class_names)
        if len(class_names) != n_classes:
            entries = "entry" if len(class_names) == 1 else "entries"
            raise ValueError(f"class_names has {len(class_names)} {entries} but proba has {n_classes} columns")
    result = cleanlab.dataset.find_overlapping_classes(
        labels=labels, pred_probs=proba, class_names=class_names
    )
    return result.head(top_k).reset_index(drop=True)


def _validate_embedding_column(frame: pd.DataFrame, vector: str) -> None:
    dimension = None
    for index, value in enumerate(frame[vector].tolist()):
        if value is None:
            raise ValueError(f"embedding column {vector!r} has no vector at row {index}")
        if isinstance(value, (str, bytes)):
            raise ValueError(f"embedding column {vector!r} row {index} is not a numeric vector")
        try:
            row = np.asarray(value, dtype=float)
        except (TypeError, ValueError) as error:
            raise ValueError(f"embedding column {vector!r} row {index} is not a numeric vector") from error
        if row.ndim != 1 or not len(row):
            raise ValueError(f"embedding column {vector!r} row {index} must be a nonempty 1d vector")
        if not np.isfinite(row).all():
            raise ValueError(f"embedding column {vector!r} row {index} contains non-finite values")
        if dimension is None:
            dimension = len(row)
        elif len(row) != dimension:
            raise ValueError(
                f"embedding column {vector!r} row {index} has dimension {len(row)}, expected {dimension}: "
                "Embedding Atlas needs one vector of a fixed dimension per row"
            )


def _launch_server(path: Path, *, text: str, vector: str, options: dict) -> None:
    """Launch boundary of explore: the Embedding Atlas CLI (embedding_atlas.cli.main) on the parquet file."""
    cli = _embedding_atlas_cli()
    args = [str(path), "--text", str(text), "--vector", str(vector)]
    for key, value in options.items():
        flag = "--" + str(key).replace("_", "-")
        if value is True:
            args.append(flag)
        elif value is False or value is None:
            continue
        elif isinstance(value, (list, tuple)):
            for item in value:
                args += [flag, str(item)]
        else:
            args += [flag, str(value)]
    cli.main(args=args, standalone_mode=False)


def _pca_projection(frame: pd.DataFrame, vector: str) -> pd.DataFrame:
    """2d PCA of the embedding column, the fallback when Embedding Atlas cannot project (notebook loop, tiny n)."""
    values = np.array([np.asarray(row, dtype=float) for row in frame[vector].tolist()], dtype=float)
    result = frame.copy()
    if not len(values):
        result["projection_x"], result["projection_y"] = [], []
        return result
    if values.shape[0] == 1 or values.shape[1] == 1:
        result["projection_x"] = values[:, 0] if values.shape[1] else np.zeros(len(values))
        result["projection_y"] = 0.0
        return result
    coords = PCA(n_components=min(2, values.shape[0] - 1, values.shape[1]), svd_solver="full").fit_transform(values)
    result["projection_x"] = coords[:, 0]
    result["projection_y"] = coords[:, 1] if coords.shape[1] > 1 else 0.0
    return result


def _project_embeddings(frame: pd.DataFrame, vector: str) -> pd.DataFrame:
    """Embedding Atlas UMAP projection of the vector column (projection_x/projection_y + __neighbors)."""
    try:
        projection = _embedding_atlas_projection()
        return projection.compute_projection(
            frame, inputs=vector, modality="vector", x="projection_x", y="projection_y", neighbors="__neighbors"
        )
    except (ImportError, RuntimeError, ValueError) as error:
        # compute_projection runs asyncio.run (no running loop in notebooks) and UMAP needs more points than
        # its neighbor count: a PCA view still opens in the widget instead of no view at all.
        logger.info("PCA fallback projection for the Embedding Atlas widget (%s)", error)
        return _pca_projection(frame, vector)


def _make_widget(frame: pd.DataFrame, *, text: str, vector: str, options: dict):
    """Widget boundary of explore: project the embeddings, then build the Embedding Atlas notebook widget."""
    options = dict(options)
    if ("x" in options) != ("y" in options):
        raise ValueError("widget options x and y must be given together (the projection columns)")
    if "x" not in options:
        frame = _project_embeddings(frame, vector)
        options["x"], options["y"] = "projection_x", "projection_y"
        if "__neighbors" in frame.columns:
            options.setdefault("neighbors", "__neighbors")
    widget = _embedding_atlas_widget()
    return widget.EmbeddingAtlasWidget(frame, text=text, **options)


def explore(table: pd.DataFrame, *, path=None, text: str = "text", vector: str = "embedding", widget: bool = False, **options):
    """
    Explore a prediction table interactively with Embedding Atlas (optional dependency, ``nlplay-ml[explore]``).

    Every column stays available for coloring and filtering. The server viewer reads the table from
    Parquet, and the notebook widget reads it from memory.

    :param table: a prediction table with an embedding column (see prediction_table).
    :param path: Parquet file to write. Server mode creates a temporary file by default.
    :param text: column holding the text to display.
    :param vector: column holding one embedding vector per row. Required: without embeddings this function
        refuses rather than letting Embedding Atlas embed the texts itself with a downloaded model.
    :param widget: return the Embedding Atlas notebook widget instead of launching the viewer. Widget options
        (x/y projection columns, point_size, labels...) go through **options; the embeddings are projected to
        x/y by Embedding Atlas (PCA fallback when it cannot) unless x and y are given.
    :param options: Embedding Atlas CLI options in server mode (e.g. port=5055), widget options in widget mode.
    :returns: the widget when widget=True, else the parquet Path once the viewer exits.
    """
    _require_table(table, ("label",), "explore")
    for column, kind in ((text, "text"), (vector, "vector")):
        if column not in table.columns:
            if kind == "vector":
                raise ValueError(
                    f"table has no embedding column {vector!r}: add one vector per row before exploring, "
                    "e.g. the model's pooled representation of each text (its encoder output pooled over "
                    "tokens), or embeddings from LeafMTEncoder (nlplay.features.leaf_mt): "
                    "table['embedding'] = LeafMTEncoder(...).fit_transform(texts).tolist()"
                )
            raise ValueError(f"table has no text column {text!r} to display")
    if widget and ("x" in options) != ("y" in options):
        raise ValueError("widget options x and y must be given together (the projection columns)")
    _validate_embedding_column(table, vector)
    _embedding_atlas()

    frame = table.copy()
    frame[vector] = [np.asarray(row, dtype=float).tolist() for row in frame[vector].tolist()]
    if "proba" in frame.columns:
        try:
            frame["proba"] = [
                None if row is None else np.asarray(row, dtype=float).tolist() for row in frame["proba"].tolist()
            ]
        except (TypeError, ValueError):
            pass  # not a per-row probability column after all, parquet will report it if it cannot store it

    if widget and path is None:
        return _make_widget(frame, text=text, vector=vector, options=options)

    if path is None:
        with tempfile.NamedTemporaryFile(
            prefix="nlplay_error_analysis_", suffix=".parquet", delete=False
        ) as temporary:
            parquet_path = Path(temporary.name)
    else:
        parquet_path = Path(path)
        if parquet_path.suffix.lower() != ".parquet":
            raise ValueError(f"path must be a .parquet file for Embedding Atlas, got {str(path)!r}")
        if str(parquet_path.parent):
            parquet_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(parquet_path, index=False)
    logger.info("Error analysis table written to %s (%d rows)", parquet_path, len(frame))

    if widget:
        return _make_widget(frame, text=text, vector=vector, options=options)
    _launch_server(parquet_path, text=text, vector=vector, options=options)
    return parquet_path
