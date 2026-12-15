import logging
import warnings
from contextlib import contextmanager

import numpy as np
import torch
from sklearn import metrics as skm

from nlplay.models.pytorch.lr_finder import _call_model
from nlplay.models.pytorch.utils import move_to_device as _to_device

logger = logging.getLogger(__name__)


@contextmanager
def _evaluation_mode(model):
    states = [(module, module.training) for module in model.modules()]
    model.eval()
    try:
        yield
    finally:
        for module, training in states:
            module.training = training


def as_logits(out: torch.Tensor) -> torch.Tensor:
    """
    Class logits of shape (batch, num_classes) from the model outputs.
    A single output column is a binary logit z, returned as the logits (0, z) whose softmax is (1 - sigmoid(z),
    sigmoid(z)). Otherwise the outputs are raw scores or log probabilities (e.g. hierarchical softmax), log
    probabilities being logits too, as the softmax of log probabilities is the probabilities themselves.
    """
    # float16 / bfloat16 are upcast to float32, but float64 keeps its precision: scores differing below
    # float32 resolution must not collapse to a tie that argmax resolves to the wrong class
    if out.dtype != torch.float64:
        out = out.float()
    if out.dim() == 1 or out.size(1) == 1:
        z = out.reshape(-1, 1)
        return torch.cat([torch.zeros_like(z), z], dim=1)
    return out


def _scores_to_probs(out: torch.Tensor) -> torch.Tensor:
    """Class probabilities of shape (batch, num_classes) from the model outputs, see as_logits."""
    return torch.softmax(as_logits(out), dim=1)


@torch.no_grad()
def predict_logits(model, data_loader, device):
    """
    :returns: class logits (num_examples, num_classes), see as_logits, and targets as CPU tensors, in the dataset
        order: batches of similar lengths (LengthBucketBatchSampler) are put back in the order of their dataset.
    """
    logits, targets = [], []
    with _evaluation_mode(model):
        for features, labels in data_loader:
            logits.append(as_logits(_call_model(model, _to_device(features, device))).cpu())
            targets.append(labels.reshape(-1).cpu())
    if not logits:
        raise ValueError("Prediction requires a nonempty dataset")
    logits, targets = torch.cat(logits), torch.cat(targets)
    order = getattr(getattr(data_loader, "batch_sampler", None), "last_order", None)
    if order is not None and len(order) == len(logits):
        # Sort by the retained dataset indices instead of copying to them as destinations: with
        # drop_last the indices are sparse (a kept index can exceed the number of retained rows)
        position = torch.argsort(torch.as_tensor(order), stable=True)
        logits = logits[position]
        targets = targets[position]
    return logits, targets


def predict(model, data_loader, device):
    """
    :returns: targets, predicted classes and class probabilities (num_examples, num_classes) as numpy arrays.
        The probabilities are the softmax of the logits, or model.predict_proba(logits) when the model defines
        it (e.g. the sklearn formula of a modified Huber LinearSVM), the classes the argmax of the logits.
    """
    logits, targets = predict_logits(model, data_loader, device)
    y_prob = model.predict_proba(logits) if hasattr(model, "predict_proba") else torch.softmax(logits, dim=1)
    # predict_proba may return a tensor or, like the calibration scalers, a numpy array
    y_prob = y_prob.detach().cpu().numpy() if torch.is_tensor(y_prob) else np.asarray(y_prob)
    return targets.numpy(), logits.argmax(dim=1).numpy(), y_prob


def compute_accuracy(model, data_loader, device):
    correct_pred = 0
    num_examples = 0
    with torch.no_grad(), _evaluation_mode(model):
        for features, targets in data_loader:
            out = _call_model(model, _to_device(features, device))
            predicted_labels = as_logits(out).argmax(dim=1)
            targets = targets.reshape(-1).to(predicted_labels.device)
            num_examples += targets.size(0)
            correct_pred += (predicted_labels == targets).sum()

    if not num_examples:
        raise ValueError("Accuracy requires a nonempty dataset")
    return correct_pred.float() / num_examples


# Scalar compute_metrics results usable to select the best epoch, log_loss is the only lower is better one
MONITOR_METRICS = (
    "accuracy", "balanced_accuracy", "f1_macro", "f1_weighted", "precision_macro", "recall_macro",
    "precision_weighted", "recall_weighted", "mcc", "roc_auc", "log_loss",
)
LOWER_IS_BETTER = ("log_loss",)


def compute_metrics(y_true, y_pred, y_prob=None, labels=None) -> dict:
    """
    Classification metrics of a set of predictions.
    :param y_true: target classes.
    :param y_pred: predicted classes.
    :param y_prob: class probabilities (num_examples, num_classes), enables the AUC and log loss.
    :param labels: classes of the confusion matrix and per class scores, range(num_classes) by default.
    :returns: dict of accuracy, balanced_accuracy, macro / weighted precision, recall & f1, mcc,
        roc_auc & log_loss (None when not computable, e.g. a class absent from y_true), per_class scores
        and the confusion_matrix (rows are targets, columns predictions).
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if labels is None:
        n_classes = y_prob.shape[1] if y_prob is not None else int(max(y_true.max(), y_pred.max())) + 1
        labels = list(range(n_classes))

    with warnings.catch_warnings():
        # A single class in y_true and y_pred is a valid, if degenerate, evaluation set
        warnings.simplefilter("ignore", UserWarning)
        results = {
            "accuracy": skm.accuracy_score(y_true, y_pred),
            "balanced_accuracy": skm.balanced_accuracy_score(y_true, y_pred),
            "mcc": skm.matthews_corrcoef(y_true, y_pred),
        }
    for average in ("macro", "weighted"):
        p, r, f, _ = skm.precision_recall_fscore_support(
            y_true, y_pred, labels=labels, average=average, zero_division=0
        )
        results.update({f"precision_{average}": p, f"recall_{average}": r, f"f1_{average}": f})

    results["roc_auc"] = results["log_loss"] = None
    if y_prob is not None and len(labels) > 1:
        # sklearn interprets the probability columns in sorted (lexicographic / numeric) label order, while
        # y_prob follows the requested labels order: reorder the columns, and take the binary positive class
        # from the reordered columns, for log loss and AUC only (the confusion matrix keeps the request)
        try:
            _, first = np.unique(np.asarray(labels), return_index=True)
            order = first if len(first) == len(labels) else np.arange(len(labels))
        except Exception:
            order = np.arange(len(labels))
        sklearn_labels = [labels[i] for i in order]
        sklearn_prob = np.asarray(y_prob)[:, order]
        results["log_loss"] = skm.log_loss(y_true, sklearn_prob, labels=sklearn_labels)
        if len(np.unique(y_true)) == len(labels):
            if len(labels) == 2:
                results["roc_auc"] = skm.roc_auc_score(y_true, sklearn_prob[:, 1])
            else:
                results["roc_auc"] = skm.roc_auc_score(y_true, sklearn_prob, multi_class="ovr",
                                                       labels=sklearn_labels)

    p, r, f, support = skm.precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    results["per_class"] = {
        label: {"precision": p[i], "recall": r[i], "f1": f[i], "support": int(support[i])}
        for i, label in enumerate(labels)
    }
    results["confusion_matrix"] = skm.confusion_matrix(y_true, y_pred, labels=labels)
    return results


def evaluate(model, data_loader, device, labels=None) -> dict:
    """compute_metrics of the model predictions on a data loader."""
    y_true, y_pred, y_prob = predict(model, data_loader, device)
    if labels is not None:
        # predict gives the columns in class index order, compute_metrics expects them in the labels order.
        # The labels are class indices of the model outputs, integral floats such as 1.0 included
        columns = np.asarray(labels)
        valid = (columns.ndim == 1 and columns.dtype != bool and np.issubdtype(columns.dtype, np.number)
                 and np.all(columns == np.round(columns))
                 and np.all((columns >= 0) & (columns < np.shape(y_prob)[1])))
        if not valid:
            raise ValueError(f"labels must be class indices of the model outputs, got {list(labels)!r}")
        y_prob = np.asarray(y_prob)[:, columns.astype(np.int64)]
    return compute_metrics(y_true, y_pred, y_prob, labels=labels)


def format_metrics(results: dict, class_names=None) -> str:
    """Readable report of compute_metrics results: global scores, per class scores and confusion matrix."""
    lines = []
    for key in ("accuracy", "balanced_accuracy", "f1_macro", "f1_weighted",
                "precision_macro", "recall_macro", "mcc", "roc_auc", "log_loss"):
        value = results.get(key)
        lines.append("   {:<18}: {}".format(key, "n/a" if value is None else "{:.6f}".format(value)))

    labels = list(results["per_class"])
    names = [str(n) for n in (class_names or labels)]
    width = max(9, max(len(n) for n in names) + 1)
    lines.append("   {:<{w}} {:>9} {:>9} {:>9} {:>9}".format("class", "precision", "recall", "f1", "support", w=width))
    for name, label in zip(names, labels, strict=False):
        s = results["per_class"][label]
        lines.append("   {:<{w}} {:>9.4f} {:>9.4f} {:>9.4f} {:>9d}".format(
            name, s["precision"], s["recall"], s["f1"], s["support"], w=width))

    cm = results["confusion_matrix"]
    cell = max(width, len(str(cm.max())) + 1)
    lines.append("   Confusion matrix (rows: targets, columns: predictions)")
    lines.append("   " + " " * width + "".join("{:>{c}}".format(n, c=cell) for n in names))
    for name, row in zip(names, cm, strict=False):
        lines.append("   {:<{w}}".format(name, w=width) + "".join("{:>{c}d}".format(v, c=cell) for v in row))
    return "\n".join(lines)


def log_metrics(results: dict, title: str, class_names=None) -> None:
    logger.info(title)
    for line in format_metrics(results, class_names).splitlines():
        logger.info(line)
