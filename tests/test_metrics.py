import math

import numpy as np
import pytest
import torch
from sklearn import metrics as skm
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from nlplay.models.pytorch.metrics import (
    compute_accuracy,
    compute_metrics,
    evaluate,
    format_metrics,
    predict,
    predict_logits,
)
from nlplay.models.pytorch.sequence_dataset import LengthBucketBatchSampler, SequenceDataset


class _Fixed(nn.Module):
    """Returns the outputs stored in the dataset features, whatever the model."""

    def forward(self, x):
        return x


def _loader(outputs, targets, batch_size=3):
    return DataLoader(TensorDataset(torch.as_tensor(outputs), torch.as_tensor(targets)), batch_size=batch_size)


def test_multiclass_metrics_match_sklearn():
    rng = np.random.default_rng(0)
    y_prob = rng.dirichlet(np.ones(3), size=50)
    y_true = rng.integers(0, 3, size=50)
    y_pred = y_prob.argmax(axis=1)
    results = compute_metrics(y_true, y_pred, y_prob)

    assert results["accuracy"] == pytest.approx(skm.accuracy_score(y_true, y_pred))
    assert results["f1_macro"] == pytest.approx(skm.f1_score(y_true, y_pred, average="macro"))
    assert results["f1_weighted"] == pytest.approx(skm.f1_score(y_true, y_pred, average="weighted"))
    assert results["roc_auc"] == pytest.approx(skm.roc_auc_score(y_true, y_prob, multi_class="ovr"))
    assert results["log_loss"] == pytest.approx(skm.log_loss(y_true, y_prob))
    assert results["confusion_matrix"].shape == (3, 3)
    assert results["confusion_matrix"].sum() == 50
    assert sum(c["support"] for c in results["per_class"].values()) == 50


def test_binary_auc_uses_positive_class():
    y_true = np.array([0, 0, 1, 1])
    y_prob = np.array([[0.9, 0.1], [0.4, 0.6], [0.65, 0.35], [0.2, 0.8]])
    results = compute_metrics(y_true, y_prob.argmax(axis=1), y_prob)
    assert results["roc_auc"] == pytest.approx(0.75)


def test_auc_is_none_when_a_class_is_missing():
    y_true = np.array([0, 0, 1])
    y_prob = np.array([[0.8, 0.1, 0.1], [0.6, 0.3, 0.1], [0.2, 0.7, 0.1]])
    results = compute_metrics(y_true, y_prob.argmax(axis=1), y_prob)
    assert results["roc_auc"] is None
    # The log loss only needs the class list, not every class in y_true
    assert results["log_loss"] == pytest.approx(skm.log_loss(y_true, y_prob, labels=[0, 1, 2]))
    # The absent class still has a row and a column in the confusion matrix
    assert results["confusion_matrix"].shape == (3, 3)
    assert results["per_class"][2]["support"] == 0


def test_predict_handles_logits_log_probs_and_binary_logit():
    targets = torch.tensor([0, 1, 1, 0])
    logits = torch.tensor([[2.0, 0.0], [0.0, 1.0], [-1.0, 3.0], [0.5, 0.1]])
    for outputs in (logits, torch.log_softmax(logits, dim=1)):
        y_true, y_pred, y_prob = predict(_Fixed(), _loader(outputs, targets), "cpu")
        assert np.array_equal(y_true, targets.numpy()) and np.array_equal(y_pred, [0, 1, 1, 0])
        assert np.allclose(y_prob, torch.softmax(logits, dim=1).numpy(), atol=1e-6)

    binary_logit = torch.tensor([[-2.0], [1.0], [3.0], [-0.5]])
    _, y_pred, y_prob = predict(_Fixed(), _loader(binary_logit, targets), "cpu")
    assert np.array_equal(y_pred, [0, 1, 1, 0]) and np.allclose(y_prob.sum(axis=1), 1)


def test_tuple_inputs_are_passed_positionally():
    class TwoInputs(nn.Module):
        def forward(self, x, offsets):
            return x + offsets

    x = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    offsets = torch.tensor([[0.0, 5.0], [0.0, 0.0]])
    dl = [((x, offsets), torch.tensor([1, 1]))]
    assert compute_accuracy(TwoInputs(), dl, "cpu") == pytest.approx(1.0)
    assert evaluate(TwoInputs(), dl, "cpu")["accuracy"] == pytest.approx(1.0)


def test_float64_scores_keep_their_order_when_selecting_a_class():
    # 1.0 + 2**-30 collapses to 1.0 in float32: the float64 difference must survive argmax
    outputs = torch.tensor([[1.0, 1.0 + 2**-30]], dtype=torch.float64)
    dl = _loader(outputs, [1], batch_size=1)
    _, y_pred, _ = predict(_Fixed(), dl, "cpu")
    assert y_pred.tolist() == [1]
    assert float(compute_accuracy(_Fixed(), dl, "cpu")) == pytest.approx(1.0)


def test_probability_columns_follow_sklearn_label_order():
    # y_prob columns are [pos, neg] as requested, sklearn expects its lexicographic [neg, pos] order
    y_true = np.array(["pos", "neg"])
    y_prob = np.array([[0.9, 0.1], [0.1, 0.9]])
    results = compute_metrics(y_true, y_true, y_prob, labels=["pos", "neg"])
    assert results["log_loss"] == pytest.approx(-math.log(0.9))
    assert results["roc_auc"] == pytest.approx(1.0)
    assert results["accuracy"] == pytest.approx(1.0)
    # the confusion matrix keeps the requested order: rows targets [pos, neg], one error each way here
    asymmetric = compute_metrics(y_true, np.array(["pos", "pos"]), y_prob, labels=["pos", "neg"])
    assert asymmetric["confusion_matrix"].tolist() == [[1, 0], [1, 0]]


def test_compute_accuracy_agrees_with_evaluate():
    torch.manual_seed(0)
    outputs, targets = torch.randn(20, 4), torch.randint(0, 4, (20,))
    dl = _loader(outputs, targets)
    assert float(compute_accuracy(_Fixed(), dl, "cpu")) == pytest.approx(evaluate(_Fixed(), dl, "cpu")["accuracy"])


def test_format_metrics_uses_class_names():
    results = compute_metrics([0, 1, 1, 0], [0, 1, 0, 0])
    report = format_metrics(results, class_names=["neg", "pos"])
    assert "neg" in report and "pos" in report and "roc_auc" in report and "n/a" in report


class _LengthModel(nn.Module):
    """Logits made of the number of non-padding tokens of each sequence, to recognize the examples."""

    def forward(self, x):
        length = (x != 0).sum(dim=1).float()
        return torch.stack([length, -length], dim=1)


def test_predictions_of_length_bucketed_batches_follow_the_dataset_order():
    lengths = [5, 1, 4, 2, 6, 3, 1, 5]
    sequences = [np.arange(1, n + 1) for n in lengths]
    ds = SequenceDataset(sequences, list(range(len(lengths))), max_len=10)
    loader = DataLoader(ds, batch_sampler=ds.batch_sampler(3, shuffle=False), collate_fn=ds.collate_fn)
    logits, targets = predict_logits(_LengthModel(), loader, torch.device("cpu"))
    # The batches go by length, the predictions come back in the dataset order
    assert targets.tolist() == list(range(len(lengths)))
    assert logits[:, 0].tolist() == [float(n) for n in lengths]


@pytest.mark.parametrize("lengths,batch_size,kept", [
    # The finding case: the kept dataset indices [1, 2] cannot be destinations in a 2-row output
    ([3, 1, 2], 2, [1, 2]),
    # Kept indices arrive out of dataset order and the longest row is dropped
    ([5, 1, 4, 2, 6], 2, [0, 1, 2, 3]),
])
def test_predictions_with_drop_last_follow_the_retained_dataset_order(lengths, batch_size, kept):
    sequences = [np.arange(1, n + 1) for n in lengths]
    ds = SequenceDataset(sequences, list(range(len(lengths))), max_len=10)
    sampler = LengthBucketBatchSampler(lengths, batch_size=batch_size, shuffle=False, drop_last=True)
    loader = DataLoader(ds, batch_sampler=sampler, collate_fn=ds.collate_fn)
    logits, targets = predict_logits(_LengthModel(), loader, torch.device("cpu"))
    # Only the retained rows come back, sorted by their dataset index
    assert targets.tolist() == kept
    assert logits[:, 0].tolist() == [float(lengths[i]) for i in kept]
    assert sampler.last_order and sorted(sampler.last_order) == kept


class _NumpyProba(_Fixed):
    """predict_proba returns numpy, like the calibration scalers."""

    def predict_proba(self, logits):
        return torch.softmax(logits * 2, dim=1).numpy()


def test_predict_accepts_numpy_probabilities():
    logits = torch.tensor([[2.0, 0.0], [0.0, 1.0], [1.0, 3.0]])
    y_true, y_pred, y_prob = predict(_NumpyProba(), _loader(logits, [0, 1, 1]), "cpu")
    assert isinstance(y_prob, np.ndarray)
    np.testing.assert_allclose(y_prob, torch.softmax(logits * 2, dim=1).numpy())
    np.testing.assert_array_equal(y_pred, [0, 1, 1])


def test_evaluate_reorders_the_probability_columns_to_the_requested_labels():
    # The model scores are in class index order, the report is requested in the order [1, 0]
    logits = torch.log(torch.tensor([[0.9, 0.1], [0.1, 0.9]]))
    loader = DataLoader(TensorDataset(logits, torch.tensor([0, 1])), batch_size=2)
    results = evaluate(nn.Identity(), loader, "cpu", labels=[1, 0])
    assert results["roc_auc"] == pytest.approx(1.0)
    assert results["log_loss"] == pytest.approx(-math.log(0.9))
    assert results["confusion_matrix"].tolist() == [[1, 0], [0, 1]]


@pytest.mark.parametrize("labels", [[1.0, 0.0], np.array([1, 0])])
def test_evaluate_accepts_integral_label_values(labels):
    logits = torch.log(torch.tensor([[0.9, 0.1], [0.1, 0.9]]))
    loader = DataLoader(TensorDataset(logits, torch.tensor([0, 1])), batch_size=2)
    assert evaluate(nn.Identity(), loader, "cpu", labels=labels)["roc_auc"] == pytest.approx(1.0)


@pytest.mark.parametrize("labels", [[True, False], [0.5, 1.0], [0, 2], ["a", "b"]])
def test_evaluate_rejects_labels_that_are_not_class_indices(labels):
    logits = torch.zeros(2, 2)
    loader = DataLoader(TensorDataset(logits, torch.tensor([0, 1])), batch_size=2)
    with pytest.raises(ValueError, match="class indices"):
        evaluate(nn.Identity(), loader, "cpu", labels=labels)
