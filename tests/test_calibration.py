import os

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from sklearn.metrics import log_loss
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from nlplay.models.pytorch.calibration import (
    SMARTScaler,
    TemperatureScaler,
    calibration_metrics,
    evaluate_calibration,
    fit_smart_from_scores,
    fit_temperature,
    fit_temperature_from_scores,
    plot_reliability_diagram,
)
from nlplay.models.pytorch.metrics import predict
from nlplay.models.sklearn.classifiers.skl_nbsvm import NBSVM


def _miscalibrated_logits(temperature, n=4000, n_classes=5, seed=0):
    """Logits of a model whose calibrated temperature is `temperature`, and labels drawn from the true probabilities."""
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(n, n_classes, generator=g) * 2
    y = torch.multinomial(torch.softmax(z, dim=1), 1, generator=g).reshape(-1)
    return z * temperature, y


def _grid_temperature(logits, y):
    grid = torch.logspace(-2, 2, 4001)
    losses = torch.stack([F.cross_entropy(logits / t, y) for t in grid])
    return grid[losses.argmin()].item()


@pytest.mark.parametrize("true_temperature", [0.4, 1.0, 3.0, 6.0])
def test_temperature_reaches_the_nll_optimum(true_temperature):
    # Under confident (T < 1) and strongly over confident models, where the reference implementation stops early
    logits, y = _miscalibrated_logits(true_temperature)
    scaler = TemperatureScaler().fit(logits, y)
    assert scaler.temperature == pytest.approx(_grid_temperature(logits, y), rel=5e-3)


def test_scaling_keeps_predictions_and_lowers_nll():
    logits, y = _miscalibrated_logits(4.0)
    scaler = TemperatureScaler().fit(logits, y)
    with torch.no_grad():
        scaled = scaler(logits)
    assert torch.equal(scaled.argmax(dim=1), logits.argmax(dim=1))
    before = calibration_metrics(y.numpy(), torch.softmax(logits, dim=1).numpy())
    after = calibration_metrics(y.numpy(), torch.softmax(scaled, dim=1).numpy())
    assert after["nll"] < before["nll"] and after["ece"] < before["ece"] / 2
    assert after["accuracy"] == before["accuracy"]
    # Over confident before: the mean confidence exceeds the accuracy
    assert before["confidence"] > before["accuracy"]


def test_binary_logit_models_are_scaled_as_sigmoid():
    z = torch.randn(3000, generator=torch.Generator().manual_seed(1)) * 2
    y = torch.bernoulli(torch.sigmoid(z), generator=torch.Generator().manual_seed(2)).long()
    scaler = TemperatureScaler().fit((z * 3).reshape(-1, 1), y)
    assert scaler.temperature == pytest.approx(3.0, rel=0.15)
    probs = torch.softmax(scaler((z * 3).reshape(-1, 1)), dim=1)
    assert torch.allclose(probs[:, 1], torch.sigmoid(z * 3 / scaler.temperature), atol=1e-5)


def test_smart_learns_sample_temperatures_and_preserves_predictions_on_held_out_data():
    logits, targets = _miscalibrated_logits(4.0)
    test_logits, test_targets = _miscalibrated_logits(4.0, seed=3)
    scaler = fit_smart_from_scores(logits.numpy(), targets.numpy(), max_iter=500)
    probabilities = scaler.predict_proba(test_logits.numpy())
    temperatures = scaler.temperatures(test_logits).detach()
    before = calibration_metrics(test_targets.numpy(), test_logits.softmax(dim=1).numpy())
    after = calibration_metrics(test_targets.numpy(), probabilities)

    assert torch.all(temperatures > 0) and temperatures.std() > 0
    np.testing.assert_array_equal(probabilities.argmax(axis=1), test_logits.argmax(dim=1).numpy())
    assert after["ece"] < before["ece"]

    restored = SMARTScaler()
    restored.load_state_dict(scaler.state_dict())
    np.testing.assert_allclose(restored.predict_proba(test_logits.numpy()), probabilities)


def test_smart_accepts_binary_scores_and_constant_margins():
    scores = np.array([-1.0, 1.0, -1.0, 1.0])
    scaler = fit_smart_from_scores(scores, ["neg", "pos", "pos", "pos"], classes=["neg", "pos"], max_iter=5)
    probabilities = scaler.predict_proba(scores)
    assert probabilities.shape == (4, 2)
    # predict_proba returns a float32 softmax: depending on the random initialization of the temperature
    # net, a row can sum to 1 plus or minus one float32 ulp, which the default rtol of 1e-7 rejects.
    np.testing.assert_allclose(probabilities.sum(axis=1), 1, rtol=1e-6)
    np.testing.assert_array_equal(probabilities.argmax(axis=1), scores > 0)


def test_calibration_metrics_on_a_known_example():
    # Two predictions per bin: confidence 0.9 with one error, confidence 0.6 without error
    y_prob = np.array([[0.9, 0.1], [0.9, 0.1], [0.4, 0.6], [0.4, 0.6]])
    y_true = np.array([0, 1, 1, 1])
    res = calibration_metrics(y_true, y_prob, n_bins=10)
    # |0.5 - 0.9| * 2/4 + |1 - 0.6| * 2/4
    assert res["ece"] == pytest.approx(0.4) and res["mce"] == pytest.approx(0.4)
    # 10 bins of equal size for 4 predictions are single predictions: mean of |correct - confidence|
    assert res["adaptive_ece"] == pytest.approx(np.mean([0.4, 0.4, 0.1, 0.9]))
    assert calibration_metrics(y_true, y_prob, n_bins=2)["adaptive_ece"] == pytest.approx(0.4)
    assert res["brier"] == pytest.approx(np.mean([0.02, 1.62, 0.32, 0.32]))
    assert res["nll"] == pytest.approx(log_loss(y_true, y_prob))
    assert res["accuracy"] == pytest.approx(0.75) and res["confidence"] == pytest.approx(0.75)
    assert [count for _, _, count in res["bins"]] == [2, 2]


def test_perfect_predictions_are_calibrated():
    y_true = np.array([0, 1, 2, 1])
    res = calibration_metrics(y_true, np.eye(3)[y_true])
    assert res["ece"] == res["adaptive_ece"] == res["classwise_ece"] == res["brier"] == pytest.approx(0)


class _Fixed(nn.Module):
    def forward(self, x):
        return x


def test_fitted_model_and_evaluation_on_loaders(tmp_path):
    logits, y = _miscalibrated_logits(3.0, n=1000)
    dl = DataLoader(TensorDataset(logits, y), batch_size=128)
    scaled_model = fit_temperature(_Fixed(), dl, "cpu")
    assert scaled_model.scaler.temperature == pytest.approx(_grid_temperature(logits, y), rel=5e-3)

    before, after = evaluate_calibration(_Fixed(), dl, "cpu"), evaluate_calibration(scaled_model, dl, "cpu")
    assert after["nll"] < before["nll"]
    # The scaled model works with the classification metrics too
    _, y_pred, _ = predict(scaled_model, dl, "cpu")
    assert np.array_equal(y_pred, logits.argmax(dim=1).numpy())

    path = str(tmp_path / "reliability.png")
    plot_reliability_diagram([before, after], labels=["before", "after"], output_path=path)
    assert os.path.getsize(path) > 0


def test_calibration_metrics_with_class_labels():
    y_prob = np.array([[0.9, 0.1], [0.9, 0.1], [0.4, 0.6], [0.4, 0.6]])
    classes = np.array(["neg", "pos"])
    labelled = calibration_metrics(classes[[0, 1, 1, 1]], y_prob, n_bins=10, classes=classes)
    indexed = calibration_metrics(np.array([0, 1, 1, 1]), y_prob, n_bins=10)
    assert labelled["ece"] == indexed["ece"] and labelled["nll"] == indexed["nll"]
    with pytest.raises(ValueError, match="class indices"):
        calibration_metrics(classes[[0, 1, 1, 1]], y_prob)
    with pytest.raises(ValueError, match="not in classes"):
        calibration_metrics(np.array(["neg", "pos", "pos", "neutral"]), y_prob, classes=classes)


def test_temperature_from_numpy_scores_and_probabilities():
    # Mild temperature: no probability is below the 1e-12 clipping of from_proba
    logits, y = _miscalibrated_logits(1.5, n=2000)
    expected = TemperatureScaler().fit(logits, y).temperature
    classes = np.array(["a", "b", "c", "d", "e"])
    scaler = fit_temperature_from_scores(logits.numpy(), classes[y.numpy()], classes=classes)
    assert scaler.temperature == pytest.approx(expected, rel=1e-3)
    # Probabilities are rescaled through their log, as log softmax differs from the logits by a constant per row
    probs = torch.softmax(logits, dim=1).numpy()
    from_proba = fit_temperature_from_scores(probs, y.numpy(), from_proba=True)
    assert from_proba.temperature == pytest.approx(expected, rel=1e-3)
    scaled = from_proba.predict_proba(probs, from_proba=True)
    assert np.allclose(scaled, torch.softmax(logits / from_proba.temperature, dim=1).numpy(), atol=1e-4)


def test_temperature_of_a_binary_decision_function():
    z = torch.randn(3000, generator=torch.Generator().manual_seed(1)) * 2
    y = torch.bernoulli(torch.sigmoid(z), generator=torch.Generator().manual_seed(2)).long()
    scaler = fit_temperature_from_scores((z * 3).numpy(), y.numpy())
    assert scaler.temperature == pytest.approx(3.0, rel=0.15)
    assert scaler.predict_proba((z * 3).numpy()).shape == (3000, 2)


def test_temperature_scaling_of_a_scikit_learn_model():
    rng = np.random.default_rng(0)
    classes = np.array(["neg", "neutral", "pos"])
    y = rng.integers(0, 3, 900)
    # Count features, each class having its own vocabulary distribution
    rates = rng.gamma(1.0, 1.0, size=(3, 40))
    X = rng.poisson(rates[y] * 0.5)
    y = classes[y]
    clf = NBSVM(loss="log_loss", random_state=0).fit(X[:600], y[:600])
    val_scores, val_y = clf.decision_function(X[600:]), y[600:]
    scaler = fit_temperature_from_scores(val_scores, val_y, classes=clf.classes_)
    scaled = scaler.predict_proba(val_scores)
    assert np.array_equal(clf.classes_[scaled.argmax(axis=1)], clf.predict(X[600:]))
    before = calibration_metrics(val_y, torch.softmax(torch.from_numpy(val_scores), 1).numpy(), classes=clf.classes_)
    after = calibration_metrics(val_y, scaled, classes=clf.classes_)
    # The temperature minimizes the NLL of the held out set it is fitted on
    assert after["nll"] <= before["nll"] + 1e-6
    assert calibration_metrics(val_y, clf.predict_proba(X[600:]), classes=clf.classes_)["accuracy"] > 0.5


@pytest.mark.parametrize("logits, targets", [
    (torch.zeros(0, 2), torch.zeros(0, dtype=torch.long)),
    (torch.full((4, 2), float("nan")), torch.tensor([0, 1, 0, 1])),
    (torch.zeros(4, 2), torch.tensor([0, 1])),
])
def test_temperature_scaler_rejects_invalid_inputs(logits, targets):
    with pytest.raises(ValueError):
        TemperatureScaler().fit(logits, targets)


class _ProbaModel(nn.Module):
    """Scores whose probabilities are not their softmax, as a modified Huber LinearSVM."""

    def forward(self, x):
        return x

    def predict_proba(self, logits):
        return torch.full_like(logits, 1.0 / logits.shape[1])


def test_float_binary_targets_are_normalized_on_loader_paths():
    # A binary classifier trained on float 0.0 / 1.0 targets: fitting and evaluating must accept them
    logits = torch.tensor([[2.0, 0.0], [0.0, 2.0], [2.0, 0.0], [0.0, 2.0]])
    dl = DataLoader(TensorDataset(logits, torch.tensor([0.0, 1.0, 0.0, 1.0])), batch_size=2)
    assert fit_temperature(_Fixed(), dl, "cpu").scaler.temperature > 0
    assert evaluate_calibration(_Fixed(), dl, "cpu")["accuracy"] == pytest.approx(1.0)
    assert TemperatureScaler().fit(logits, torch.tensor([0.0, 1.0, 0.0, 1.0])).temperature > 0
    assert SMARTScaler().fit(logits, torch.tensor([0.0, 1.0, 0.0, 1.0]), max_iter=5) is not None
    # Fractional targets are rejected instead of being truncated to a class index
    with pytest.raises(ValueError, match="fractional|whole"):
        TemperatureScaler().fit(logits, torch.tensor([0.5, 1.0, 0.0, 1.0]))
    with pytest.raises(ValueError, match="class indices"):
        calibration_metrics(np.array([0.5, 1.0]), np.array([[0.9, 0.1], [0.1, 0.9]]))


def test_calibration_metrics_requires_one_valid_target_per_row():
    y_prob = [[0.9, 0.1], [0.2, 0.8]]
    with pytest.raises(ValueError, match="exactly 2 targets"):
        calibration_metrics([0], y_prob)
    with pytest.raises(ValueError, match=r"\[0, 2\)"):
        calibration_metrics([0, -1], y_prob)
    with pytest.raises(ValueError, match=r"\[0, 2\)"):
        calibration_metrics([0, 2], y_prob)


def test_calibration_metrics_does_not_allocate_a_square_identity():
    # One row over 20,000 classes: an identity matrix would be a multi-gigabyte temporary for this call
    y_prob = np.zeros((1, 20000))
    y_prob[0, 0], y_prob[0, 1] = 0.1, 0.9
    result = calibration_metrics([1], y_prob)
    assert result["brier"] == pytest.approx(0.02)
    assert result["accuracy"] == pytest.approx(1.0)


def test_calibration_is_evaluated_on_the_model_probabilities():
    x = torch.tensor([[3.0, -3.0], [-2.0, 2.0], [4.0, 0.0], [0.0, 1.0]])
    loader = DataLoader(TensorDataset(x, torch.tensor([0, 1, 0, 1])), batch_size=2)
    results = evaluate_calibration(_ProbaModel(), loader, torch.device("cpu"))
    # Uniform predict_proba: confidence 0.5 everywhere, not the softmax of the scores
    assert results["confidence"] == pytest.approx(0.5)


def test_smart_accepts_float64_logits():
    torch.manual_seed(0)
    logits = torch.tensor([[2.0, 0.0], [0.0, 2.0], [1.0, 0.5], [0.2, 0.9]], dtype=torch.float64)
    scaler = SMARTScaler().fit(logits, torch.tensor([0, 1, 1, 1]), max_iter=5)
    assert scaler.temperatures(logits).dtype == torch.float64
    assert scaler(logits).dtype == torch.float64
    assert torch.isfinite(scaler(logits)).all()
