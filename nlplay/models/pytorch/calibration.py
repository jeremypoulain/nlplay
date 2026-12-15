"""
Title   : On Calibration of Modern Neural Networks - 2017
Author  : Chuan Guo, Geoff Pleiss, Yu Sun, Kilian Q. Weinberger
Papers  : https://arxiv.org/abs/1706.04599
          Obtaining Well Calibrated Probabilities Using Bayesian Binning (ECE) - https://ojs.aaai.org/index.php/AAAI/article/view/9602
          Measuring Calibration in Deep Learning (adaptive & classwise ECE) - https://arxiv.org/abs/1904.01685
Source  : https://github.com/gpleiss/temperature_scaling, scikit-learn 1.8 CalibratedClassifierCV(method="temperature")
Note    : Temperature scaling divides the logits by a single temperature T fitted on held out data (the validation
          set) by minimizing the negative log likelihood, the model weights being frozen. The predicted classes, hence
          accuracy, F1 and the confusion matrix, are unchanged, only the confidence of the predictions is.
          As in scikit-learn, the log of the inverse temperature is optimized: the NLL is convex in 1 / T and the
          temperature stays positive. With a line search, LBFGS converges to the optimum, whereas the reference
          implementation (T optimized directly, lr=0.01 without line search) can stop far from it.
"""
import logging
from copy import deepcopy

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from nlplay.models.pytorch.metrics import as_logits, predict, predict_logits
from nlplay.utils.plotting import INK_SECONDARY, SERIES_COLORS, SURFACE, percent_axis, plot_axes

logger = logging.getLogger(__name__)


def _integer_targets(targets: torch.Tensor, n_classes: int) -> torch.Tensor:
    """Class indices of targets: integral floats such as a binary classifier's 0.0 / 1.0 become long indices.

    Fractional targets are rejected instead of being truncated, and indices must name a logit column.
    """
    targets = targets.reshape(-1)
    if targets.dtype.is_floating_point:
        if not torch.isfinite(targets).all() or not (targets == targets.round()).all():
            raise ValueError("target classes must be whole numbers (0.0 and 1.0 are accepted), got fractional values")
    targets = targets.long()
    if len(targets) and (int(targets.min()) < 0 or int(targets.max()) >= n_classes):
        raise ValueError(f"target class indices must be in [0, {n_classes}), got values outside that range")
    return targets


class TemperatureScaler(nn.Module):
    """Divides logits by a temperature fitted by fit(), 1 (no change) until then."""

    def __init__(self):
        super().__init__()
        # log of the inverse temperature, 0 is T = 1
        self.log_inv_temperature = nn.Parameter(torch.zeros(1))

    @property
    def temperature(self) -> float:
        return float(torch.exp(-self.log_inv_temperature).item())

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return as_logits(logits) * self.log_inv_temperature.exp()

    def fit(self, logits: torch.Tensor, targets: torch.Tensor, max_iter: int = 100) -> "TemperatureScaler":
        """
        :param logits: model outputs (num_examples, num_classes) of the held out set, see metrics.as_logits.
        :param targets: target classes.
        """
        if max_iter < 1:
            raise ValueError("max_iter must be positive")
        logits = as_logits(logits.detach()).to(self.log_inv_temperature.device)
        targets = targets.reshape(-1).to(logits.device)
        if not len(logits) or len(targets) != len(logits):
            raise ValueError("Temperature scaling requires matching, nonempty logits and targets")
        targets = _integer_targets(targets, logits.shape[1])
        if not torch.isfinite(logits).all():
            raise ValueError("Temperature scaling requires finite logits")
        optimizer = torch.optim.LBFGS(
            [self.log_inv_temperature], lr=1, max_iter=max_iter, line_search_fn="strong_wolfe"
        )

        def closure():
            optimizer.zero_grad()
            loss = F.cross_entropy(self(logits), targets)
            loss.backward()
            return loss

        optimizer.step(closure)
        return self

    def predict_proba(self, scores, from_proba: bool = False) -> np.ndarray:
        """
        Scaled class probabilities of numpy scores, e.g. of a scikit-learn model, see fit_temperature_from_scores.
        :returns: probabilities of shape (num_examples, num_classes).
        """
        with torch.no_grad():
            logits = self(_scores_to_logits(scores, from_proba).to(self.log_inv_temperature.device))
        return torch.softmax(logits, dim=1).cpu().numpy()


class SMARTScaler(nn.Module):
    """Sample Margin-Aware Recalibration of Temperature (Guo et al., ICML 2026).

    https://proceedings.mlr.press/v306/guo26s.html
    """

    def __init__(self):
        super().__init__()
        self.temperature_net = nn.Sequential(
            nn.Linear(1, 16), nn.ReLU(), nn.Linear(16, 16), nn.ReLU(), nn.Linear(16, 1),
        )
        self.register_buffer("margin_mean", torch.zeros(1))
        self.register_buffer("margin_std", torch.ones(1))
        self.register_buffer("bin_centers", (torch.arange(15) + 0.5) / 15, persistent=False)

    @staticmethod
    def _margins(logits):
        top_two = logits.topk(2, dim=1).values
        return top_two[:, :1] - top_two[:, 1:]

    def _temperatures(self, margins):
        # The network runs in its parameter dtype (float64 logits keep their precision elsewhere), the
        # temperatures come back in the margin dtype
        normalized = (margins - self.margin_mean) / self.margin_std
        net_dtype = self.temperature_net[0].weight.dtype
        return (0.1 + F.softplus(self.temperature_net(normalized.to(net_dtype)))).to(margins.dtype)

    def temperatures(self, logits):
        """Return one positive temperature per example."""
        return self._temperatures(self._margins(as_logits(logits))).squeeze(1)

    def forward(self, logits):
        logits = as_logits(logits)
        return logits / self.temperatures(logits).unsqueeze(1)

    def _charbonnier_soft_ece(self, confidence, correct):
        # Gaussian soft membership in fixed confidence bins. Use the summed
        # residual in each bin so that bins of zero mass need no special case.
        distances = (confidence[:, None] - self.bin_centers) / 0.05
        membership = torch.softmax(-0.5 * distances.square(), dim=1)
        mass = membership.sum(0)
        residual = (membership * (confidence - correct)[:, None]).sum(0)
        return torch.linalg.vector_norm(torch.stack((residual, 1e-3 * mass)), dim=0).sum() / len(correct)

    def fit(self, logits, targets, max_iter=2000):
        """Fit the margin-to-temperature network on held-out predictions."""
        if max_iter < 1:
            raise ValueError("max_iter must be positive")
        logits = as_logits(logits.detach()).to(self.margin_mean.device)
        targets = targets.reshape(-1).to(logits.device)
        if not len(logits) or len(targets) != len(logits):
            raise ValueError("SMART requires matching, nonempty logits and targets")
        targets = _integer_targets(targets, logits.shape[1])
        if not torch.isfinite(logits).all():
            raise ValueError("SMART requires finite logits")
        margins = self._margins(logits)
        self.margin_mean.copy_(margins.mean())
        self.margin_std.copy_(margins.std(unbiased=False).clamp_min(1e-8))
        correct = logits.argmax(dim=1).eq(targets).to(logits.dtype)
        centered = logits - logits.amax(dim=1, keepdim=True)
        optimizer = torch.optim.Adam(self.parameters(), lr=5e-3)
        best_loss = float("inf")
        best_weights = deepcopy(self.temperature_net.state_dict())
        best_step = 0
        for step in range(max_iter + 1):
            temperature = self._temperatures(margins)
            confidence = (centered / temperature).exp().sum(dim=1).reciprocal()
            loss = self._charbonnier_soft_ece(confidence, correct)
            if loss.item() < best_loss - 1e-4:
                best_loss = loss.item()
                best_weights = deepcopy(self.temperature_net.state_dict())
                best_step = step
            if step == max_iter or step - best_step >= 200:
                break
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        self.temperature_net.load_state_dict(best_weights)
        return self

    @torch.no_grad()
    def predict_proba(self, scores, from_proba=False):
        logits = _scores_to_logits(scores, from_proba).to(self.margin_mean.device)
        return self(logits).softmax(dim=1).cpu().numpy()


class TemperatureScaledModel(nn.Module):
    """Wrap a classifier with a fitted logit temperature scaler."""

    def __init__(self, model: nn.Module, scaler: TemperatureScaler | SMARTScaler):
        super().__init__()
        self.model = model
        self.scaler = scaler

    def forward(self, *args, **kwargs):
        return self.scaler(self.model(*args, **kwargs))


def fit_temperature(model, data_loader, device) -> TemperatureScaledModel:
    """Temperature scaling of a model on a held out data loader, e.g. the validation set."""
    logits, targets = predict_logits(model, data_loader, device)
    scaler = TemperatureScaler().fit(logits, targets)
    return TemperatureScaledModel(model, scaler.to(device))


def fit_smart(model, data_loader, device) -> TemperatureScaledModel:
    """Fit SMART using the model predictions on a held-out loader."""
    logits, targets = predict_logits(model, data_loader, device)
    scaler = SMARTScaler().to(device).fit(logits, targets)
    return TemperatureScaledModel(model, scaler)


def _scores_to_logits(scores, from_proba: bool) -> torch.Tensor:
    """Float tensor of scores, or of log probabilities clipped at 1e-12 as a log(0) logit makes NaN gradients."""
    scores = np.asarray(scores, dtype=np.float64)
    if from_proba:
        scores = np.log(np.clip(scores, 1e-12, None))
    return torch.from_numpy(scores).float()


def _class_indices(y_true, classes=None) -> np.ndarray:
    """Target class indices, from the labels of classes (e.g. classes_ of a scikit-learn model) if given."""
    y_true = np.asarray(y_true).reshape(-1)
    if classes is None:
        if np.issubdtype(y_true.dtype, np.floating):
            # A binary classifier's float 0.0 / 1.0 targets are class indices once whole; fractional ones are not
            if not np.isfinite(y_true).all() or not (y_true == np.round(y_true)).all():
                raise ValueError("y_true has to contain class indices (whole numbers, fractional values are "
                                 "rejected), or give the classes labels of the columns")
            return y_true.astype(np.int64)
        if not np.issubdtype(y_true.dtype, np.integer):
            raise ValueError("y_true has to contain class indices, or give the classes labels of the columns")
        return y_true
    index = {cls: ix for ix, cls in enumerate(np.asarray(classes).tolist())}
    unknown = set(y_true.tolist()) - index.keys()
    if unknown:
        raise ValueError("Labels {} of y_true are not in classes".format(sorted(unknown, key=str)))
    return np.array([index[cls] for cls in y_true.tolist()])


def fit_temperature_from_scores(
    scores, y_true, classes=None, from_proba: bool = False, max_iter: int = 100
) -> TemperatureScaler:
    """
    Temperature scaling of any model from its outputs on a held out set, e.g. a scikit-learn classifier.
    Use the scaler predict_proba method on the outputs of new data to get the scaled probabilities.
    :param scores: logits of shape (num_examples, num_classes), or binary logits of shape (num_examples,)
        as decision_function of a binary classifier, see metrics.as_logits.
    :param y_true: target class indices, or labels if classes is given.
    :param classes: labels of the score columns, e.g. the classes_ of a scikit-learn classifier.
    :param from_proba: scores are probabilities (predict_proba), their log is used as logits.
    """
    targets = torch.from_numpy(_class_indices(y_true, classes)).long()
    return TemperatureScaler().fit(_scores_to_logits(scores, from_proba), targets, max_iter=max_iter)


def fit_smart_from_scores(scores, y_true, classes=None, from_proba=False, max_iter=2000) -> SMARTScaler:
    """Fit SMART on held-out scores with the same input convention as fit_temperature_from_scores."""
    targets = torch.from_numpy(_class_indices(y_true, classes)).long()
    return SMARTScaler().fit(_scores_to_logits(scores, from_proba), targets, max_iter=max_iter)


def _binned_calibration_error(confidences, correct, n_bins, adaptive):
    """
    Weighted mean of |accuracy - confidence| over bins of equal width, or of equal size if adaptive.
    :returns: the error, the maximum bin error and the (mean confidence, accuracy, count) of each non empty bin.
    """
    order = np.argsort(confidences, kind="stable")
    confidences, correct = confidences[order], correct[order]
    if adaptive:
        bins = np.array_split(np.arange(len(confidences)), n_bins)
    else:
        # Bins (lower, upper], confidences of 0 are in the first one
        edges = np.searchsorted(confidences, np.linspace(0, 1, n_bins + 1)[1:-1], side="right")
        bins = np.split(np.arange(len(confidences)), edges)
    error, max_error, stats = 0.0, 0.0, []
    for idx in bins:
        if len(idx) == 0:
            continue
        conf, acc = confidences[idx].mean(), correct[idx].mean()
        error += len(idx) * abs(acc - conf)
        max_error = max(max_error, abs(acc - conf))
        stats.append((conf, acc, len(idx)))
    return error / len(confidences), max_error, stats


def calibration_metrics(y_true, y_prob, n_bins: int = 15, classes=None) -> dict:
    """
    Calibration of class probabilities.
    :param y_true: target class indices, or labels if classes is given.
    :param y_prob: class probabilities (num_examples, num_classes).
    :param n_bins: number of confidence bins, 15 as in Guo et al.
    :param classes: labels of the y_prob columns, e.g. the classes_ of a scikit-learn classifier.
    :returns: dict of
        ece          : expected calibration error of the top label confidence, bins of equal width.
        adaptive_ece : same with bins of equal size, less biased when most confidences are close to 1.
        classwise_ece: mean over classes of the ECE of each class probability (bins of equal width).
        mce          : maximum calibration error, largest gap of an ece bin.
        brier        : multiclass Brier score, mean squared distance between probabilities and one hot targets.
        nll          : negative log likelihood (log loss).
        confidence   : mean top label confidence, compared to
        accuracy     : the accuracy, a larger confidence being over confidence.
        bins         : (mean confidence, accuracy, count) of each non empty ece bin, for reliability diagrams.
        n_bins       : number of ece bins.
    """
    y_true = _class_indices(y_true, classes)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    if y_prob.ndim != 2:
        raise ValueError(f"y_prob must be a 2-D array of class probabilities, got shape {y_prob.shape}")
    n, n_classes = y_prob.shape
    if len(y_true) != n:
        raise ValueError(f"calibration_metrics requires exactly {n} targets, one per probability row, "
                         f"got {len(y_true)}")
    if n and (y_true.min() < 0 or y_true.max() >= n_classes):
        raise ValueError(f"target class indices must be in [0, {n_classes}), values out of range are invalid")
    confidences, predictions = y_prob.max(axis=1), y_prob.argmax(axis=1)
    correct = (predictions == y_true).astype(np.float64)
    # Only the (n, n_classes) one-hot actually needed, never a square identity indexed by the targets
    one_hot = np.zeros((n, n_classes), dtype=np.float64)
    if n:
        one_hot[np.arange(n), y_true] = 1.0

    ece, mce, bins = _binned_calibration_error(confidences, correct, n_bins, adaptive=False)
    adaptive_ece, _, _ = _binned_calibration_error(confidences, correct, n_bins, adaptive=True)
    classwise_ece = np.mean([
        _binned_calibration_error(y_prob[:, c], one_hot[:, c], n_bins, adaptive=False)[0]
        for c in range(n_classes)
    ])
    return {
        "ece": ece,
        "adaptive_ece": adaptive_ece,
        "classwise_ece": float(classwise_ece),
        "mce": mce,
        "brier": float(((y_prob - one_hot) ** 2).sum(axis=1).mean()),
        "nll": float(-np.log(np.clip(y_prob[np.arange(n), y_true], 1e-12, None)).mean()),
        "confidence": float(confidences.mean()),
        "accuracy": float(correct.mean()),
        "bins": bins,
        "n_bins": n_bins,
    }


def evaluate_calibration(model, data_loader, device, n_bins: int = 15) -> dict:
    """
    calibration_metrics of the model predictions on a data loader, on the probabilities that evaluate reports:
    model.predict_proba when the model defines it (e.g. a modified Huber LinearSVM), else the softmax.
    """
    targets, _, probs = predict(model, data_loader, device)
    return calibration_metrics(targets, probs, n_bins)


def log_calibration(results: dict, title: str) -> None:
    logger.info(title)
    for key in ("ece", "adaptive_ece", "classwise_ece", "mce", "brier", "nll", "confidence", "accuracy"):
        logger.info("   {:<14}: {:.6f}".format(key, results[key]))


def plot_reliability_diagram(results: dict | list, labels=None, ax=None, show=False, output_path=None):
    """
    Reliability diagram: accuracy against mean confidence of each bin, the diagonal being perfect calibration.
    The marker areas are proportional to the bin counts, and a new figure has a histogram of the confidences
    below, as most predictions of text classifiers have a confidence close to 1.
    :param results: calibration_metrics results, or a list of them to compare (e.g. before / after scaling).
    :param labels: legend label of each results.
    :param ax: matplotlib axes to draw the diagram on, without histogram, a new figure otherwise.
    :param show: show the new figure, see utils.plotting.plot_axes.
    :param output_path: optional image file path, its extension gives the format.
    :returns: the axes of the diagram.
    """
    results = [results] if isinstance(results, dict) else list(results)
    labels = labels or [None] * len(results)
    new_figure = ax is None
    subplots_kw = dict(nrows=2, sharex=True, gridspec_kw={"height_ratios": [3, 1]}) if new_figure else {}
    with plot_axes(ax, show=show, output_path=output_path, **subplots_kw) as axes:
        ax, hist_ax = axes if new_figure else (axes, None)
        if new_figure:
            ax.figure.set_size_inches(5.2, 6.4)
            ax.grid(axis="x")
        ax.plot([0, 1], [0, 1], color=INK_SECONDARY, linewidth=1.2, linestyle=(0, (5, 3)), zorder=1.5,
                label="perfect calibration")
        ax.text(0.03, 0.06, "perfect calibration", rotation=45, rotation_mode="anchor", fontsize=9,
                color=INK_SECONDARY, transform_rotates_text=True)
        for i, (res, label) in enumerate(zip(results, labels, strict=False)):
            color = SERIES_COLORS[i % len(SERIES_COLORS)]
            conf, acc, count = (np.array(v) for v in zip(*res["bins"], strict=True)) if res["bins"] else ([], [], [])
            text = "ECE {:.4f}".format(res["ece"])
            ax.plot(conf, acc, color=color, label="{} ({})".format(label, text) if label else text)
            share = np.asarray(count, dtype=float) / max(sum(count), 1)
            # Marker area follows the bin count; the surface ring keeps overlapping markers readable, and markers
            # near confidence 1 are drawn whole rather than cut at the frame
            ax.scatter(conf, acc, s=16 + 260 * share, color=color, edgecolors=SURFACE, linewidths=1.2,
                       zorder=3, clip_on=False)
            if hist_ax is not None:
                # Bins are (lower, upper], the mean confidence of a bin lies in it. Outlined steps, not
                # overlapping translucent bars, so several results stay readable
                n_bins = res["n_bins"]
                index = np.clip(np.ceil(np.asarray(conf) * n_bins).astype(int) - 1, 0, n_bins - 1)
                per_bin = np.zeros(n_bins)
                np.add.at(per_bin, index, share)
                hist_ax.stairs(per_bin, np.linspace(0, 1, n_bins + 1), color=color, linewidth=1.5,
                               fill=False, baseline=0)
                hist_ax.stairs(per_bin, np.linspace(0, 1, n_bins + 1), color=color, alpha=0.10, fill=True)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_ylabel("Accuracy")
        ax.set_title("Reliability diagram", pad=30)
        # Above the plot: inside it, the legend would cover bins of underconfident models
        handles, names = ax.get_legend_handles_labels()
        series = [(h, n) for h, n in zip(handles, names, strict=True) if n != "perfect calibration"]
        if series:
            ax.legend(*zip(*series, strict=True), loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, borderaxespad=0.2,
                      handlelength=1.5, columnspacing=1.2)
        if hist_ax is not None:
            hist_ax.set_xlabel("Confidence")
            hist_ax.set_ylabel("Predictions")
            percent_axis(hist_ax.yaxis)
            hist_ax.set_ylim(bottom=0)
            hist_ax.grid(axis="x")
        else:
            ax.set_xlabel("Confidence")
    return ax
