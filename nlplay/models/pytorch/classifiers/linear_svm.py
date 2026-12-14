"""
Title    : Large-Scale Machine Learning with Stochastic Gradient Descent - 2010
Authors  : Léon Bottou
Papers   : https://leon.bottou.org/publications/pdf/compstat-2010.pdf
Source   : https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/linear_model/_sgd_fast.pyx.tp

Note     : Linear classifier on sparse features (e.g. TF-IDF), the PyTorch counterpart of the sklearn
           SGDClassifier. Train LinearSVM with OneVsRestLoss(reduction="sum") and LinearSGD, which follows
           the sklearn update rules:
           - the weights are stored as scale * weight, so the L2 decay of every weight is one multiplication
             of scale, and each step only updates the rows of the features present in the batch;
           - L1 is the cumulative truncated gradient of Tsuruoka et al. (2009), applied lazily to the rows of
             the batch, and elasticnet combines both;
           - "optimal", "invscaling" and "constant" learning rates counted in samples, the intercept learning
             slower by intercept_decay, optional averaging (ASGD).
           With batch_size=1, shuffle=False and float64, the weights match sklearn, except with averaging and
           L1: sklearn averages lazily and leaves the L1 truncation out of the correction, so its average counts
           each truncation over the whole averaging window, here it is the mean of the weights after each
           sample. With minibatches, the step sums the gradients of the batch, computed at the same weights,
           which behaves like as many consecutive steps while the rate is small, and the average counts the
           weights after the batch once per sample of the batch. The average is dense, one pass over the weights
           per step.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from nlplay.models.pytorch.losses import ModifiedHuberLoss

PENALTIES = ("l2", "l1", "elasticnet", None)
LEARNING_RATES = ("optimal", "invscaling", "constant")
PROBABILITIES = ("softmax", "modified_huber", "log_loss")


class LinearSVM(nn.Module):
    def __init__(self, num_features: int, num_classes: int, fit_intercept: bool = True, probability: str = "softmax"):
        """
        :param num_features: number of input features, e.g. the vectorizer vocabulary size.
        :param num_classes: number of classes, one weight column for 2 classes as in sklearn, one per class
            (One-vs-Rest) otherwise.
        :param fit_intercept: learn a bias per column.
        :param probability: class probabilities of the evaluation metrics, "softmax" of the scores, or the sklearn
            predict_proba of "modified_huber" (clipped and normalized scores) or "log_loss" (normalized One-vs-Rest
            sigmoids). The hinge losses have no probabilities in sklearn, calibrate the scores instead.
        """
        super(LinearSVM, self).__init__()
        if probability not in PROBABILITIES:
            raise ValueError(f"probability must be one of {PROBABILITIES}, got {probability!r}")
        self.probability = probability
        self.num_features = num_features
        self.num_classes = num_classes
        columns = 1 if num_classes == 2 else num_classes
        self.weight = nn.Parameter(torch.zeros(num_features, columns))
        self.bias = nn.Parameter(torch.zeros(columns)) if fit_intercept else None
        # The weights are scale * weight, the L2 decay only changes scale
        self.register_buffer("scale", torch.ones(columns))
        # Samples forwarded since the last optimizer step, the learning rate schedules count samples
        self.last_batch_size = 0

    @property
    def coef(self) -> torch.Tensor:
        """Weights of shape (columns, num_features), as sklearn coef_."""
        return (self.weight * self.scale).T.detach()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        :param x: features of shape (batch, num_features), a sparse CSR tensor (e.g. from SparseCSRDataset)
            or a dense one.
        :returns: raw scores of shape (batch, 1) for 2 classes, (batch, num_classes) otherwise.
        """
        if self.training:
            # Accumulate: gradient accumulation forwards several batches before one step
            self.last_batch_size += x.size(0)
        if x.layout == torch.sparse_csr:
            # A weighted sum of the weight rows of each sample, whose gradient only holds these rows
            scores = F.embedding_bag(x.col_indices(), self.weight, x.crow_indices(), mode="sum", sparse=True,
                                     per_sample_weights=x.values(), include_last_offset=True)
        else:
            scores = x @ self.weight
        scores = scores * self.scale
        return scores if self.bias is None else scores + self.bias

    def predict_proba(self, logits: torch.Tensor) -> torch.Tensor:
        """
        :param logits: scores as metrics.as_logits returns them, (0, z) for a binary score z.
        :returns: class probabilities of shape (batch, num_classes), see probability.
        """
        scores = logits[:, 1:] if self.num_classes == 2 else logits
        if self.probability == "modified_huber":
            return ModifiedHuberLoss.predict_proba(scores)
        if self.probability == "log_loss" and self.num_classes > 2:
            return torch.softmax(F.logsigmoid(scores), dim=1)
        # the softmax of (0, z) is the sigmoid of z, the binary log_loss probability
        return torch.softmax(logits, dim=1)


class LinearSGD(torch.optim.Optimizer):
    """
    SGD of the sklearn SGDClassifier for a LinearSVM, with l2, l1 or elasticnet regularization. Use the loss
    with reduction="sum". The trainer calls train() and eval(), which swap the averaged weights in for the
    evaluation when average is set.
    """

    def __init__(
        self,
        model: LinearSVM,
        alpha: float = 1e-4,
        penalty: str | None = "l2",
        l1_ratio: float = 0.15,
        learning_rate: str = "optimal",
        eta0: float = 0.01,
        power_t: float = 0.5,
        intercept_decay: float = 0.01,
        average: bool | int = False,
    ):
        """
        :param model: LinearSVM to train.
        :param alpha: regularization strength, also sets the "optimal" learning rate.
        :param penalty: "l2", "l1", "elasticnet" or None.
        :param l1_ratio: share of L1 in elasticnet, 0 is L2 and 1 is L1.
        :param learning_rate: "optimal" 1 / (alpha * (t0 + t)), "invscaling" eta0 / t^power_t or "constant"
            eta0, with t the number of samples seen.
        :param eta0: initial learning rate of "invscaling" and "constant", the lr of the param group, so that
            schedulers and the LR finder can change it. "optimal" ignores it.
        :param power_t: exponent of "invscaling".
        :param intercept_decay: factor of the intercept learning rate, sklearn uses 0.01 for sparse inputs and
            1.0 for dense ones.
        :param average: average the weights over the steps (ASGD), True from the first sample, an int from
            that number of samples.
        """
        if penalty not in PENALTIES:
            raise ValueError(f"penalty must be one of {PENALTIES}, got {penalty!r}")
        if learning_rate not in LEARNING_RATES:
            raise ValueError(f"learning_rate must be one of {LEARNING_RATES}, got {learning_rate!r}")
        if not 0.0 <= l1_ratio <= 1.0:
            raise ValueError("l1_ratio must be in [0, 1]")
        if not math.isfinite(alpha) or alpha < 0:
            raise ValueError("alpha must be finite and non-negative")
        if learning_rate != "optimal" and (not math.isfinite(eta0) or eta0 <= 0):
            raise ValueError("eta0 must be finite and positive")
        params = [model.weight] + ([model.bias] if model.bias is not None else [])
        super(LinearSGD, self).__init__(params, dict(lr=eta0))
        self.model = model
        self.alpha = alpha
        self.penalty = penalty
        self.l1_ratio = {"l2": 0.0, "l1": 1.0, "elasticnet": l1_ratio, None: 0.0}[penalty]
        self.learning_rate = learning_rate
        self.power_t = power_t
        self.intercept_decay = intercept_decay
        self.average = int(average)

        if learning_rate == "optimal":
            if alpha <= 0:
                raise ValueError("alpha must be > 0 with the optimal learning rate, which is 1 / (alpha * t)")
            # Initial rate, as sklearn: typw / max(1, dloss(p=-typw, y=1)), and the gradient of every
            # classification loss is negative there
            typw = math.sqrt(1.0 / math.sqrt(alpha))
            self.optimal_init = 1.0 / (typw * alpha)
        self._averaged = False

    def _init_state(self):
        # At the first step rather than in __init__, the trainer moves the model to its device after
        model = self.model
        state = self.state[model.weight]
        state["t"] = 1.0
        state["min_scale"] = model.scale.min().item()
        if self.l1_ratio > 0:
            # u: total L1 penalty each weight should have received, q: the penalty it received
            state["u"] = torch.zeros_like(model.scale)
            state["q"] = torch.zeros_like(model.weight)
        if self.average:
            state["average_weight"] = torch.zeros_like(model.weight)
            if model.bias is not None:
                state["average_bias"] = torch.zeros_like(model.bias)

    def _eta(self, t: float, eta0: float) -> float:
        if self.learning_rate == "optimal":
            return 1.0 / (self.alpha * (self.optimal_init + t - 1))
        if self.learning_rate == "invscaling":
            return eta0 / t ** self.power_t
        return eta0

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        state = self.state[self.model.weight]
        self._averaged = "standard_weight" in state
        if self._averaged:
            self._averaged_version = self.model.weight._version

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        if self._averaged:
            raise RuntimeError("call train() before stepping, the averaged weights are swapped in")

        model = self.model
        weight, bias, scale = model.weight, model.bias, model.scale
        if not self.state[weight]:
            self._init_state()
        state = self.state[weight]
        batch_size = model.last_batch_size
        if batch_size < 1:
            raise RuntimeError("LinearSGD steps after a forward of the model in train mode, which gives the batch size")
        # Consumed: a step without a new training forward would count a stale batch
        model.last_batch_size = 0
        t = state["t"]
        eta = self._eta(t, self.param_groups[0]["lr"])

        # The forward multiplies the weights by scale, so their gradient is scale times the gradient of the real
        # weights, and the update of the real weights is divided by the scale after the decay
        forward_scale = scale.clone()
        # L2 decay of every weight, before the update as in sklearn, never below zero
        if self.penalty is not None and self.l1_ratio < 1:
            decay = max(0.0, 1.0 - (1.0 - self.l1_ratio) * eta * self.alpha) ** batch_size
            if "min_scale" not in state:
                state["min_scale"] = scale.min().item()
            state["min_scale"] *= decay
            if state["min_scale"] < max(1e-9, torch.finfo(weight.dtype).tiny):
                if decay == 0:
                    weight.zero_()
                else:
                    weight.mul_(scale * decay)
                scale.fill_(1)
                state["min_scale"] = 1.0
            else:
                scale.mul_(decay)

        rows = None
        if weight.grad is not None:
            grad = weight.grad
            if grad.is_sparse:
                grad = grad.coalesce()
                rows = grad.indices()[0]
                weight.index_add_(0, rows, grad.values().div(forward_scale) * (-eta / scale))
            else:
                weight.add_(grad.div(forward_scale) * (-eta / scale))
        if bias is not None and bias.grad is not None:
            bias.add_(bias.grad, alpha=-eta * self.intercept_decay)

        if self.l1_ratio > 0:
            state["u"].add_(self.l1_ratio * eta * self.alpha * batch_size)
            self._l1_penalty(rows)

        if self.average and self.average <= t + batch_size - 1:
            # Running mean of the weights after each sample: the batch counts as its samples since `average`
            first = max(t, self.average) - self.average + 1
            count = t + batch_size - max(t, self.average)
            rate = count / (first + count - 1)
            state["average_weight"].lerp_(weight * scale, rate)
            if bias is not None:
                state["average_bias"].lerp_(bias, rate)

        state["t"] = t + batch_size
        return loss

    def _l1_penalty(self, rows):
        """
        Cumulative truncated gradient on the rows of the batch, all rows for dense gradients: each weight
        moves toward zero by the penalty it has not received yet, without crossing zero.
        """
        weight, scale = self.model.weight, self.model.scale
        state = self.state[weight]
        u, q = state["u"], state["q"]
        w = weight if rows is None else weight[rows]
        q_rows = q if rows is None else q[rows]
        real = w * scale
        truncated = torch.where(
            real > 0,
            torch.clamp(w - (u + q_rows) / scale, min=0.0),
            torch.where(real < 0, torch.clamp(w + (u - q_rows) / scale, max=0.0), w),
        )
        q_rows = q_rows + scale * (truncated - w)
        if rows is None:
            weight.copy_(truncated)
            q.copy_(q_rows)
        else:
            weight[rows] = truncated
            q[rows] = q_rows

    @torch.no_grad()
    def eval(self):
        """Swap the averaged weights in, for the evaluation."""
        state = self.state[self.model.weight]
        if not self.average or self._averaged or state.get("t", 1.0) <= self.average:
            return
        model = self.model
        state["standard_weight"], state["standard_scale"] = model.weight.clone(), model.scale.clone()
        model.weight.copy_(state["average_weight"])
        model.scale.fill_(1.0)
        if model.bias is not None:
            state["standard_bias"] = model.bias.clone()
            model.bias.copy_(state["average_bias"])
        self._averaged = True
        # A later in place change of the weights, e.g. the trainer restoring a checkpoint, bumps the version
        self._averaged_version = model.weight._version

    @torch.no_grad()
    def train(self):
        """Swap the trained weights back in."""
        if not self._averaged:
            return
        model, state = self.model, self.state[self.model.weight]
        standard = [state.pop("standard_weight"), state.pop("standard_scale"), state.pop("standard_bias", None)]
        self._averaged = False
        if model.weight._version != self._averaged_version:
            # The weights were replaced since eval (e.g. the best checkpoint), keep them rather than the stale
            # ones, and restart the averaging and sample history built from the replaced weights
            state.pop("min_scale", None)
            if "average_weight" in state:
                state["average_weight"].zero_()
            if "average_bias" in state:
                state["average_bias"].zero_()
            if "u" in state:
                state["u"].zero_()
            if "q" in state:
                state["q"].zero_()
            state["t"] = 1.0
            return
        model.weight.copy_(standard[0])
        model.scale.copy_(standard[1])
        if model.bias is not None:
            model.bias.copy_(standard[2])
