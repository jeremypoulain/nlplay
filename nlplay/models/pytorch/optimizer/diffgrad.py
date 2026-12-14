"""
diffGrad: Adam whose first moment is scaled, per element, by a friction coefficient that depends on the change
of the gradient between two steps.

Paper  : Dubey, Chakraborty, Roy, Mukherjee, Singh and Chaudhuri, "diffGrad: An Optimization Method for
         Convolutional Neural Networks", IEEE TNNLS 2019 - https://arxiv.org/abs/1909.11015
Written from the paper's update rule on top of the PyTorch Adam update. The version 1 and 2 coefficients are the
variants of Less Wright's implementation (Apache-2.0),
https://github.com/lessw2020/Best-Deep-Learning-Optimizers/tree/master/diffgrad.
"""

import math

import torch
from torch.optim.optimizer import Optimizer

from nlplay.models.pytorch.optimizer.validation import check_adam_hyperparameters

VERSIONS = (0, 1, 2)


def friction_coefficient(previous_grad: torch.Tensor, grad: torch.Tensor, version: int) -> torch.Tensor:
    """
    Per-element friction coefficient applied to the first moment.
    version 0, the paper: sigmoid(|g_{t-1} - g_t|), in [0.5, 1).
    version 1: sigmoid(g_{t-1} - g_t), in (0, 1).
    version 2: 9 * sigmoid(|g_{t-1} - g_t| / 2) - 4, in [0.5, 5).
    """
    change = previous_grad - grad
    if version == 0:
        return torch.sigmoid(change.abs())
    if version == 1:
        return torch.sigmoid(change)
    return 9.0 * torch.sigmoid(0.5 * change.abs()) - 4.0


class DiffGrad(Optimizer):
    """
    diffGrad (https://arxiv.org/abs/1909.11015): the Adam update with its bias-corrected first moment multiplied
    by friction_coefficient(previous gradient, gradient). The previous gradient is zero at the first step. Steps
    slow down where the gradient barely changes (close to an optimum) and keep Adam's speed where it changes fast.

    :param params: parameters or parameter groups to optimize.
    :param lr: learning rate.
    :param betas: decay rates of the first and second moment averages.
    :param eps: term added to the denominator for numerical stability, must be positive.
    :param version: friction coefficient, 0 for the paper's, 1 or 2 for the variants of friction_coefficient.
    :param weight_decay: L2 penalty added to the gradient.
    """

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, version=0, weight_decay=0):
        check_adam_hyperparameters(lr, betas, eps, weight_decay)
        if version not in VERSIONS:
            raise ValueError(f"Invalid diffGrad version: {version}")
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, version=version))
        self.version = version

    @torch.no_grad()
    def step(self, closure=None):
        """
        Performs a single optimization step.
        :param closure: optional callable that reevaluates the model and returns the loss.
        """
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            # Groups saved before the version was a group option use the optimizer's
            version = group.get("version", self.version)
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError("diffGrad does not support sparse gradients, use SparseAdam instead")

                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)
                    state["previous_grad"] = torch.zeros_like(p)
                state["step"] += 1
                exp_avg, exp_avg_sq = state["exp_avg"], state["exp_avg_sq"]

                if group["weight_decay"] != 0:
                    grad = grad.add(p, alpha=group["weight_decay"])

                exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
                friction = friction_coefficient(state["previous_grad"], grad, version)
                # A copy: the next backward may accumulate into p.grad in place
                state["previous_grad"] = grad.clone()

                bias_correction1 = 1 - beta1 ** state["step"]
                bias_correction2 = 1 - beta2 ** state["step"]
                step_size = group["lr"] * math.sqrt(bias_correction2) / bias_correction1
                denom = exp_avg_sq.sqrt().add_(group["eps"])
                p.addcdiv_(exp_avg * friction, denom, value=-step_size)

        return loss
