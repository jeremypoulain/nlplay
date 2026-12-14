"""
Masked first order linear recurrence h_t = a_t * h_{t-1} + b_t, the scan shared by QRNN, minGRU and minLSTM.

Padding positions get a = 1 and b = 0, so the state passes through them unchanged and the padding side
(pre, post or mixed) does not change the state at the real tokens.
"""
import math

import torch
from torch.autograd.function import once_differentiable

SCAN_METHODS = ("sequential", "log")


def masked_affine_scan(
    a: torch.Tensor,
    b: torch.Tensor,
    mask: torch.Tensor | None = None,
    h0: torch.Tensor | None = None,
    reverse: bool = False,
    method: str = "sequential",
    nonnegative: bool = False,
) -> torch.Tensor:
    """
    :param a: decays of shape (batch, seq_len, dim), in [0, 1] for the "log" method.
    :param b: inputs of shape (batch, seq_len, dim).
    :param mask: boolean mask of shape (batch, seq_len), True for real tokens, None if there is no padding.
    :param h0: initial state of shape (batch, dim), zeros if None.
    :param reverse: run from the last step to the first, for the backward direction.
    :param method: "sequential" loops over the steps, "log" computes every step at once in log space.
    :param nonnegative: b is known to be >= 0 (e.g. minGRU), so the "log" method runs one stream in the
        forward instead of two. Negative values of b are then treated as 0, without a check.
    :returns: states of shape (batch, seq_len, dim). Padding positions hold the state carried through them.
    """
    if method not in SCAN_METHODS:
        raise ValueError(f"method must be one of {SCAN_METHODS}, got {method!r}")
    if b.size(1) == 0:
        # No step, no state: the loop and the h0 folding below need at least one step
        return torch.zeros_like(b)
    if mask is not None:
        mask = mask.unsqueeze(2)
        a = torch.where(mask, a, torch.ones_like(a))
        b = torch.where(mask, b, torch.zeros_like(b))
    if reverse:
        a, b = a.flip(1), b.flip(1)
    if h0 is not None:
        # h_1 = a_1 * h0 + b_1, so the initial state folds into the first input
        b = torch.cat([(a[:, 0] * h0 + b[:, 0]).unsqueeze(1), b[:, 1:]], dim=1)

    if method == "sequential":
        h = _sequential_scan(a, b)
    else:
        # Folding a negative h0 into b can make it negative, which the one-stream path would drop:
        # run the signed pair of streams then (a nonnegative h0 keeps the optimization)
        signed = nonnegative and h0 is not None and bool((h0 < 0).any())
        h = _LogScan.apply(a, b, nonnegative and not signed)
    return h.flip(1) if reverse else h


def _sequential_scan(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    h_t = torch.zeros_like(b[:, 0])
    h = []
    for t in range(b.size(1)):
        h_t = a[:, t] * h_t + b[:, t]
        h.append(h_t)
    return torch.stack(h, dim=1)


def _log_scan(a: torch.Tensor, b: torch.Tensor, nonnegative: bool = False) -> torch.Tensor:
    """
    h_t = sum_{s <= t} (a_{s+1} ... a_t) b_s = exp(A_t) * sum_{s <= t} exp(log b_s - A_s), with A_t the
    cumulative sum of log a. b is split into b+ - b- so that each part has a log, and the sums over s
    are logcumsumexp. With nonnegative, b- is known to be 0 and its stream is skipped.
    """
    dtype = a.dtype
    if dtype in (torch.float16, torch.bfloat16):
        a, b = a.float(), b.float()
    tiny = torch.finfo(a.dtype).tiny
    # A finite log of zero whose exp underflows to 0: -inf would give NaN gradients in logcumsumexp
    # over a prefix with no nonzero input, and log(0) an infinite one
    log_zero = 2 * math.log(tiny)

    log_a = torch.log(a.clamp(min=tiny))
    cum_log_a = torch.cumsum(log_a, dim=1)
    abs_b = b.abs()
    nonzero = abs_b > 0
    log_abs_b = torch.log(torch.where(nonzero, abs_b, torch.ones_like(abs_b)))
    log_b_pos = torch.where(b > 0, log_abs_b, log_zero)

    h_pos = torch.exp(cum_log_a + torch.logcumsumexp(log_b_pos - cum_log_a, dim=1))
    if nonnegative:
        return h_pos.to(dtype)
    log_b_neg = torch.where(b < 0, log_abs_b, log_zero)
    h_neg = torch.exp(cum_log_a + torch.logcumsumexp(log_b_neg - cum_log_a, dim=1))
    return (h_pos - h_neg).to(dtype)


class _LogScan(torch.autograd.Function):
    """
    Log space scan with the exact gradients. Differentiating through the logs would lose the gradient at
    b = 0, where log |b| is cut, and lose precision on a near 0, where the gradient of log a is 1 / a.
    """

    @staticmethod
    def forward(ctx, a, b, nonnegative=False):
        h = _log_scan(a, b, nonnegative)
        ctx.save_for_backward(a, h)
        return h

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_h):
        a, h = ctx.saved_tensors
        # dL/db_t = dL/dh_t + a_{t+1} * dL/db_{t+1}, the same scan run from the last step. dL/dh has
        # both signs, so the backward always runs both streams
        a_next = torch.cat([a[:, 1:], torch.ones_like(a[:, :1])], dim=1)
        grad_b = _log_scan(a_next.flip(1), grad_h.flip(1)).flip(1)
        h_prev = torch.cat([torch.zeros_like(h[:, :1]), h[:, :-1]], dim=1)
        return grad_b * h_prev, grad_b, None
