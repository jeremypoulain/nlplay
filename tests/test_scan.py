import pytest
import torch

from nlplay.models.pytorch.layers.scan import masked_affine_scan

devices = ["cpu"] + ([pytest.param("cuda", marks=pytest.mark.gpu)] if torch.cuda.is_available() else [])


def naive_scan(a, b, h0=None):
    """h_t = a_t * h_{t-1} + b_t written for one sequence at a time, over its real tokens only."""
    h = torch.zeros_like(b[0]) if h0 is None else h0
    out = []
    for a_t, b_t in zip(a, b, strict=True):
        h = a_t * h + b_t
        out.append(h)
    return torch.stack(out)


def random_inputs(batch=3, seq_len=11, dim=4, dtype=torch.double, device="cpu", seed=0):
    g = torch.Generator().manual_seed(seed)
    a = torch.rand(batch, seq_len, dim, generator=g, dtype=dtype).to(device)
    b = torch.randn(batch, seq_len, dim, generator=g, dtype=dtype).to(device)
    return a, b


def mixed_mask(batch, seq_len, device="cpu"):
    # post padding, pre padding, a fully padded row, then no padding
    mask = torch.ones(batch, seq_len, dtype=torch.bool, device=device)
    mask[0, -4:] = False
    mask[1, :3] = False
    mask[2] = False
    return mask


@pytest.mark.parametrize("method", ["sequential", "log"])
def test_padding_is_skipped_whatever_the_side(method):
    a, b = random_inputs(batch=4)
    mask = mixed_mask(4, 11)
    h = masked_affine_scan(a, b, mask, method=method)
    for i in range(4):
        real = mask[i]
        if real.any():
            torch.testing.assert_close(h[i, real], naive_scan(a[i, real], b[i, real]))
    # post padding carries the last state, pre padding holds the initial one
    torch.testing.assert_close(h[0, -4:], h[0, -5:-4].expand(4, -1))
    torch.testing.assert_close(h[1, :3], torch.zeros_like(h[1, :3]))
    torch.testing.assert_close(h[2], torch.zeros_like(h[2]))


@pytest.mark.parametrize("method", ["sequential", "log"])
def test_initial_state_and_reverse(method):
    a, b = random_inputs(batch=2)
    h0 = torch.randn(2, 4, dtype=torch.double)
    mask = torch.ones(2, 11, dtype=torch.bool)
    mask[0, -3:] = False
    h = masked_affine_scan(a, b, mask, h0=h0, reverse=True, method=method)
    # reversed, post padding comes first and holds h0
    torch.testing.assert_close(h[0, -3:], h0[0].expand(3, -1))
    torch.testing.assert_close(h[0, :8], naive_scan(a[0, :8].flip(0), b[0, :8].flip(0), h0[0]).flip(0))
    torch.testing.assert_close(h[1], naive_scan(a[1].flip(0), b[1].flip(0), h0[1]).flip(0))


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("gates", ["uniform", "near_0", "near_1", "exact"])
def test_log_scan_matches_sequential(device, reverse, gates):
    a, b = random_inputs(batch=4, seq_len=40, dim=5, device=device)
    if gates == "near_0":
        a = a * 1e-6
    elif gates == "near_1":
        a = 1 - a * 1e-6
    elif gates == "exact":
        # a of exactly 0 and 1, b of exactly 0
        a = (a > 0.5).double()
        b = b.masked_fill(b.abs() < 0.5, 0.0)
    mask = mixed_mask(4, 40, device)
    h0 = torch.randn(4, 5, dtype=torch.double, device=device)
    inputs = [t.clone().requires_grad_() for t in (a, b, h0)]
    ref = [t.clone().requires_grad_() for t in (a, b, h0)]

    h = masked_affine_scan(*inputs[:2], mask, inputs[2], reverse, method="log")
    expected = masked_affine_scan(*ref[:2], mask, ref[2], reverse, method="sequential")
    torch.testing.assert_close(h, expected)

    grad = torch.randn_like(h)
    h.backward(grad)
    expected.backward(grad)
    for x, y, name in zip(inputs, ref, "a b h0".split(), strict=True):
        assert torch.isfinite(x.grad).all(), name
        torch.testing.assert_close(x.grad, y.grad, msg=lambda m, name=name: f"{name}: {m}")


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("reverse", [False, True])
def test_nonnegative_log_scan_matches_sequential(device, reverse):
    a, b = random_inputs(batch=4, seq_len=40, dim=5, device=device)
    # b >= 0, exact zeros included
    b = b.clamp(min=0)
    mask = mixed_mask(4, 40, device)
    h0 = torch.rand(4, 5, dtype=torch.double, device=device)
    inputs = [t.clone().requires_grad_() for t in (a, b, h0)]
    ref = [t.clone().requires_grad_() for t in (a, b, h0)]

    h = masked_affine_scan(*inputs[:2], mask, inputs[2], reverse, method="log", nonnegative=True)
    expected = masked_affine_scan(*ref[:2], mask, ref[2], reverse, method="sequential", nonnegative=True)
    torch.testing.assert_close(h, expected)

    grad = torch.randn_like(h)
    h.backward(grad)
    expected.backward(grad)
    for x, y, name in zip(inputs, ref, "a b h0".split(), strict=True):
        torch.testing.assert_close(x.grad, y.grad, msg=lambda m, name=name: f"{name}: {m}")


def test_nonnegative_scan_keeps_a_signed_initial_state():
    # nonnegative promises b >= 0, not h0: a negative h0 must decay instead of being dropped
    a = torch.full((1, 3, 1), 0.5)
    b = torch.zeros(1, 3, 1)
    h0 = torch.tensor([[-1.0]])
    h = masked_affine_scan(a, b, h0=h0, method="log", nonnegative=True)
    torch.testing.assert_close(h.flatten(), torch.tensor([-0.5, -0.25, -0.125]))
    torch.testing.assert_close(
        h, masked_affine_scan(a, b, h0=h0, method="sequential", nonnegative=True)
    )


def test_log_scan_float32_long_sequence():
    a, b = random_inputs(batch=2, seq_len=400, dim=8, dtype=torch.float32)
    a = 0.5 + 0.5 * a  # forget gates as QRNN zoneout makes them
    expected = masked_affine_scan(a.double(), b.double(), method="sequential")
    h = masked_affine_scan(a, b, method="log")
    torch.testing.assert_close(h.double(), expected, rtol=1e-4, atol=1e-4)


def test_invalid_method():
    a, b = random_inputs()
    with pytest.raises(ValueError):
        masked_affine_scan(a, b, method="parallel")


@pytest.mark.parametrize("method", ["sequential", "log"])
def test_masked_affine_scan_on_an_empty_sequence(method):
    a, b = torch.rand(2, 0, 3), torch.rand(2, 0, 3)
    assert masked_affine_scan(a, b, h0=torch.ones(2, 3), method=method).shape == (2, 0, 3)
