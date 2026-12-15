import numpy as np
import pytest
import torch

from nlplay.models.pytorch.classifiers.mingru import (
    MinGRUBlock, MinGRUBlockClassifier, MinGRUClassifier, MinGRULayer, g,
)
from nlplay.models.pytorch.layers.layers import SwiGLU


def paper_mingru(layer, x):
    """
    Reference minGRU written from the paper equations, one step at a time, both directions.
    :param layer: layer whose projection is split per direction and gate.
    :param x: inputs of shape (batch, seq_len, input_size).
    :returns: states of shape (batch, seq_len, output_size).
    """
    weights = layer.linear.weight.chunk(2 if layer.bidirectional else 1)
    biases = layer.linear.bias.chunk(2 if layer.bidirectional else 1)
    out = []
    for reverse, w, b in zip((False, True), weights, biases, strict=False):
        w_z, w_h = w.chunk(2)
        b_z, b_h = b.chunk(2)
        steps = range(x.size(1) - 1, -1, -1) if reverse else range(x.size(1))
        h = x.new_zeros(x.size(0), layer.hidden_size)
        states = [None] * x.size(1)
        for t in steps:
            z = torch.sigmoid(x[:, t] @ w_z.T + b_z)
            h_tilde = x[:, t] @ w_h.T + b_h
            h_tilde = torch.where(h_tilde >= 0, h_tilde + 0.5, torch.sigmoid(h_tilde))
            h = (1 - z) * h + z * h_tilde
            states[t] = h
        out.append(torch.stack(states, dim=1))
    return torch.cat(out, dim=2)


def test_g_is_positive_and_continuous():
    x = torch.tensor([-50.0, -1.0, -1e-7, 0.0, 1e-7, 3.0])
    y = g(x)
    assert (y > 0).all()
    torch.testing.assert_close(y[2:5], torch.full((3,), 0.5))


@pytest.mark.parametrize("scan", ["sequential", "log"])
@pytest.mark.parametrize("bidirectional", [False, True])
def test_layer_matches_paper_equations(scan, bidirectional):
    torch.manual_seed(0)
    layer = MinGRULayer(6, 5, bidirectional=bidirectional, scan=scan).double()
    x = torch.randn(3, 9, 6, dtype=torch.double, requires_grad=True)
    h = layer(x)
    expected = paper_mingru(layer, x)
    assert h.shape == (3, 9, layer.output_size)
    torch.testing.assert_close(h, expected)

    grad = torch.randn_like(h)
    params = [x, layer.linear.weight, layer.linear.bias]
    for got, want in zip(torch.autograd.grad(h, params, grad),
                         torch.autograd.grad(expected, params, grad), strict=True):
        torch.testing.assert_close(got, want)


@pytest.mark.parametrize("scan", ["sequential", "log"])
def test_saturated_gates_in_float32(scan):
    torch.manual_seed(0)
    layer = MinGRULayer(6, 5, scan=scan)
    with torch.no_grad():
        layer.linear.weight.mul_(30)
    x = torch.randn(2, 9, 6)
    reference = MinGRULayer(6, 5, scan="sequential").double()
    reference.load_state_dict(layer.state_dict())
    x64 = x.double().requires_grad_()
    x32 = x.clone().requires_grad_()
    h, expected = layer(x32), reference(x64)
    grad = torch.randn_like(expected)
    h.backward(grad.float())
    expected.backward(grad)
    scale = expected.abs().max()
    torch.testing.assert_close(h.double() / scale, expected / scale, rtol=0, atol=1e-5)
    torch.testing.assert_close(x32.grad.double(), x64.grad, rtol=1e-3, atol=1e-4 * x64.grad.abs().max().item())


@pytest.mark.parametrize("scan", ["sequential", "log"])
def test_a_saturated_update_keeps_the_history_gradient(scan):
    # z = sigmoid(20): 1 - z rounds to 0 in float32, sigmoid(-20) = 2e-9 does not
    layer = MinGRULayer(1, 1, scan=scan)
    with torch.no_grad():
        layer.linear.weight.copy_(torch.tensor([[0.0], [1.0]]))
        layer.linear.bias.copy_(torch.tensor([20.0, 0.0]))
    x = torch.ones(1, 2, 1, requires_grad=True)
    layer(x)[0, 1, 0].backward()
    # dh_1/dx_0 = (1 - z_1) * dh_0/dx_0, with dh_0/dx_0 = z_0 * g'(1) = z_0
    expected = torch.sigmoid(torch.tensor(-20.0)) * torch.sigmoid(torch.tensor(20.0))
    torch.testing.assert_close(x.grad[0, 0, 0], expected, rtol=1e-4, atol=0)


def test_float16_small_updates_accumulate_instead_of_rounding_to_zero():
    # Projections [-12, -6]: sigmoid(-12) * g(-6) is about 1.5e-8 per step, which rounds to 0
    # in float16 before accumulation; over 512 steps the state is about 7.75e-6
    layer = MinGRULayer(1, 1).half().eval()
    with torch.no_grad():
        layer.linear.weight.copy_(torch.tensor([[0.0], [1.0]], dtype=torch.float16))
        layer.linear.bias.copy_(torch.tensor([-12.0, -6.0], dtype=torch.float16))
    x = torch.zeros(1, 512, 1, dtype=torch.float16)
    with torch.no_grad():
        out = layer(x)
        assert out.dtype == torch.float16 and out[0, -1].item() > 0
        h = None
        for t in range(512):
            h = layer.step(x[:, t], h)
    assert h.dtype == torch.float32
    # Recompute the float64 recurrence: h = sigmoid(-k) * h + sigmoid(k) * g(-6), k = -12
    k = -12.0
    per_step = torch.sigmoid(torch.tensor(k, dtype=torch.float64)) * torch.sigmoid(
        torch.tensor(-6.0, dtype=torch.float64)
    )
    keep = torch.sigmoid(torch.tensor(-k, dtype=torch.float64))
    expected = per_step * (1 - keep**512) / (1 - keep)
    torch.testing.assert_close(h.double(), expected.reshape(1, 1), rtol=1e-4, atol=1e-9)
    assert out[0, -1].item() == pytest.approx(h.item(), rel=0.05)


def test_step_matches_the_parallel_scan():
    torch.manual_seed(0)
    layer = MinGRULayer(6, 5).double()
    x = torch.randn(3, 9, 6, dtype=torch.double)
    h, states = None, []
    for t in range(9):
        h = layer.step(x[:, t], h)
        states.append(h)
    torch.testing.assert_close(torch.stack(states, dim=1), layer(x))
    with pytest.raises(RuntimeError):
        MinGRULayer(6, 5, bidirectional=True).step(x[:, 0])


@pytest.mark.parametrize("scan", ["sequential", "log"])
@pytest.mark.parametrize("bidirectional", [False, True])
def test_classifier_ignores_padding_on_either_side(scan, bidirectional):
    torch.manual_seed(0)
    model = MinGRUClassifier(3, 50, 16, hidden_size=8, bidirectional=bidirectional, scan=scan).eval()
    x = torch.randint(1, 50, (4, 12))
    pad = torch.zeros(4, 7, dtype=torch.long)
    with torch.no_grad():
        expected = model(x)
        torch.testing.assert_close(model(torch.cat([x, pad], 1)), expected)
        torch.testing.assert_close(model(torch.cat([pad, x], 1)), expected)


def test_every_parameter_is_used():
    torch.manual_seed(0)
    model = MinGRUClassifier(2, 30, 8, hidden_size=5, num_layers=2)
    x = torch.randint(1, 30, (3, 7))
    x[0, 4:] = 0
    model(x).sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_invalid_scan():
    with pytest.raises(ValueError):
        MinGRUClassifier(2, 30, 8, scan="xx")


def test_swiglu_matches_its_definition():
    torch.manual_seed(0)
    ffn = SwiGLU(12)
    # 8 / 3 of 12 = 32, a multiple of 8
    assert ffn.hidden_size == 32
    x = torch.randn(2, 5, 12)
    w1, w3 = ffn.linear_in.weight.chunk(2)
    expected = (torch.nn.functional.silu(x @ w1.T) * (x @ w3.T)) @ ffn.linear_out.weight.T
    torch.testing.assert_close(ffn(x), expected)


def test_block_matches_its_definition():
    torch.manual_seed(0)
    block = MinGRUBlock(8, hidden_size=6, ffn_size=16, dropout=0.0).double()
    x = torch.randn(3, 7, 8, dtype=torch.double)
    mask = torch.ones(3, 7, dtype=torch.bool)
    mask[0, 5:] = False
    h = x + block.mingru_out(block.mingru(block.norm_mingru(x), mask))
    expected = h + block.ffn(block.norm_ffn(h))
    torch.testing.assert_close(block(x, mask), expected)


@pytest.mark.parametrize("scan", ["sequential", "log"])
@pytest.mark.parametrize("bidirectional", [False, True])
def test_block_classifier_ignores_padding_on_either_side(scan, bidirectional):
    torch.manual_seed(0)
    model = MinGRUBlockClassifier(3, 50, 16, d_model=16, num_layers=2, bidirectional=bidirectional,
                                  scan=scan).eval()
    x = torch.randint(1, 50, (4, 12))
    pad = torch.zeros(4, 7, dtype=torch.long)
    with torch.no_grad():
        expected = model(x)
        torch.testing.assert_close(model(torch.cat([x, pad], 1)), expected)
        torch.testing.assert_close(model(torch.cat([pad, x], 1)), expected)


@pytest.mark.parametrize("embedding_size", [8, 12])
def test_block_classifier_uses_every_parameter(embedding_size):
    torch.manual_seed(0)
    vecs = np.random.default_rng(0).standard_normal((30, embedding_size)).astype(np.float32)
    model = MinGRUBlockClassifier(2, 30, embedding_size, d_model=12, num_layers=2, pretrained_vec=vecs)
    # the embedding is projected to d_model only when the sizes differ
    assert isinstance(model.input_projection, torch.nn.Identity) == (embedding_size == 12)
    assert model.embedding.weight[0].abs().sum() == 0
    torch.testing.assert_close(model.embedding.weight[1:].detach().numpy(), vecs[1:])
    x = torch.randint(1, 30, (3, 7))
    x[0, 4:] = 0
    model(x).sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_block_classifier_invalid_scan():
    with pytest.raises(ValueError):
        MinGRUBlockClassifier(2, 30, 8, d_model=8, scan="xx")
