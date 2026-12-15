import numpy as np
import pytest
import torch

from nlplay.models.pytorch.classifiers.minlstm import (
    MinLSTMBlock, MinLSTMBlockClassifier, MinLSTMClassifier, MinLSTMLayer, _normalized_gates,
)


def paper_minlstm(layer, x):
    """
    Reference minLSTM written from the paper equations, one step at a time, both directions.
    :param layer: layer whose projection is split per direction and gate.
    :param x: inputs of shape (batch, seq_len, input_size).
    :returns: states of shape (batch, seq_len, output_size).
    """
    weights = layer.linear.weight.chunk(2 if layer.bidirectional else 1)
    biases = layer.linear.bias.chunk(2 if layer.bidirectional else 1)
    out = []
    for reverse, w, b in zip((False, True), weights, biases, strict=False):
        w_f, w_i, w_h = w.chunk(3)
        b_f, b_i, b_h = b.chunk(3)
        steps = range(x.size(1) - 1, -1, -1) if reverse else range(x.size(1))
        h = x.new_zeros(x.size(0), layer.hidden_size)
        states = [None] * x.size(1)
        for t in steps:
            f = torch.sigmoid(x[:, t] @ w_f.T + b_f)
            i = torch.sigmoid(x[:, t] @ w_i.T + b_i)
            h_tilde = x[:, t] @ w_h.T + b_h
            h_tilde = torch.where(h_tilde >= 0, h_tilde + 0.5, torch.sigmoid(h_tilde))
            h = f / (f + i) * h + i / (f + i) * h_tilde
            states[t] = h
        out.append(torch.stack(states, dim=1))
    return torch.cat(out, dim=2)


def test_normalized_gates_sum_to_one_and_saturate():
    forget_logits = torch.tensor([-100.0, -100.0, 50.0, 50.0, 0.0])
    input_logits = torch.tensor([-100.0, 50.0, -100.0, 50.0, 3.0])
    forget, input_ = _normalized_gates(forget_logits, input_logits)
    torch.testing.assert_close(forget + input_, torch.ones(5))
    assert (forget_logits.sigmoid() + input_logits.sigmoid())[0] == 0
    torch.testing.assert_close(forget[:4], torch.tensor([0.5, 0.0, 1.0, 0.5]))
    assert torch.isfinite(forget).all() and torch.isfinite(input_).all()


@pytest.mark.parametrize("scan", ["sequential", "log"])
@pytest.mark.parametrize("bidirectional", [False, True])
def test_layer_matches_paper_equations(scan, bidirectional):
    torch.manual_seed(0)
    layer = MinLSTMLayer(6, 5, bidirectional=bidirectional, scan=scan).double()
    x = torch.randn(3, 9, 6, dtype=torch.double, requires_grad=True)
    h = layer(x)
    expected = paper_minlstm(layer, x)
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
    layer = MinLSTMLayer(6, 5, scan=scan)
    with torch.no_grad():
        layer.linear.weight.mul_(30)
    x = torch.randn(2, 9, 6)
    reference = MinLSTMLayer(6, 5, scan="sequential").double()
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
def test_both_gates_saturated_off_keep_half_the_state(scan):
    # Both raw gates underflow to zero, but the normalized gates are still 1/2 each.
    layer = MinLSTMLayer(1, 1, scan=scan)
    with torch.no_grad():
        layer.linear.weight.zero_()
        layer.linear.bias.copy_(torch.tensor([-100.0, -100.0, 0.0]))
    x = torch.ones(1, 9, 1, requires_grad=True)
    h = layer(x)
    assert torch.isfinite(h).all()
    expected = 0.5 * (1 - 0.5 ** torch.arange(1, 10, dtype=h.dtype))
    torch.testing.assert_close(h[0, :, 0], expected, rtol=1e-5, atol=1e-6)
    h.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_step_matches_the_parallel_scan():
    torch.manual_seed(0)
    layer = MinLSTMLayer(6, 5).double()
    x = torch.randn(3, 9, 6, dtype=torch.double)
    h, states = None, []
    for t in range(9):
        h = layer.step(x[:, t], h)
        states.append(h)
    torch.testing.assert_close(torch.stack(states, dim=1), layer(x))
    with pytest.raises(RuntimeError):
        MinLSTMLayer(6, 5, bidirectional=True).step(x[:, 0])


@pytest.mark.parametrize("scan", ["sequential", "log"])
@torch.no_grad()
def test_float16_updates_accumulate_before_rounding(scan):
    layer = MinLSTMLayer(1, 1, scan=scan).half()
    layer.linear.weight.zero_()
    layer.linear.bias.copy_(torch.tensor([0.0, -14.0, -6.0]))
    x = torch.ones(1, 512, 1, dtype=torch.float16)
    states = layer(x)
    h = None
    for token in x.unbind(dim=1):
        h = layer.step(token, h)

    reference = MinLSTMLayer(1, 1, scan="sequential")
    reference.load_state_dict(layer.state_dict())
    expected = reference(x.float())[:, -1]
    assert expected.item() > 0
    torch.testing.assert_close(states[:, -1], expected.half(), atol=0, rtol=0)
    torch.testing.assert_close(h, expected, atol=0, rtol=1e-5)


@pytest.mark.parametrize("scan", ["sequential", "log"])
@pytest.mark.parametrize("classifier", [MinLSTMClassifier, MinLSTMBlockClassifier])
def test_zero_width_inputs_match_all_padding(classifier, scan):
    kwargs = {"d_model": 8} if classifier is MinLSTMBlockClassifier else {"hidden_size": 8}
    model = classifier(3, 10, 8, scan=scan, num_layers=1, **kwargs).eval()
    empty = model(torch.empty(2, 0, dtype=torch.long))
    expected = model(torch.zeros(2, 4, dtype=torch.long))
    torch.testing.assert_close(empty, expected)
    empty.sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


@pytest.mark.parametrize("scan", ["sequential", "log"])
@pytest.mark.parametrize("bidirectional", [False, True])
def test_classifier_ignores_padding_on_either_side(scan, bidirectional):
    torch.manual_seed(0)
    model = MinLSTMClassifier(3, 50, 16, hidden_size=8, bidirectional=bidirectional, scan=scan).eval()
    x = torch.randint(1, 50, (4, 12))
    pad = torch.zeros(4, 7, dtype=torch.long)
    with torch.no_grad():
        expected = model(x)
        torch.testing.assert_close(model(torch.cat([x, pad], 1)), expected)
        torch.testing.assert_close(model(torch.cat([pad, x], 1)), expected)


def test_every_parameter_is_used():
    torch.manual_seed(0)
    model = MinLSTMClassifier(2, 30, 8, hidden_size=5, num_layers=2)
    x = torch.randint(1, 30, (3, 7))
    x[0, 4:] = 0
    model(x).sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_invalid_scan():
    with pytest.raises(ValueError):
        MinLSTMClassifier(2, 30, 8, scan="xx")


def test_block_matches_its_definition():
    torch.manual_seed(0)
    block = MinLSTMBlock(8, hidden_size=6, ffn_size=16, dropout=0.0).double()
    x = torch.randn(3, 7, 8, dtype=torch.double)
    mask = torch.ones(3, 7, dtype=torch.bool)
    mask[0, 5:] = False
    h = x + block.minlstm_out(block.minlstm(block.norm_minlstm(x), mask))
    expected = h + block.ffn(block.norm_ffn(h))
    torch.testing.assert_close(block(x, mask), expected)


@pytest.mark.parametrize("scan", ["sequential", "log"])
@pytest.mark.parametrize("bidirectional", [False, True])
def test_block_classifier_ignores_padding_on_either_side(scan, bidirectional):
    torch.manual_seed(0)
    model = MinLSTMBlockClassifier(3, 50, 16, d_model=16, num_layers=2, bidirectional=bidirectional,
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
    model = MinLSTMBlockClassifier(2, 30, embedding_size, d_model=12, num_layers=2, pretrained_vec=vecs)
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
        MinLSTMBlockClassifier(2, 30, 8, d_model=8, scan="xx")
