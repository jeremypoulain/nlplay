import pytest
import torch
from torch import nn

from nlplay.models.pytorch.classifiers.qrnn import QRNN, QRNNLayer


def paper_pooling(layer, x):
    """
    Reference QRNN layer written from the paper equations, one convolution per gate.
    :param layer: fused layer whose weights are split per gate.
    :param x: input of shape (batch, channels, seq_len).
    :returns: hidden states of shape (batch, hidden, seq_len).
    """
    n = layer.POOLING_GATES[layer.pooling]
    weights, biases = layer.conv.weight.chunk(n), layer.conv.bias.chunk(n)
    x = nn.functional.pad(x, (layer.kernel_size - 1, 0))
    pre = [nn.functional.conv1d(x, w, b) for w, b in zip(weights, biases)]
    z = torch.tanh(pre[0])
    # Zoneout at inference, F = 1 - (1 - p)(1 - sigmoid)
    f = 1 - (1 - torch.sigmoid(pre[1])) * (1 - layer.zoneout)
    h = c = torch.zeros_like(z[:, :, 0])
    out = []
    for t in range(z.size(2)):
        if layer.pooling == "f":
            h = f[:, :, t] * h + (1 - f[:, :, t]) * z[:, :, t]
        else:
            if layer.pooling == "fo":
                c = f[:, :, t] * c + (1 - f[:, :, t]) * z[:, :, t]
            else:
                c = f[:, :, t] * c + torch.sigmoid(pre[3][:, :, t]) * z[:, :, t]
            h = torch.sigmoid(pre[2][:, :, t]) * c
        out.append(h)
    return torch.stack(out, dim=2)


@pytest.mark.parametrize("scan", ["sequential", "log"])
@pytest.mark.parametrize("pooling", ["f", "fo", "ifo"])
def test_layer_matches_paper_equations(pooling, scan):
    torch.manual_seed(0)
    layer = QRNNLayer(6, 5, kernel_size=3, pooling=pooling, zoneout=0.3, scan=scan).double().eval()
    x = torch.randn(2, 6, 9, dtype=torch.double, requires_grad=True)
    h, c = layer(x)
    assert (c is None) == (pooling == "f")
    expected = paper_pooling(layer, x)
    torch.testing.assert_close(h, expected)

    grad = torch.randn_like(h)
    params = [x, layer.conv.weight, layer.conv.bias]
    grads = torch.autograd.grad(h, params, grad)
    expected_grads = torch.autograd.grad(expected, params, grad)
    for g, e in zip(grads, expected_grads):
        torch.testing.assert_close(g, e)


@pytest.mark.parametrize("pooling, gates", [("f", 2), ("fo", 3), ("ifo", 4)])
def test_every_parameter_is_used(pooling, gates):
    torch.manual_seed(0)
    model = QRNN(2, 30, 8, hidden_size=5, num_layers=2, pooling=pooling)
    model(torch.randint(1, 30, (3, 7))).sum().backward()
    assert all(p.grad is not None for p in model.parameters())
    assert model.qrnn_layers[0].conv.out_channels == 5 * gates


def test_invalid_pooling_and_scan():
    with pytest.raises(ValueError):
        QRNN(2, 30, 8, pooling="xx")
    with pytest.raises(ValueError):
        QRNN(2, 30, 8, scan="xx")


@pytest.mark.parametrize("pooling", ["f", "fo", "ifo"])
def test_loads_checkpoints_with_one_convolution_per_gate(pooling):
    torch.manual_seed(0)
    layer = QRNNLayer(6, 5, kernel_size=3, pooling=pooling).eval()
    n = layer.POOLING_GATES[pooling]
    old = {}
    for g, w, b in zip("zfoi", layer.conv.weight.chunk(n), layer.conv.bias.chunk(n)):
        old[f"conv_{g}.weight"], old[f"conv_{g}.bias"] = w.clone(), b.clone()
    # Old layers always had the 4 convolutions
    for g in "zfoi"[n:]:
        old[f"conv_{g}.weight"], old[f"conv_{g}.bias"] = torch.randn(5, 6, 3), torch.randn(5)
    x = torch.randn(2, 6, 9)
    expected, _ = layer(x)

    fresh = QRNNLayer(6, 5, kernel_size=3, pooling=pooling).eval()
    fresh.load_state_dict(old)
    torch.testing.assert_close(fresh(x)[0], expected)


@pytest.mark.parametrize("scan", ["sequential", "log"])
@pytest.mark.parametrize("pooling", ["f", "fo", "ifo"])
@pytest.mark.parametrize("dense", [True, False])
def test_classifier_ignores_padding_on_either_side(pooling, scan, dense):
    # the convolution is causal, the scan skips the padding and the classifier reads the last real token
    torch.manual_seed(0)
    model = QRNN(3, 50, 16, hidden_size=8, num_layers=2, pooling=pooling, scan=scan, dense=dense).eval()
    x = torch.randint(1, 50, (4, 12))
    pad = torch.zeros(4, 7, dtype=torch.long)
    with torch.no_grad():
        expected = model(x)
        torch.testing.assert_close(model(torch.cat([x, pad], 1)), expected)
        torch.testing.assert_close(model(torch.cat([pad, x], 1)), expected)


def test_scan_methods_train_the_same():
    torch.manual_seed(0)
    x = torch.randint(0, 50, (4, 12))
    x[0, :5] = 0
    x[1, -3:] = 0
    grads = []
    for scan in ["sequential", "log"]:
        torch.manual_seed(1)
        model = QRNN(3, 50, 16, hidden_size=8, num_layers=2, scan=scan).double()
        torch.manual_seed(2)
        model(x).sum().backward()
        grads.append([p.grad for p in model.parameters()])
    for g, e in zip(*grads):
        torch.testing.assert_close(g, e)
