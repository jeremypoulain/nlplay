import pytest
import torch
import torch.nn.functional as F

from nlplay.models.pytorch.activations import (
    FTSwishPlus,
    HardSwish,
    LightRelu,
    Mish,
    SquaredReLU,
    Swish,
    TRelu,
)
from nlplay.models.pytorch.utils import get_activation_func


@pytest.mark.parametrize(
    "activation,reference",
    [
        (Mish(), F.mish),
        (Swish(), F.silu),
        (HardSwish(), F.hardswish),
    ],
)
def test_standard_activations_match_pytorch(activation, reference):
    x = torch.linspace(-5, 5, 101, dtype=torch.double, requires_grad=True)
    assert torch.allclose(activation(x), reference(x))


@pytest.mark.parametrize(
    "activation",
    [Mish(), Swish(), HardSwish(), SquaredReLU(), FTSwishPlus(), LightRelu(), TRelu()],
)
def test_activation_gradients(activation):
    # Avoid the non-differentiable breakpoints of the piecewise activations.
    x = torch.tensor([-2.3, -0.7, 0.2, 1.4, 4.1], dtype=torch.double, requires_grad=True)
    assert torch.autograd.gradcheck(activation, (x,))


def test_custom_activation_formulas():
    x = torch.tensor([-1.0, 0.0, 0.1, 1.0, 10.0])
    assert torch.allclose(FTSwishPlus()(x), F.relu(x) * torch.sigmoid(x) - 0.15)
    assert torch.allclose(LightRelu()(x), (x * torch.tanh(x) - 0.46).clamp_max(7.5))
    # TRelu caps the negative branch, rather than translating the positive branch.
    assert torch.allclose(TRelu()(x), x.clamp_min(-0.25) + 0.03)
    assert torch.allclose(SquaredReLU()(x), F.relu(x) ** 2)


@pytest.mark.parametrize(
    "name,expected_type",
    [
        ("mish", Mish),
        ("swish", Swish),
        ("silu", Swish),
        ("hardswish", HardSwish),
        ("squared_relu", SquaredReLU),
        ("ftswishplus", FTSwishPlus),
        ("lightrelu", LightRelu),
        ("trelu", TRelu),
    ],
)
def test_custom_activations_are_available_from_factory(name, expected_type):
    assert isinstance(get_activation_func(name), expected_type)


def test_factory_returns_fresh_instances():
    assert get_activation_func("prelu") is not get_activation_func("prelu")


def test_factory_rejects_unknown_names():
    with pytest.raises(ValueError, match="nope"):
        get_activation_func("nope")
