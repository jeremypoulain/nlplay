import math

import pytest
import torch
from torch import nn

from nlplay.models.pytorch.optimizer.schedules import cosine_decay, linear_decay
from nlplay.models.pytorch.utils import weight_decay_param_groups


def test_cosine_decay_warms_up_then_decays_to_the_floor():
    factor = cosine_decay(total_steps=110, warmup_steps=10, min_factor=0.1)
    assert factor(0) == pytest.approx(0.1)
    assert factor(9) == pytest.approx(1.0)
    assert factor(10) == pytest.approx(1.0)
    # half way through the decay, halfway between 1 and the floor
    assert factor(60) == pytest.approx(0.55)
    assert factor(110) == pytest.approx(0.1)
    # held at the floor past the planned steps
    assert factor(500) == pytest.approx(0.1)
    values = [factor(s) for s in range(10, 111)]
    assert all(a >= b for a, b in zip(values, values[1:], strict=False))


def test_decay_schedules_return_the_floor_when_warmup_consumes_the_schedule():
    linear = linear_decay(total_steps=1, warmup_steps=1)
    assert linear(0) == pytest.approx(1.0)
    assert linear(1) == 0.0
    assert linear(5) == 0.0
    cosine = cosine_decay(total_steps=1, warmup_steps=1, min_factor=0.1)
    assert cosine(0) == pytest.approx(1.0)
    assert cosine(1) == 0.1
    assert cosine(5) == 0.1
    # Warmup longer than the schedule ends at the floor from the last planned step on.
    assert linear_decay(total_steps=2, warmup_steps=5)(2) == 0.0
    assert cosine_decay(total_steps=2, warmup_steps=5, min_factor=0.1)(2) == 0.1


def test_linear_decay_without_warmup_reaching_the_floor():
    factor = linear_decay(total_steps=4)
    assert [factor(s) for s in range(5)] == pytest.approx([1.0, 0.75, 0.5, 0.25, 0.0])
    warmed = linear_decay(total_steps=4, warmup_steps=2)
    assert [warmed(s) for s in range(5)] == pytest.approx([0.5, 1.0, 1.0, 0.5, 0.0])


def test_cosine_decay_without_warmup():
    factor = cosine_decay(total_steps=4)
    assert [factor(s) for s in range(5)] == pytest.approx([1.0, 0.5 + 0.5 * math.cos(math.pi / 4), 0.5,
                                                           0.5 - 0.5 * math.cos(math.pi / 4), 0.0])


def test_weight_decay_param_groups():
    model = nn.Sequential(nn.Embedding(10, 4), nn.Linear(4, 3), nn.RMSNorm(3), nn.Conv1d(3, 3, 2))
    model[3].bias.requires_grad_(False)
    decay, no_decay = weight_decay_param_groups(model, 0.05)
    assert decay["weight_decay"] == 0.05 and no_decay["weight_decay"] == 0.0
    ids = lambda group: {id(p) for p in group["params"]}
    assert ids(decay) == {id(model[1].weight), id(model[3].weight)}
    assert ids(no_decay) == {id(model[0].weight), id(model[1].bias), id(model[2].weight)}
    torch.optim.AdamW([decay, no_decay], lr=1e-3)
