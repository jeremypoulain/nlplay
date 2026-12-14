import math

import pytest
import torch
from torch import nn

from nlplay.models.pytorch.optimizer.schedules import cosine_decay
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
    assert all(a >= b for a, b in zip(values, values[1:]))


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
