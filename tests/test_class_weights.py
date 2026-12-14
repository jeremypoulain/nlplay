import numpy as np
import pytest
import torch
from sklearn.utils.class_weight import compute_class_weight

from nlplay.models.pytorch.utils import class_weights

LABELS = np.array([0] * 50 + [1] * 30 + [2] * 5)


def test_balanced_weights_match_scikit_learn():
    expected = compute_class_weight("balanced", classes=np.arange(3), y=LABELS)
    np.testing.assert_allclose(class_weights(LABELS).numpy(), expected, rtol=1e-6)


def test_effective_number_weights():
    beta = 0.99
    effective = (1 - beta) / (1 - beta ** np.array([50, 30, 5]))
    expected = effective * 3 / effective.sum()
    weights = class_weights(torch.as_tensor(LABELS), method="effective", beta=beta)
    np.testing.assert_allclose(weights.numpy(), expected, rtol=1e-6)
    # Rare classes weigh more, but less than with the balanced formula
    assert weights[2] > weights[1] > weights[0]
    assert weights[2] / weights[0] < class_weights(LABELS)[2] / class_weights(LABELS)[0]
    np.testing.assert_allclose(class_weights(LABELS, method="effective", beta=0.0).numpy(), [1, 1, 1])


def test_absent_classes_get_zero_and_inputs_are_checked():
    weights = class_weights([0, 0, 2], num_classes=4)
    assert weights[1] == 0 and weights[3] == 0 and weights[0] > 0
    for kwargs in ({"labels": []}, {"labels": [0, 3], "num_classes": 2}, {"labels": [-1]},
                   {"labels": [0, 1], "method": "inverse"}, {"labels": [0, 1], "method": "effective", "beta": 1.0}):
        with pytest.raises(ValueError):
            class_weights(**kwargs)
