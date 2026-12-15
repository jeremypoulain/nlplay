import numpy as np
import pytest
import torch
import torch.nn.functional as F
from sklearn.linear_model import SGDClassifier

from nlplay.models.pytorch.losses import (
    FocalLoss,
    LabelSmoothingLoss,
    ModifiedHuberLoss,
    MultiClassHingeLoss,
    OneVsRestLoss,
    SupConLoss,
)


def _logits(n=6, c=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, c, generator=g), torch.randint(0, c, (n,), generator=g)


def test_focal_loss_weighted_mean_and_shape():
    x = torch.randn(4, 3)
    y = torch.tensor([0, 1, 2, 1])
    weight = torch.tensor([1., 3., 2.])
    torch.testing.assert_close(FocalLoss(gamma=0, weight=weight)(x, y), F.cross_entropy(x, y, weight=weight))
    with pytest.raises(ValueError):
        FocalLoss()(x, y[:2])


@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
def test_focal_loss_matches_its_formula(reduction):
    x, y = _logits()
    p = torch.softmax(x, dim=1)[torch.arange(len(y)), y]
    expected = -((1 - p) ** 2) * torch.log(p)
    expected = {"mean": expected.mean(), "sum": expected.sum(), "none": expected}[reduction]
    torch.testing.assert_close(FocalLoss(gamma=2, reduction=reduction)(x, y), expected)


def test_focal_loss_fractional_gamma_at_a_saturated_probability():
    # pt rounds to 1 in float32: the loss is 0 and the gradient must be finite (0), not NaN
    x = torch.tensor([[100.0, -100.0]], requires_grad=True)
    loss = FocalLoss(gamma=0.5)(x, torch.tensor([0]))
    assert loss.item() == 0.0
    loss.backward()
    assert torch.isfinite(x.grad).all()
    torch.testing.assert_close(x.grad, torch.zeros_like(x))


def test_focal_loss_flattens_spatial_dimensions():
    x, y = torch.randn(2, 3, 5), torch.randint(0, 3, (2, 5))
    flat = FocalLoss(gamma=1)(x.movedim(1, -1).reshape(-1, 3), y.reshape(-1))
    torch.testing.assert_close(FocalLoss(gamma=1)(x, y), flat)
    with pytest.raises(ValueError, match="gamma"):
        FocalLoss(gamma=-1)


def test_label_smoothing_spreads_over_the_other_classes():
    x, y = _logits(c=4)
    smoothing = 0.2
    target = torch.full_like(x, smoothing / 3).scatter_(1, y.unsqueeze(1), 1 - smoothing)
    expected = -(target * torch.log_softmax(x, dim=1)).sum(dim=1).mean()
    torch.testing.assert_close(LabelSmoothingLoss(smoothing, 4)(x, y), expected)


def test_label_smoothing_skips_and_excludes_the_ignored_class():
    x, y = _logits(c=4)
    y[0] = 0  # class 0 is the padding class: ignored row, and never receives smoothing mass
    loss = LabelSmoothingLoss(0.3, 4, ignore_index=0, reduction="none")(x, y)
    assert loss[0] == 0
    keep = y != 0
    target = torch.full_like(x, 0.3 / 2)
    target[:, 0] = 0
    target.scatter_(1, y.clamp(min=1).unsqueeze(1), 0.7)
    expected = -(target * torch.log_softmax(x, dim=1)).sum(dim=1)
    torch.testing.assert_close(loss[keep], expected[keep])
    with pytest.raises(ValueError):
        LabelSmoothingLoss(0.0, 4)


@pytest.mark.parametrize("p", [1, 2])
def test_multiclass_hinge_matches_weston_watkins(p):
    x, y = _logits()
    weight = torch.tensor([1.0, 2.0, 0.5, 1.5])
    expected = []
    for scores, label in zip(x, y, strict=True):
        terms = [max(0.0, 1.0 - scores[label].item() + scores[j].item()) ** p for j in range(4) if j != label]
        expected.append(weight[label].item() * sum(terms))
    loss = MultiClassHingeLoss(p=p, weight=weight, reduction="none")(x, y)
    torch.testing.assert_close(loss, torch.tensor(expected))
    with pytest.raises(ValueError, match="p must"):
        MultiClassHingeLoss(p=0)


def test_supcon_without_labels_is_simclr():
    g = torch.Generator().manual_seed(0)
    features = F.normalize(torch.randn(4, 2, 8, generator=g), dim=-1)
    loss = SupConLoss(temperature=0.5, base_temperature=0.5)
    # Without labels, the only positive of a view is the other view of the same sample
    torch.testing.assert_close(loss(features), loss(features, labels=torch.arange(4)))

    views = torch.cat(torch.unbind(features, dim=1))  # (8, 8): view 0 of every sample, then view 1
    logits = views @ views.T / 0.5
    logits.fill_diagonal_(float("-inf"))
    log_prob = logits.log_softmax(dim=1)
    positives = torch.arange(8).add(4).remainder(8)
    torch.testing.assert_close(loss(features), -log_prob[torch.arange(8), positives].mean())


def test_supcon_rejects_labels_and_mask_together():
    features = torch.randn(3, 2, 4)
    with pytest.raises(ValueError):
        SupConLoss()(features, labels=torch.arange(3), mask=torch.eye(3))


SKLEARN_MARGIN = {
    "hinge": lambda z: np.maximum(0, 1 - z),
    "squared_hinge": lambda z: np.maximum(0, 1 - z) ** 2,
    "modified_huber": lambda z: np.where(z >= -1, np.maximum(0, 1 - z) ** 2, -4 * z),
    "log_loss": lambda z: np.log1p(np.exp(-z)),
    "perceptron": lambda z: np.maximum(0, -z),
}


@pytest.mark.parametrize("loss", list(SKLEARN_MARGIN))
def test_one_vs_rest_binary_and_multiclass_margins(loss):
    x, y = _logits(c=3)
    signs = np.where(np.eye(3)[y.numpy()] > 0, 1.0, -1.0)
    expected = SKLEARN_MARGIN[loss](signs * x.numpy()).sum(axis=1)
    np.testing.assert_allclose(OneVsRestLoss(loss, reduction="none")(x, y).numpy(), expected, rtol=1e-5, atol=1e-6)

    scores, labels = x[:, 0], (y > 0).long()
    binary = SKLEARN_MARGIN[loss](np.where(labels.numpy() > 0, 1.0, -1.0) * scores.numpy())
    np.testing.assert_allclose(OneVsRestLoss(loss, reduction="none")(scores, labels).numpy(), binary,
                               rtol=1e-5, atol=1e-6)
    # {-1, +1} labels and (N, 1) scores are the same binary problem
    torch.testing.assert_close(OneVsRestLoss(loss)(scores.unsqueeze(1), labels * 2 - 1),
                               OneVsRestLoss(loss)(scores, labels))


def test_one_vs_rest_class_weights_weigh_the_positive_side():
    x, y = _logits(c=3)
    weight = torch.tensor([2.0, 1.0, 3.0])
    plain = OneVsRestLoss("hinge", reduction="none")
    signs = torch.where(F.one_hot(y, 3).bool(), x, -x)
    per_class = torch.clamp(1 - signs, min=0) * torch.where(F.one_hot(y, 3).bool(), weight, torch.ones(3))
    torch.testing.assert_close(OneVsRestLoss("hinge", weight=weight, reduction="none")(x, y), per_class.sum(1))
    assert not torch.allclose(plain(x, y), per_class.sum(1))
    with pytest.raises(ValueError, match="loss must be one of"):
        OneVsRestLoss("squared")


@pytest.mark.parametrize("n_classes", [2, 3])
def test_modified_huber_probabilities_match_sklearn(n_classes):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 5))
    y = rng.integers(0, n_classes, 60)
    clf = SGDClassifier(loss="modified_huber", random_state=0).fit(X, y)
    scores = torch.as_tensor(clf.decision_function(X))
    np.testing.assert_allclose(ModifiedHuberLoss.predict_proba(scores).numpy(), clf.predict_proba(X), atol=1e-12)
