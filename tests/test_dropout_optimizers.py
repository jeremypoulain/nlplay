import copy
import math
import sys
import warnings

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import TensorDataset

from nlplay.models.pytorch.classifiers.fasttext_hashed import (
    HashedFastText,
    fasttext_optimizer,
)
from nlplay.models.pytorch.dropout.dropout import (
    LockedDropout,
    WeightDrop,
    WordDropout,
    embedding_dropout,
)
from nlplay.models.pytorch.optimizer import schedulefree
from nlplay.models.pytorch.optimizer.adabelief import AdaBelief
from nlplay.models.pytorch.optimizer.adabound import AdaBound, AdaBoundW
from nlplay.models.pytorch.optimizer.combined import CombinedOptimizer
from nlplay.models.pytorch.optimizer.diffgrad import DiffGrad, friction_coefficient
from nlplay.models.pytorch.optimizer.lookahead import Lookahead
from nlplay.models.pytorch.optimizer.prodigy import Prodigy
from nlplay.models.pytorch.optimizer.qhadam import QHAdam
from nlplay.models.pytorch.optimizer.radam import PlainRAdam, RAdam
from nlplay.models.pytorch.optimizer.ranger import Ranger
from nlplay.models.pytorch.optimizer.schedulefree import AdamWScheduleFree, SGDScheduleFree
from nlplay.models.pytorch.trainer import PytorchModelTrainer
from nlplay.models.sklearn.classifiers.skl_fasttext import _fasttext_pybind


def test_embedding_dropout_padding_and_training_flag():
    emb = nn.Embedding(10, 4)
    embedding_dropout(emb, torch.tensor([[1, 9]]), dropout=0.0).sum().backward()
    # Without padding_idx, the last vocabulary row must be trained like the others
    assert emb.weight.grad[9].abs().sum() > 0
    words = torch.arange(10).unsqueeze(0)
    assert torch.equal(embedding_dropout(emb, words, dropout=0.5, training=False), emb(words))
    torch.manual_seed(0)
    dropped = embedding_dropout(emb, words, dropout=0.5)
    rows_zero = (dropped[0].abs().sum(1) == 0)
    assert rows_zero.any() and not rows_zero.all()
    kept = ~rows_zero
    assert torch.allclose(dropped[0][kept], 2 * emb(words)[0][kept])


def test_locked_and_word_dropout():
    x = torch.ones(4, 7, 5)
    torch.manual_seed(0)
    out = LockedDropout(0.5).train()(x)
    # Same mask at every time step
    assert torch.equal(out[:, :1].expand_as(out), out)
    assert torch.equal(LockedDropout(0.5).eval()(x), x)
    out = WordDropout(0.5).train()(x)
    assert torch.equal(out[..., :1].expand_as(out), out)
    assert set(out.unique().tolist()) <= {0.0, 1.0}


def test_weight_drop_lstm():
    torch.manual_seed(0)
    lstm = WeightDrop(nn.LSTM(4, 6, batch_first=True), ["weight_hh_l0"], dropout=0.5)
    x = torch.randn(3, 5, 4)
    lstm.train()
    out1, _ = lstm(x)
    out2, _ = lstm(x)
    assert not torch.allclose(out1, out2)
    out1.sum().backward()
    assert lstm.module.weight_hh_l0_raw.grad is not None
    lstm.eval()
    assert torch.allclose(lstm(x)[0], lstm(x)[0])
    names = {n for n, _ in lstm.named_parameters()}
    assert "module.weight_hh_l0_raw" in names and "module.weight_hh_l0" not in names


@pytest.mark.parametrize("factory,weight_name,shape", [
    (lambda: nn.LSTM(4, 6, batch_first=True), "weight_hh_l0", (2, 3, 4)),
    (lambda: nn.Linear(4, 3), "weight", (2, 4)),
])
@pytest.mark.parametrize("dropout", [0.5, 0.0])
def test_weight_drop_train_eval_train(factory, weight_name, shape, dropout):
    torch.manual_seed(0)
    wrapped = WeightDrop(factory(), [weight_name], dropout=dropout)
    x = torch.randn(shape)

    def forward():
        out = wrapped(x)
        return out[0] if isinstance(out, tuple) else out

    wrapped.train()
    forward().sum().backward()
    assert getattr(wrapped.module, weight_name + "_raw").grad is not None
    wrapped.eval()
    eval_out = forward()
    assert torch.allclose(eval_out, forward())
    # The dropped weight must never re-enter the parameter registry, or the next
    # training forward fails assigning a plain Tensor to a Parameter name.
    assert weight_name not in wrapped.module._parameters
    assert weight_name + "_raw" in wrapped.module._parameters
    wrapped.train()
    forward().sum().backward()
    assert weight_name not in wrapped.module._parameters


def test_lookahead():
    torch.manual_seed(0)
    model = nn.Linear(5, 2)
    initial = {k: v.detach().clone() for k, v in model.state_dict().items()}
    w0 = initial["weight"]
    opt = Lookahead(torch.optim.SGD(model.parameters(), lr=0.1), alpha=0.5, k=3)
    x, y = torch.randn(16, 5), torch.randn(16, 2)
    fast = []
    for _ in range(3):
        opt.zero_grad()
        nn.functional.mse_loss(model(x), y).backward()
        before = model.weight.detach().clone()
        opt.step()
        fast.append(before)
    # After k steps the weights are halfway between the initial (slow) weights and the fast ones
    reference = nn.Linear(5, 2)
    reference.load_state_dict(initial)
    ref_opt = torch.optim.SGD(reference.parameters(), lr=0.1)
    for _ in range(3):
        ref_opt.zero_grad()
        nn.functional.mse_loss(reference(x), y).backward()
        ref_opt.step()
    assert torch.allclose(model.weight, w0 + 0.5 * (reference.weight - w0), atol=1e-6)
    state = opt.state_dict()
    other = Lookahead(torch.optim.SGD(model.parameters(), lr=0.1), alpha=0.5, k=3)
    other.load_state_dict(state)
    assert other.step_count == 3 and torch.equal(other.slow_weights[0], opt.slow_weights[0])


@pytest.mark.parametrize("optimizer_class", [AdaBelief, AdaBound, AdaBoundW, DiffGrad, QHAdam, RAdam, Ranger])
def test_optimizers_learn_without_warnings(optimizer_class):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(10, 16), nn.ReLU(), nn.Linear(16, 3))
    x, y = torch.randn(64, 10), torch.randint(0, 3, (64,))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        opt = optimizer_class(model.parameters(), lr=1e-2)
        first = nn.functional.cross_entropy(model(x), y).item()
        for _ in range(100):
            opt.zero_grad()
            nn.functional.cross_entropy(model(x), y).backward()
            opt.step()
    assert nn.functional.cross_entropy(model(x), y).item() < first



def test_plain_radam_is_a_deprecated_alias_of_radam():
    models = [nn.Linear(4, 2) for _ in range(2)]
    models[1].load_state_dict(models[0].state_dict())
    x = torch.randn(8, 4)
    with pytest.warns(DeprecationWarning, match="RAdam"):
        plain = PlainRAdam(models[1].parameters(), lr=1e-2)
    for model, opt in zip(models, (RAdam(models[0].parameters(), lr=1e-2), plain), strict=True):
        for _ in range(10):
            opt.zero_grad()
            model(x).square().mean().backward()
            opt.step()
    for a, b in zip(models[0].parameters(), models[1].parameters(), strict=True):
        assert torch.equal(a, b)

def _toy_problem():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(10, 16), nn.ReLU(), nn.Linear(16, 3))
    return model, torch.randn(64, 10), torch.randint(0, 3, (64,))


@pytest.mark.parametrize("name", ["AdamWScheduleFree", "SGDScheduleFree"])
def test_schedule_free_train_eval_modes(name):
    model, x, y = _toy_problem()
    opt = getattr(schedulefree, name)(model.parameters(), lr=1e-2 if name.startswith("AdamW") else 0.1)
    with pytest.raises(RuntimeError):
        opt.step()  # train() not called
    opt.train()
    first = nn.functional.cross_entropy(model(x), y).item()
    for _ in range(100):
        opt.zero_grad()
        nn.functional.cross_entropy(model(x), y).backward()
        opt.step()
    train_point = [p.detach().clone() for p in model.parameters()]
    opt.eval()
    assert nn.functional.cross_entropy(model(x), y).item() < first
    assert any(not torch.equal(a, p) for a, p in zip(train_point, model.parameters(), strict=True))
    opt.train()
    assert all(torch.allclose(a, p, atol=1e-6) for a, p in zip(train_point, model.parameters(), strict=True))


def test_prodigy_learns_with_default_lr():
    model, x, y = _toy_problem()
    opt = Prodigy(model.parameters())
    first = nn.functional.cross_entropy(model(x), y).item()
    for _ in range(100):
        opt.zero_grad()
        nn.functional.cross_entropy(model(x), y).backward()
        opt.step()
    assert nn.functional.cross_entropy(model(x), y).item() < 0.5 * first
    assert opt.param_groups[0]["d"] > opt.param_groups[0]["d0"]


def test_fasttext_optimizer_new_optimizers_and_trainer(tmp_path, monkeypatch):
    # The trainer writes its checkpoints and plots in the working directory
    monkeypatch.chdir(tmp_path)

    dense = HashedFastText(49, 2, 8, fasttext_init=False)
    opt, sched = fasttext_optimizer(dense, lr=1e-2, total_steps=None, optimizer="adamw_schedulefree", warmup_steps=5)
    assert isinstance(opt, AdamWScheduleFree) and sched is None and opt.param_groups[0]["warmup_steps"] == 5
    sparse = HashedFastText(49, 2, 8, sparse=True, fasttext_init=False)
    opt, sched = fasttext_optimizer(sparse, lr=1e-2, total_steps=100, optimizer="adamw_schedulefree")
    assert isinstance(opt, CombinedOptimizer) and sched is not None
    opt, sched = fasttext_optimizer(dense, lr=1.0, total_steps=100, optimizer="prodigy", warmup_steps=5)
    assert opt.param_groups[0]["safeguard_warmup"]
    with pytest.raises(ValueError):
        fasttext_optimizer(dense, lr=0.1, total_steps=None, optimizer="sgd")

    g = torch.Generator().manual_seed(0)
    x = torch.randint(0, 49, (800, 6), generator=g)
    y = (x == 7).any(1).long()
    for name, lr in (("adamw_schedulefree", 2e-2), ("sgd_schedulefree", 2.0), ("prodigy", 1.0)):
        torch.manual_seed(0)
        model = HashedFastText(49, 2, 16, fasttext_init=False)
        opt, sched = fasttext_optimizer(model, lr=lr, total_steps=8 * 25, optimizer=name)
        trainer = PytorchModelTrainer(model, nn.CrossEntropyLoss(), opt, lr_scheduler=sched,
                                      train_ds=TensorDataset(x[:600], y[:600]),
                                      val_ds=TensorDataset(x[600:], y[600:]),
                                      batch_size=32, epochs=8, early_stopping=False)
        trainer.train_evaluate(check_dl=False, run_lr_finder=name == "adamw_schedulefree")
        assert trainer.best_score > 0.9, name


@pytest.mark.parametrize("optimizer_class", [AdaBound, AdaBoundW])
@pytest.mark.parametrize("with_initial_lr", [True, False])
def test_adabound_legacy_checkpoint_keeps_the_base_rate(optimizer_class, with_initial_lr):
    source = torch.nn.Parameter(torch.zeros(1))
    optimizer = optimizer_class([source], lr=0.1, final_lr=0.01, gamma=0.9)
    optimizer.param_groups[0]["lr"] = 0.001
    source.grad = torch.ones_like(source)
    optimizer.step()

    legacy = copy.deepcopy(optimizer.state_dict())
    del legacy["param_groups"][0]["base_lr"]
    if with_initial_lr:
        legacy["param_groups"][0]["initial_lr"] = 0.1
    resumed = torch.nn.Parameter(source.detach().clone())
    other = optimizer_class([resumed], lr=0.5 if with_initial_lr else 0.1)
    other.load_state_dict(legacy)
    assert other.param_groups[0]["base_lr"] == 0.1
    resumed.grad = torch.ones_like(resumed)
    optimizer.step()
    other.step()
    torch.testing.assert_close(resumed, source)


def test_radam_group_learning_rates():
    p, q = torch.nn.Parameter(torch.ones(1)), torch.nn.Parameter(torch.ones(1))
    optimizer = RAdam([{"params": [p], "lr": 0.1}, {"params": [q], "lr": 0.001}])
    p.grad, q.grad = torch.ones_like(p), torch.ones_like(q)
    optimizer.step()
    torch.testing.assert_close(p, torch.tensor([0.9]))
    torch.testing.assert_close(q, torch.tensor([0.999]))


def test_diffgrad_follows_the_paper_update():
    # Two steps of the paper's rule written out: Adam with its first moment scaled by
    # sigmoid(|g_{t-1} - g_t|), g_0 = 0
    lr, beta1, beta2, eps = 0.1, 0.9, 0.999, 1e-8
    p = torch.tensor([1.0, -2.0, 0.5], requires_grad=True)
    optimizer = DiffGrad([p], lr=lr, betas=(beta1, beta2), eps=eps)
    grads = [torch.tensor([0.3, -0.1, 2.0]), torch.tensor([0.1, 0.4, 2.0])]
    expected, m, v, previous = p.detach().clone(), torch.zeros(3), torch.zeros(3), torch.zeros(3)
    for t, g in enumerate(grads, start=1):
        p.grad = g.clone()
        optimizer.step()
        m, v = beta1 * m + (1 - beta1) * g, beta2 * v + (1 - beta2) * g * g
        friction = 1 / (1 + torch.exp(-(previous - g).abs()))
        step_size = lr * math.sqrt(1 - beta2 ** t) / (1 - beta1 ** t)
        expected = expected - step_size * friction * m / (v.sqrt() + eps)
        previous = g
        torch.testing.assert_close(p.detach(), expected)


@pytest.mark.parametrize("version", [1, 2])
def test_diffgrad_variant_coefficients(version):
    previous, grad = torch.tensor([0.0, 1.0, -3.0]), torch.tensor([0.0, -1.0, 1.0])
    change = previous - grad
    expected = torch.sigmoid(change) if version == 1 else 9 * torch.sigmoid(0.5 * change.abs()) - 4
    torch.testing.assert_close(friction_coefficient(previous, grad, version), expected)
    with pytest.raises(ValueError, match="version"):
        DiffGrad([torch.zeros(1, requires_grad=True)], version=3)


def test_diffgrad_previous_gradient_is_a_snapshot():
    p = torch.nn.Parameter(torch.ones(1))
    optimizer = DiffGrad([p])
    p.grad = torch.ones_like(p)
    optimizer.step()
    p.grad.zero_()
    torch.testing.assert_close(optimizer.state[p]["previous_grad"], torch.ones_like(p))


@pytest.mark.parametrize("amsgrad", [False, True])
def test_adabelief_variance_has_no_epsilon_accumulation(amsgrad):
    p = torch.nn.Parameter(torch.ones(1))
    optimizer = AdaBelief([p], eps=0.1, amsgrad=amsgrad)
    p.grad = torch.ones_like(p)
    optimizer.step()
    torch.testing.assert_close(optimizer.state[p]["exp_avg_var"], torch.tensor([0.00081]))
    optimizer.reset()
    optimizer.param_groups[0]["rectify"] = True
    optimizer.step()


def test_ranger_no_gc_and_resume_group_options():
    p = torch.nn.Parameter(torch.ones(2, 2))
    opt = Ranger([p], use_gc=False, alpha=0.2, k=1)
    p.grad = torch.tensor([[1., 2.], [3., 4.]])
    original_grad = p.grad.clone()
    state = copy.deepcopy(opt.state_dict())
    other = Ranger([p], use_gc=True, alpha=0.9, k=1)
    other.load_state_dict(state)
    other.step()
    torch.testing.assert_close(p.grad, original_grad)
    assert not torch.equal(p, torch.ones_like(p))
    # One unrectified step at lr=1e-3 with k=1 lookahead at the restored alpha=0.2:
    # centralized or alpha=0.9 updates (the constructor settings) would land elsewhere.
    torch.testing.assert_close(p, 1 - 0.001 * 0.2 * original_grad)


def test_prodigy_rejects_mixed_lrs_before_any_state_update():
    a, b = nn.Parameter(torch.randn(3)), nn.Parameter(torch.randn(3))
    opt = Prodigy([{"params": [a], "lr": 1.0}, {"params": [b], "lr": 0.5}])
    (a.sum() + b.sum()).backward()
    grads = (a.grad.clone(), b.grad.clone())
    with pytest.raises(RuntimeError, match="one lr"):
        opt.step()
    assert not opt.state
    assert torch.equal(a.grad, grads[0]) and torch.equal(b.grad, grads[1])


def test_lookahead_slow_weights_follow_the_model_dtype():
    model = nn.Linear(3, 2)
    opt = Lookahead(torch.optim.SGD(model.parameters(), lr=0.1), k=1)
    model.double()
    model(torch.randn(4, 3, dtype=torch.float64)).sum().backward()
    opt.step()
    assert all(slow.dtype == torch.float64 for slow in opt.slow_weights)
    opt.load_state_dict(opt.state_dict())


def test_lookahead_rejects_a_state_of_another_model():
    opt = Lookahead(torch.optim.SGD(nn.Linear(3, 2).parameters(), lr=0.1))
    other = Lookahead(torch.optim.SGD([nn.Parameter(torch.zeros(1))], lr=0.1))
    with pytest.raises(ValueError):
        opt.load_state_dict(other.state_dict())


def test_combined_optimizer_closure_state_and_load_checks():
    a, b = nn.Parameter(torch.ones(2)), nn.Parameter(torch.ones(2))
    combined = CombinedOptimizer([torch.optim.Adam([a], lr=0.1), torch.optim.Adam([b], lr=0.1)])
    calls = []

    def closure():
        calls.append(1)
        combined.zero_grad()
        loss = (a + b).sum()
        loss.backward()
        return loss

    assert combined.step(closure).item() == 4.0
    assert len(calls) == 1
    assert set(Lookahead(combined).state) == {a, b}
    single = CombinedOptimizer([torch.optim.Adam([a], lr=0.1)])
    with pytest.raises(ValueError):
        combined.load_state_dict(single.state_dict())


@pytest.mark.parametrize("build", [
    lambda p: RAdam(p, betas=(0.9, 1.0)),
    lambda p: RAdam(p, lr=-1.0),
    lambda p: RAdam(p, eps=0.0),
    lambda p: AdamWScheduleFree(p, betas=(1.0, 0.999)),
    lambda p: AdamWScheduleFree(p, betas=(0.0, 0.999)),
    lambda p: DiffGrad(p, eps=0.0),
    lambda p: AdaBound(p, lr=0.0),
    lambda p: AdamWScheduleFree(p, betas=(0.9,)),
    lambda p: RAdam(p, betas=(0.9, 0.999, 0.5)),
    lambda p: DiffGrad(p, betas=(0.9,)),
    lambda p: AdaBound(p, betas=(0.9,)),
    lambda p: AdaBoundW(p, betas=(0.9, 0.999, 0.5)),
])
def test_invalid_optimizer_hyperparameters_fail_at_construction(build):
    with pytest.raises(ValueError):
        build([nn.Parameter(torch.randn(3))])


def test_hashed_fasttext_zero_width_batch_returns_the_bias():
    model = HashedFastText(20, 3, 8, bias=True, fasttext_init=False).eval()
    torch.testing.assert_close(
        model(torch.empty(2, 0, dtype=torch.long)), model.fc1.bias.expand(2, 3)
    )
    # The flat-input path is unchanged
    assert model(torch.tensor([1, 2, 3]), offsets=torch.tensor([0])).shape == (1, 3)


def test_fasttext_optimizer_explicit_zero_sparse_lr_is_not_replaced():
    model = HashedFastText(20, 3, 8, sparse=True, fasttext_init=False)
    with pytest.raises(ValueError, match="Invalid learning rate"):
        fasttext_optimizer(model, lr=0.01, total_steps=10, optimizer="adam", sparse_lr=0)


def test_fasttext_optimizer_weight_decay_is_dense_only_for_sparse_sgd():
    model = HashedFastText(20, 3, 8, sparse=True, fasttext_init=False)
    optimizer, _ = fasttext_optimizer(
        model, lr=0.01, total_steps=10, optimizer="sgd", weight_decay=0.01
    )
    groups = {id(p): g["weight_decay"] for g in optimizer.param_groups for p in g["params"]}
    assert groups[id(model.embedding.weight)] == 0.0
    assert groups[id(model.fc1.weight)] == 0.01
    # The first step adds no dense decay term to the sparse embedding gradient
    model(torch.tensor([[1, 2], [3, 4]])).sum().backward()
    optimizer.step()


@pytest.mark.parametrize("optimizer", ["sgd", "adagrad"])
def test_fasttext_optimizer_without_weight_decay_keeps_one_group(optimizer):
    # The layout of checkpoints saved before the dense-only decay groups
    model = HashedFastText(20, 3, 8, sparse=True, fasttext_init=False)
    opt, _ = fasttext_optimizer(model, lr=0.01, total_steps=10, optimizer=optimizer)
    assert len(opt.param_groups) == 1


@pytest.mark.parametrize("optimizer", ["sgd", "adagrad"])
def test_fasttext_optimizer_validates_a_negative_weight_decay(optimizer):
    model = HashedFastText(20, 3, 8, sparse=True, fasttext_init=False)
    with pytest.raises(ValueError, match="weight_decay"):
        fasttext_optimizer(model, lr=0.01, total_steps=10, optimizer=optimizer, weight_decay=-0.01)


def test_fasttext_optimizer_rejects_sparse_adam_with_dense_parameters():
    model = HashedFastText(20, 3, 8, sparse=True, fasttext_init=False)
    with pytest.raises(ValueError, match="SparseAdam only supports sparse"):
        fasttext_optimizer(model, lr=0.01, total_steps=10, optimizer=torch.optim.SparseAdam)
    # A model whose only trainable parameter is sparse keeps SparseAdam available
    class SparseOnly(nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = nn.EmbeddingBag(20, 8, mode="mean", sparse=True)

        def forward(self, x):
            return self.embedding(x)

    optimizer, _ = fasttext_optimizer(
        SparseOnly(), lr=0.01, total_steps=10, optimizer=torch.optim.SparseAdam
    )
    assert isinstance(optimizer, torch.optim.SparseAdam)


def _fake_native_model(loss_name, labels=("a", "b")):
    input_matrix = np.arange(40, dtype=np.float32).reshape(10, 4) / 100
    output_matrix = np.arange(8, dtype=np.float32).reshape(2, 4) / 100

    class Args:
        loss = loss_name

    class Fake:
        def __init__(self):
            self.labels = list(labels)
            self.f = type("F", (), {"getArgs": lambda self: Args()})()

        def get_input_matrix(self):
            return input_matrix

        def get_output_matrix(self):
            return output_matrix

        def get_labels(self, include_freq=False):
            return list(labels), [5, 7]

    return Fake(), input_matrix, output_matrix


def test_from_fasttext_derives_the_head_from_the_native_loss():
    pytest.importorskip("fasttext")  # optional extra (nlplay-ml[fasttext]), loaded through the lazy boundary
    loss_name = _fasttext_pybind().loss_name

    native, input_matrix, output_matrix = _fake_native_model(loss_name.softmax)
    model = HashedFastText.from_fasttext(native)
    assert model.loss_name == "softmax"
    torch.testing.assert_close(model.fc1.weight, torch.from_numpy(output_matrix))
    torch.testing.assert_close(model.embedding.weight[:-1], torch.from_numpy(input_matrix))
    # A conflicting loss keyword is rejected before anything is copied
    with pytest.raises(ValueError, match="conflicting"):
        HashedFastText.from_fasttext(native, loss="hs", class_counts=[5, 7])

    native_hs, _, _ = _fake_native_model(loss_name.hs)
    model = HashedFastText.from_fasttext(native_hs)
    assert model.loss_name == "hs"
    with pytest.raises(ValueError, match="class_counts"):
        HashedFastText.from_fasttext(native_hs, class_counts=[1, 1])

    # ova scores are independent sigmoids: a softmax head would not preserve them
    native_ova, _, _ = _fake_native_model(loss_name.ova)
    with pytest.raises(ValueError, match="only native softmax and hs"):
        HashedFastText.from_fasttext(native_ova)


def test_from_fasttext_without_the_extra_names_it(monkeypatch):
    monkeypatch.setitem(sys.modules, "fasttext", None)
    with pytest.raises(ImportError, match=r"nlplay-ml\[fasttext\]"):
        HashedFastText.from_fasttext(object())
def test_lookahead_works_with_torch_schedulers():
    for base in (
        lambda p: torch.optim.SGD(p, lr=0.1),
        lambda p: CombinedOptimizer([torch.optim.SGD(p, lr=0.1)]),
    ):
        p = nn.Parameter(torch.ones(1))
        opt = Lookahead(base([p]), alpha=0.5, k=2)
        assert isinstance(opt, torch.optim.Optimizer)
        scheduler = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.5)
        p.grad = torch.ones(1)
        opt.step()
        scheduler.step()
        assert opt.param_groups[0]["lr"] == pytest.approx(0.05)
        assert p.item() < 1.0


@pytest.mark.parametrize("scheduler", [
    lambda opt: torch.optim.lr_scheduler.CyclicLR(opt, base_lr=0.01, max_lr=0.1, step_size_up=2),
    lambda opt: torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=0.1, total_steps=4),
])
@pytest.mark.parametrize("base", [
    lambda p: torch.optim.SGD(p, lr=0.1, momentum=0.9),
    lambda p: torch.optim.Adam(p, lr=0.1),
])
def test_lookahead_works_with_momentum_cycling_schedulers(base, scheduler):
    # CyclicLR and OneCycleLR cycle the momentum or betas they find in optimizer.defaults
    p = nn.Parameter(torch.ones(1))
    opt = Lookahead(base([p]), alpha=0.5, k=2)
    sched = scheduler(opt)
    for _ in range(3):
        p.grad = torch.ones(1)
        opt.step()
        sched.step()
    assert opt.defaults["alpha"] == 0.5 and opt.defaults["k"] == 2


def test_lookahead_copy_steps_its_own_parameters_after_a_scheduler():
    p = nn.Parameter(torch.ones(2))
    opt = Lookahead(torch.optim.SGD([p], lr=0.1), alpha=0.5, k=2)
    torch.optim.lr_scheduler.StepLR(opt, step_size=1)
    copied = copy.deepcopy(opt)
    copied_param = copied.param_groups[0]["params"][0]
    copied_param.grad = torch.ones(2)
    copied.step()
    assert copied.step_count == 1 and opt.step_count == 0
    torch.testing.assert_close(p.detach(), torch.ones(2))
    assert copied_param.detach().lt(1).all()


def test_lookahead_checkpoint_restores_alpha_and_k():
    p = nn.Parameter(torch.ones(1))
    opt = Lookahead(torch.optim.SGD([p], lr=0.1), alpha=0.2, k=2)
    p.grad = torch.ones(1)
    opt.step()
    state = opt.state_dict()
    assert state["alpha"] == 0.2 and state["k"] == 2

    resumed = Lookahead(torch.optim.SGD([p], lr=0.1), alpha=0.5, k=6)
    resumed.load_state_dict(state)
    assert resumed.alpha == 0.2 and resumed.k == 2 and resumed.step_count == 1
    p.grad = torch.ones(1)
    resumed.step()
    # Second fast step synchronizes: slow = 1 + 0.2 * (0.8 - 1), not the default k=6 wait.
    torch.testing.assert_close(p, torch.tensor([0.96]))

    # Checkpoints saved before alpha/k were stored keep the loading wrapper's settings.
    legacy = copy.deepcopy(state)
    del legacy["alpha"], legacy["k"]
    q = nn.Parameter(torch.ones(1))
    other = Lookahead(torch.optim.SGD([q], lr=0.1), alpha=0.7, k=5)
    other.load_state_dict(legacy)
    assert other.alpha == 0.7 and other.k == 5
    q.grad = torch.ones(1)
    other.step()
    torch.testing.assert_close(q, torch.tensor([0.9]))


def test_lookahead_deepcopy_keeps_the_wrapper_state():
    p = nn.Parameter(torch.ones(1))
    opt = Lookahead(torch.optim.SGD([p], lr=0.1), alpha=0.2, k=2)
    p.grad = torch.ones(1)
    opt.step()
    copied = copy.deepcopy(opt)
    assert copied.alpha == 0.2 and copied.k == 2 and copied.step_count == 1
    assert torch.equal(copied.slow_weights[0], torch.ones(1))
    copied.param_groups[0]["params"][0].grad = torch.ones(1)
    copied.step()
    assert torch.equal(p, torch.tensor([0.9]))


def test_ranger_group_threshold_below_four_stays_in_valid_domain():
    # With the default betas, N_sma is about 3 at step 3 and 4.996 at step 5: a group
    # threshold of 2 must not enter the rectified sqrt before N_sma exceeds 4.
    p = nn.Parameter(torch.ones(1))
    opt = Ranger([{"params": [p], "N_sma_threshhold": 2}], lr=1e-3, k=100)
    for _ in range(4):
        p.grad = torch.ones(1)
        opt.step()
    torch.testing.assert_close(p, torch.tensor([0.996]))
    p.grad = torch.ones(1)
    opt.step()
    # Rectified from step 5: a smaller step than the unrectified 0.995.
    assert 0.9959 < p.item() < 0.996


def test_ranger_default_threshold_rectifies_only_above_five():
    p = nn.Parameter(torch.ones(1))
    opt = Ranger([p], lr=1e-3, k=100)
    for _ in range(5):
        p.grad = torch.ones(1)
        opt.step()
    torch.testing.assert_close(p, torch.tensor([0.995]))
    p.grad = torch.ones(1)
    opt.step()
    # Rectified from step 6: a smaller step than the unrectified 0.994.
    assert 0.9949 < p.item() < 0.995


def test_prodigy_zero_lr_group_is_frozen_after_an_active_step():
    active, frozen = nn.Parameter(torch.ones(1)), nn.Parameter(torch.ones(1))
    opt = Prodigy([
        {"params": [active], "lr": 1.0},
        {"params": [frozen], "lr": 1.0, "weight_decay": 0.1, "decouple": False},
    ])
    active.grad = torch.ones(1)
    frozen.grad = torch.ones(1)
    opt.step()

    frozen_before = frozen.detach().clone()
    active_before = active.detach().clone()
    exp_avg_before = opt.state[frozen]["exp_avg"].clone()
    opt.param_groups[1]["lr"] = 0.0
    active.grad = torch.ones(1)
    frozen.grad = torch.ones(1)
    opt.step()
    assert torch.equal(frozen, frozen_before)
    assert torch.equal(frozen.grad, torch.ones(1))
    assert opt.state[frozen]["step"] == 1
    assert torch.equal(opt.state[frozen]["exp_avg"], exp_avg_before)
    assert not torch.equal(active, active_before)
    # The shared estimate stays in sync across groups even while one is frozen.
    assert opt.param_groups[0]["k"] == opt.param_groups[1]["k"]

    opt.param_groups[1]["lr"] = 1.0
    active.grad = torch.ones(1)
    frozen.grad = torch.ones(1)
    opt.step()
    assert not torch.equal(frozen, frozen_before)


@pytest.mark.parametrize("beta1", [0.9, 0.0])
def test_prodigy_group_frozen_from_the_start_gets_no_state_or_decay(beta1):
    frozen, active = nn.Parameter(torch.ones(1)), nn.Parameter(torch.ones(1))
    opt = Prodigy(
        [
            {"params": [frozen], "lr": 0.0, "weight_decay": 0.5, "decouple": True},
            {"params": [active], "lr": 1.0},
        ],
        betas=(beta1, 0.999),
    )
    for _ in range(2):
        frozen.grad = torch.ones(1)
        active.grad = torch.ones(1)
        opt.step()
    assert torch.equal(frozen, torch.ones(1))
    assert frozen not in opt.state
    assert not torch.equal(active, torch.ones(1))
    assert opt.param_groups[0]["k"] == opt.param_groups[1]["k"] == 2

    # With every group at lr=0 the whole pass is a no-op, gradients included.
    opt.param_groups[1]["lr"] = 0.0
    active_before = active.detach().clone()
    active.grad = torch.ones(1)
    frozen.grad = torch.ones(1)
    opt.step()
    assert torch.equal(active, active_before)
    assert torch.equal(frozen.grad, torch.ones(1))
    assert [group["k"] for group in opt.param_groups] == [2, 2]


@pytest.mark.parametrize("build", [
    lambda p: AdamWScheduleFree([{"params": [p], "betas": (0.0, 0.999)}]),
    lambda p: AdamWScheduleFree([{"params": [p], "betas": (1.0, 0.999)}]),
    lambda p: AdamWScheduleFree([{"params": [p], "betas": (0.5, 1.0)}]),
    lambda p: AdamWScheduleFree([{"params": [p], "betas": (0.5,)}]),
    lambda p: SGDScheduleFree([{"params": [p], "momentum": 0.0}]),
    lambda p: SGDScheduleFree([{"params": [p], "momentum": 1.0}]),
])
def test_schedule_free_rejects_invalid_group_interpolation(build):
    with pytest.raises(ValueError):
        build(nn.Parameter(torch.ones(1)))


def test_schedule_free_accepts_valid_group_interpolation_overrides():
    adam_param = nn.Parameter(torch.ones(1))
    sgd_param = nn.Parameter(torch.ones(1))
    cases = [
        (AdamWScheduleFree([{"params": [adam_param], "betas": (0.5, 0.999)}], lr=0.01), adam_param),
        (SGDScheduleFree([{"params": [sgd_param], "momentum": 0.5}], lr=0.1), sgd_param),
    ]
    for opt, param in cases:
        opt.train()
        param.grad = torch.ones(1)
        opt.step()
        opt.eval()
        assert torch.isfinite(param).all()
        assert not torch.equal(param, torch.ones(1))


def test_schedule_free_add_param_group_validates_interpolation():
    opt = AdamWScheduleFree([nn.Parameter(torch.ones(1))], lr=0.01)
    with pytest.raises(ValueError):
        opt.add_param_group({"params": [nn.Parameter(torch.ones(1))], "betas": (0.0, 0.999)})
    assert len(opt.param_groups) == 1

    sgd = SGDScheduleFree([nn.Parameter(torch.ones(1))], lr=0.1)
    with pytest.raises(ValueError):
        sgd.add_param_group({"params": [nn.Parameter(torch.ones(1))], "momentum": 0.0})
    assert len(sgd.param_groups) == 1


def test_schedule_free_mutated_interpolation_fails_before_switching():
    p = nn.Parameter(torch.ones(1))
    opt = AdamWScheduleFree([p], lr=0.01)
    opt.train()
    opt.param_groups[0]["betas"] = (0.0, 0.999)
    with pytest.raises(ValueError):
        opt.eval()
    assert opt.param_groups[0]["train_mode"] is True
    assert torch.equal(p, torch.ones(1))


@pytest.mark.parametrize("optimizer_class,kwargs", [
    (AdamWScheduleFree, {"lr": 0.01}),
    (SGDScheduleFree, {"lr": 0.1}),
])
def test_schedule_free_step_requires_every_group_in_train_mode(optimizer_class, kwargs):
    p, q = nn.Parameter(torch.ones(1)), nn.Parameter(torch.ones(1))
    opt = optimizer_class([p], **kwargs)
    opt.train()
    opt.add_param_group({"params": [q]})
    calls = []

    def closure():
        calls.append(1)
        return torch.tensor(0.0)

    p.grad = torch.ones(1)
    q.grad = torch.ones(1)
    with pytest.raises(RuntimeError, match="not in train mode"):
        opt.step(closure)
    assert calls == []
    assert torch.equal(p, torch.ones(1)) and torch.equal(q, torch.ones(1))
    assert [group["k"] for group in opt.param_groups] == [0, 0]

    opt.train()
    for _ in range(10):
        p.grad = torch.ones(1)
        q.grad = torch.ones(1)
        opt.step()
    train_point = q.detach().clone()
    opt.eval()
    assert [group["train_mode"] for group in opt.param_groups] == [False, False]
    assert not torch.equal(q, train_point)
