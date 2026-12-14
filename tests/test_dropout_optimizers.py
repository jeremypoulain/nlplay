import copy
import importlib
import warnings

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
from nlplay.models.pytorch.optimizer.diffgrad import DiffGrad
from nlplay.models.pytorch.optimizer.lookahead import Lookahead
from nlplay.models.pytorch.optimizer.prodigy import Prodigy
from nlplay.models.pytorch.optimizer.radam import PlainRAdam, RAdam
from nlplay.models.pytorch.optimizer.ranger import Ranger
from nlplay.models.pytorch.optimizer.schedulefree import AdamWScheduleFree
from nlplay.models.pytorch.trainer import PytorchModelTrainer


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


@pytest.mark.parametrize("module,name", [
    ("adabelief", "AdaBelief"), ("adabound", "AdaBound"), ("adabound", "AdaBoundW"), ("diffgrad", "DiffGrad"),
    ("qhadam", "QHAdam"), ("radam", "RAdam"), ("ranger", "Ranger"),
])
def test_optimizers_learn_without_warnings(module, name):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(10, 16), nn.ReLU(), nn.Linear(16, 3))
    x, y = torch.randn(64, 10), torch.randint(0, 3, (64,))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cls = getattr(importlib.import_module(f"nlplay.models.pytorch.optimizer.{module}"), name)
        opt = cls(model.parameters(), lr=1e-2)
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
    for model, opt in zip(models, (RAdam(models[0].parameters(), lr=1e-2), plain)):
        for _ in range(10):
            opt.zero_grad()
            model(x).square().mean().backward()
            opt.step()
    for a, b in zip(models[0].parameters(), models[1].parameters()):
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
    assert any(not torch.equal(a, p) for a, p in zip(train_point, model.parameters()))
    opt.train()
    assert all(torch.allclose(a, p, atol=1e-6) for a, p in zip(train_point, model.parameters()))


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
])
def test_invalid_optimizer_hyperparameters_fail_at_construction(build):
    with pytest.raises(ValueError):
        build([nn.Parameter(torch.randn(3))])
