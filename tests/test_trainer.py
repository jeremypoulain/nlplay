import itertools
import math
import multiprocessing
import os
from datetime import datetime

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import Subset, TensorDataset

import nlplay.models.pytorch.trainer as trainer_module
from nlplay.models.pytorch.classifiers.linear_svm import LinearSGD, LinearSVM
from nlplay.models.pytorch.dataset import SparseCSRDataset
from nlplay.models.pytorch.losses import OneVsRestLoss
from nlplay.models.pytorch.metrics import predict_logits
from nlplay.models.pytorch.sequence_dataset import SequenceDataset
from nlplay.models.pytorch.trainer import PytorchModelTrainer


def _datasets():
    torch.manual_seed(0)
    x = torch.randn(64, 4)
    y = (x[:, 0] > 0).long()
    return TensorDataset(x, y), TensorDataset(x[:32], y[:32])


def _trainer(tmp_path, epochs, val_scores, **kwargs):
    """Trainer whose validation accuracy of each epoch is val_scores[epoch], the model state at each
    validation is recorded in trainer.epoch_states."""
    train_ds, val_ds = _datasets()
    model = nn.Linear(4, 2)
    trainer = PytorchModelTrainer(
        model,
        nn.CrossEntropyLoss(),
        torch.optim.SGD(model.parameters(), lr=0.5),
        train_ds=train_ds,
        val_ds=val_ds,
        batch_size=16,
        epochs=epochs,
        model_output_folder=str(tmp_path / "models"),
        **kwargs,
    )
    scores = iter(val_scores)
    trainer.epoch_states = []

    def fake_accuracy(model, dl, device=None):
        if dl is trainer.val_dl:
            trainer.epoch_states.append({k: v.detach().clone() for k, v in model.state_dict().items()})
            return torch.tensor(next(scores))
        return torch.tensor(0.5)

    return trainer, fake_accuracy


def test_checkpoint_path_uses_model_name_and_suffix(tmp_path):
    trainer, _ = _trainer(tmp_path, 1, [])
    assert trainer.checkpoint_path == os.path.join(str(tmp_path / "models"), "checkpoint_Linear.pt")
    trainer.checkpoint_file_suffix = "run1"
    assert trainer.checkpoint_path.endswith("checkpoint_Linear_run1.pt")
    trainer.save_checkpoint()
    assert os.path.isfile(trainer.checkpoint_path)


def test_best_epoch_without_early_stopping(tmp_path, monkeypatch):
    trainer, fake_accuracy = _trainer(tmp_path, 4, [0.6, 0.9, 0.7, 0.8], early_stopping=False)
    monkeypatch.setattr(trainer_module, "compute_accuracy", fake_accuracy)
    trainer.train_evaluate(check_dl=False)
    assert trainer.best_epoch == 2 and trainer.best_score == pytest.approx(0.9)
    assert not trainer.early_stop and len(trainer.epoch_states) == 4


def test_early_stopping_and_best_weights_restored(tmp_path, monkeypatch):
    trainer, fake_accuracy = _trainer(
        tmp_path, 10, [0.6, 0.8, 0.8, 0.7, 0.75, 0.9], early_stopping_patience=3
    )
    monkeypatch.setattr(trainer_module, "compute_accuracy", fake_accuracy)
    trainer.train_evaluate(check_dl=False)
    # A tie is not an improvement, the earliest best epoch is kept, stop after 3 epochs without one
    assert trainer.early_stop and len(trainer.epoch_states) == 5
    assert trainer.best_epoch == 2 and trainer.best_score == pytest.approx(0.8)
    best, last = trainer.epoch_states[1], trainer.epoch_states[-1]
    for name, value in trainer.model.state_dict().items():
        assert torch.equal(value.cpu(), best[name].cpu())
    assert not all(torch.equal(best[k], last[k]) for k in best)


def test_mixed_precision_on_cpu_trains_in_fp32(tmp_path, monkeypatch):
    trainer, fake_accuracy = _trainer(tmp_path, 2, [0.6, 0.7], use_mixed_precision=True, device="cpu")
    monkeypatch.setattr(trainer_module, "compute_accuracy", fake_accuracy)
    trainer.train_evaluate(check_dl=False)
    assert trainer.amp_dtype is None and not trainer.grad_scaler.is_enabled()
    assert trainer.best_epoch == 2 and os.path.isfile(trainer.checkpoint_path)
    # One recorded loss per batch, read back in batches rather than at every step
    assert len(trainer.all_train_loss_hist) == 2 * len(trainer.train_dl)
    assert all(isinstance(value, float) for value in trainer.all_train_loss_hist)


@pytest.mark.parametrize("mode", [1, "auto", "float16"])
def test_invalid_mixed_precision_mode_is_rejected(tmp_path, mode):
    with pytest.raises(ValueError, match="use_mixed_precision"):
        _trainer(tmp_path, 1, [], use_mixed_precision=mode)


def test_apex_opt_level_is_deprecated(tmp_path):
    with pytest.warns(DeprecationWarning, match="apex_opt_level"):
        _trainer(tmp_path, 1, [], apex_opt_level="O1")


@pytest.mark.parametrize("mode, bf16, capability, expected", [
    (True, True, (8, 9), torch.bfloat16),   # Ada / Ampere
    (True, False, (7, 5), torch.float16),   # Turing, Tensor Cores without bfloat16
    (True, False, (6, 1), None),            # Pascal, e.g. GTX 1080: float32
    ("fp16", False, (6, 1), torch.float16),
    ("bf16", False, (6, 1), None),
    ("bf16", True, (8, 0), torch.bfloat16),
    (False, True, (8, 9), None),
])
def test_mixed_precision_dtype_follows_the_gpu(monkeypatch, mode, bf16, capability, expected):
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation=True: bf16)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: capability)
    assert trainer_module.mixed_precision_dtype(mode, torch.device("cuda")) == expected


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
@pytest.mark.parametrize("mode", ["fp16", True])
def test_mixed_precision_trains_on_gpu(tmp_path, monkeypatch, mode):
    trainer, fake_accuracy = _trainer(tmp_path, 2, [0.6, 0.7], use_mixed_precision=mode, max_grad_clip_norm=1.0)
    monkeypatch.setattr(trainer_module, "compute_accuracy", fake_accuracy)
    trainer.train_evaluate(check_dl=False)
    assert trainer.amp_dtype == trainer_module.mixed_precision_dtype(mode, torch.device("cuda"))
    assert trainer.grad_scaler.is_enabled() == (trainer.amp_dtype == torch.float16)
    assert all(math.isfinite(value) for value in trainer.all_train_loss_hist)
    if trainer.grad_scaler.is_enabled():
        assert "grad_scaler" in torch.load(trainer.checkpoint_path, map_location="cpu", weights_only=True)


def test_load_checkpoint_maps_to_cpu(tmp_path):
    trainer, _ = _trainer(tmp_path, 1, [])
    trainer.save_checkpoint()
    with torch.no_grad():
        trainer.model.weight.zero_()
    trainer.load_checkpoint(trainer.checkpoint_path)
    assert trainer.model.weight.abs().sum() > 0


def test_val_and_test_metrics_of_the_best_model(tmp_path, monkeypatch):
    train_ds, val_ds = _datasets()
    trainer, fake_accuracy = _trainer(tmp_path, 2, [0.6, 0.7], class_names=["neg", "pos"])
    trainer.test_ds = val_ds
    monkeypatch.setattr(trainer_module, "compute_accuracy", fake_accuracy)
    trainer.train_evaluate(check_dl=False)
    for results in (trainer.val_metrics, trainer.test_metrics):
        assert results["confusion_matrix"].shape == (2, 2) and results["confusion_matrix"].sum() == 32
        assert 0 <= results["f1_macro"] <= 1 and results["roc_auc"] is not None


@pytest.mark.parametrize(
    "monitor,values,best_epoch",
    [("f1_macro", [0.5, 0.8, 0.6], 2), ("log_loss", [0.7, 0.4, 0.5], 2)],
)
def test_monitored_metric_selects_the_best_epoch(tmp_path, monkeypatch, monitor, values, best_epoch):
    trainer, _ = _trainer(tmp_path, 3, [], monitor=monitor, early_stopping=False)
    # One fake validation per epoch, the final report uses the real metrics
    scores = list(values)
    real_evaluate = trainer_module.evaluate

    def fake_evaluate(model, dl, device, labels=None):
        if dl is trainer.val_dl and scores:
            return {"accuracy": 0.5, monitor: scores.pop(0)}
        return real_evaluate(model, dl, device, labels)

    monkeypatch.setattr(trainer_module, "evaluate", fake_evaluate)
    trainer.train_evaluate(check_dl=False)
    assert trainer.best_epoch == best_epoch and trainer.best_score == pytest.approx(values[best_epoch - 1])


def test_unknown_monitor_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="monitor"):
        _trainer(tmp_path, 1, [], monitor="f1")


def test_calibration_of_the_best_model(tmp_path, monkeypatch):
    train_ds, val_ds = _datasets()
    trainer, fake_accuracy = _trainer(tmp_path, 2, [0.6, 0.7], calibrate=True)
    trainer.test_ds = val_ds
    monkeypatch.setattr(trainer_module, "compute_accuracy", fake_accuracy)
    trainer.train_evaluate(check_dl=False)
    assert trainer.temperature > 0
    assert trainer.calibration_metrics["after"]["nll"] <= trainer.calibration_metrics["before"]["nll"] + 1e-6
    assert torch.load(trainer.checkpoint_path)["temperature"] == pytest.approx(trainer.temperature)
    assert trainer.reliability_diagram_path.endswith("reliability_Linear_{}.png".format(trainer.run_id))
    assert os.path.isfile(trainer.reliability_diagram_path)


def test_calibration_leaves_checkpoint_from_another_run_alone(tmp_path, monkeypatch):
    trainer, fake_accuracy = _trainer(tmp_path, 1, [float("nan")], calibrate=True)
    trainer.save_checkpoint()
    with open(trainer.checkpoint_path, "rb") as file:
        old_checkpoint = file.read()
    monkeypatch.setattr(trainer_module, "compute_accuracy", fake_accuracy)

    trainer.train_evaluate(check_dl=False)

    assert trainer.temperature > 0
    with open(trainer.checkpoint_path, "rb") as file:
        assert file.read() == old_checkpoint


@pytest.mark.parametrize(("torch_version", "pin_memory"), [("2.4.1+cu121", False), ("2.5.0+cu124", True)])
def test_csr_loader_pinning_depends_on_torch_version(tmp_path, monkeypatch, torch_version, pin_memory):
    trainer, _ = _trainer(tmp_path, 1, [])
    trainer._pin_memory = True
    monkeypatch.setattr(torch, "__version__", torch_version)
    ds = SparseCSRDataset(np.eye(2), [0, 1])
    assert trainer._data_loader(Subset(ds, [0]), shuffle=False).pin_memory is pin_memory
    assert trainer._data_loader(trainer.train_ds, shuffle=False).pin_memory


def test_output_files_share_the_naming_of_the_checkpoint(tmp_path):
    trainer, _ = _trainer(tmp_path, 1, [], checkpoint_file_suffix="run1")
    folder = str(tmp_path / "models")
    assert trainer.checkpoint_path == os.path.join(folder, "checkpoint_Linear_run1.pt")
    trainer.run_id = "20260925_101500"
    assert trainer.lr_finder_plot_path == os.path.join(folder, "lr_finder_Linear_run1_20260925_101500.png")
    assert trainer.reliability_diagram_path == os.path.join(folder, "reliability_Linear_run1_20260925_101500.png")


def test_each_run_keeps_its_plots(tmp_path, monkeypatch):
    run_ids = itertools.count()
    monkeypatch.setattr(trainer_module, "_new_run_id", lambda: "20260925_10000{}".format(next(run_ids)))
    trainer, fake_accuracy = _trainer(tmp_path, 1, [0.6, 0.7], calibrate=True)
    monkeypatch.setattr(trainer_module, "compute_accuracy", fake_accuracy)
    paths = []
    for _ in range(2):
        trainer.best_score, trainer.best_epoch = None, -1
        trainer.train_evaluate(check_dl=False)
        paths.append(trainer.reliability_diagram_path)
    assert paths[0] != paths[1] and all(os.path.isfile(p) for p in paths)


def test_explicit_device_and_seeded_workers(tmp_path):
    train_ds, val_ds = _datasets()
    model = nn.Linear(4, 2)
    # pytest/torch make this process multi-threaded, where fork() warns and may deadlock: forkserver/spawn
    context = "forkserver" if "forkserver" in multiprocessing.get_all_start_methods() else "spawn"
    trainer = PytorchModelTrainer(
        model, nn.CrossEntropyLoss(), torch.optim.SGD(model.parameters(), lr=0.5),
        train_ds=train_ds, val_ds=val_ds, batch_size=16, epochs=2, n_workers=2, device="cpu",
        multiprocessing_context=context,
        model_output_folder=str(tmp_path / "models"),
    )
    trainer.train_evaluate()
    assert trainer.train_dl.num_workers == 2 and trainer.train_dl.persistent_workers
    assert trainer.train_dl.worker_init_fn is trainer_module._seed_worker
    assert trainer.train_dl.multiprocessing_context.get_start_method() == context
    assert not trainer.train_dl.pin_memory
    assert next(model.parameters()).device.type == "cpu"


def test_epoch_callback_sees_every_epoch_score(tmp_path, monkeypatch):
    trainer, fake_accuracy = _trainer(tmp_path, 3, [0.6, 0.9, 0.7], early_stopping=False)
    monkeypatch.setattr(trainer_module, "compute_accuracy", fake_accuracy)
    calls = []
    trainer.train_evaluate(check_dl=False, epoch_callback=lambda epoch, score: calls.append((epoch, score)))
    assert calls == [(1, pytest.approx(0.6)), (2, pytest.approx(0.9)), (3, pytest.approx(0.7))]
    assert not trainer.stopped_by_callback and len(trainer.history) == 3


def test_epoch_callback_stops_and_keeps_the_best_epoch(tmp_path, monkeypatch):
    trainer, fake_accuracy = _trainer(tmp_path, 5, [0.6, 0.9, 0.7, 0.95, 0.99], early_stopping=False)
    monkeypatch.setattr(trainer_module, "compute_accuracy", fake_accuracy)
    trainer.train_evaluate(check_dl=False, epoch_callback=lambda epoch, score: epoch == 3)
    # The epoch that asked to stop is the last one, the best one before it is restored and evaluated
    assert trainer.stopped_by_callback and not trainer.early_stop and len(trainer.history) == 3
    assert trainer.best_epoch == 2 and trainer.best_score == pytest.approx(0.9)
    for name, value in trainer.model.state_dict().items():
        assert torch.equal(value.cpu(), trainer.epoch_states[1][name].cpu())
    assert trainer.val_metrics is not None


def test_epoch_callback_without_validation_data(tmp_path):
    train_ds, _ = _datasets()
    model = nn.Linear(4, 2)
    trainer = PytorchModelTrainer(model, nn.CrossEntropyLoss(), torch.optim.SGD(model.parameters(), lr=0.5),
                                  train_ds=train_ds, batch_size=16, epochs=2,
                                  model_output_folder=str(tmp_path / "models"))
    calls = []
    trainer.train_evaluate(check_dl=False, epoch_callback=lambda epoch, score: calls.append((epoch, score)))
    assert calls == [(1, None), (2, None)]


def test_patience_none_disables_early_stopping(tmp_path, monkeypatch):
    trainer, fake_accuracy = _trainer(tmp_path, 5, [0.6, 0.9, 0.7, 0.7, 0.7], early_stopping_patience=None)
    monkeypatch.setattr(trainer_module, "compute_accuracy", fake_accuracy)
    trainer.train_evaluate(check_dl=False)
    assert not trainer.early_stop and len(trainer.epoch_states) == 5
    assert trainer.best_epoch == 2 and trainer.best_score == pytest.approx(0.9)


@pytest.mark.parametrize("patience", [0, -1, 1.5, True, "3"])
def test_invalid_patience_is_rejected(tmp_path, patience):
    with pytest.raises(ValueError, match="early_stopping_patience"):
        _trainer(tmp_path, 1, [], early_stopping_patience=patience)


def test_min_delta_ignores_small_improvements(tmp_path, monkeypatch):
    trainer, fake_accuracy = _trainer(tmp_path, 5, [0.6, 0.605, 0.61, 0.7, 0.7],
                                      early_stopping_patience=2, early_stopping_min_delta=0.02)
    monkeypatch.setattr(trainer_module, "compute_accuracy", fake_accuracy)
    trainer.train_evaluate(check_dl=False)
    # Epochs 2 and 3 gain less than 0.02 over epoch 1: no improvement, stop after epoch 3
    assert trainer.early_stop and len(trainer.epoch_states) == 3
    assert trainer.best_epoch == 1 and trainer.best_score == pytest.approx(0.6)


@pytest.mark.parametrize("min_delta", [-0.1, math.inf, math.nan, True, "0.1", None])
def test_invalid_min_delta_is_rejected(tmp_path, min_delta):
    with pytest.raises(ValueError, match="early_stopping_min_delta"):
        _trainer(tmp_path, 1, [], early_stopping_min_delta=min_delta)


def test_lr_finder_runs_in_the_training_precision(tmp_path, monkeypatch):
    calls = []

    class FakeLRFinder:
        def __init__(self, *args, **kwargs):
            pass

        def range_test(self, train_loader, **kwargs):
            calls.append(kwargs)

        def plot(self, **kwargs):
            pass

    monkeypatch.setattr(trainer_module, "LRFinder", FakeLRFinder)
    monkeypatch.setattr(trainer_module, "mixed_precision_dtype", lambda mode, device: torch.bfloat16)
    trainer, fake_accuracy = _trainer(tmp_path, 1, [0.6], use_mixed_precision=True, device="cpu")
    monkeypatch.setattr(trainer_module, "compute_accuracy", fake_accuracy)
    trainer.train_evaluate(check_dl=False, run_lr_finder=True, lr_finder_kwargs={"num_iter": 5})
    assert calls[0]["amp"] is True and calls[0]["amp_dtype"] == torch.bfloat16 and calls[0]["num_iter"] == 5


def test_checkpoint_write_is_atomic(tmp_path, monkeypatch):
    trainer, _ = _trainer(tmp_path, 1, [])
    trainer.save_checkpoint()
    before = open(trainer.checkpoint_path, "rb").read()

    def crash(obj, path):
        open(path, "wb").write(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(trainer_module.torch, "save", crash)
    with pytest.raises(OSError):
        trainer.save_checkpoint()
    # The previous checkpoint is intact, only the temporary file holds the partial write
    assert open(trainer.checkpoint_path, "rb").read() == before


def _train_linear(tmp_path, batch_size, accumulation_steps, epochs=1, scheduler=False):
    train_ds, _ = _datasets()
    torch.manual_seed(0)
    model = nn.Linear(4, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
    lr_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0) if scheduler else None
    trainer = PytorchModelTrainer(model, nn.CrossEntropyLoss(), optimizer, lr_scheduler=lr_scheduler,
                                  train_ds=train_ds, batch_size=batch_size, epochs=epochs,
                                  gradient_accumulation_steps=accumulation_steps,
                                  model_output_folder=str(tmp_path / "models"))
    trainer.train_evaluate(check_dl=False)
    return trainer


def test_gradient_accumulation_matches_a_larger_batch(tmp_path):
    # Plain SGD on a mean loss: 2 accumulated batches of 8 are one batch of 16 (same shuffled order, same seed)
    accumulated = _train_linear(tmp_path / "a", batch_size=8, accumulation_steps=2, epochs=2)
    large = _train_linear(tmp_path / "b", batch_size=16, accumulation_steps=1, epochs=2)
    for name, value in large.model.state_dict().items():
        torch.testing.assert_close(accumulated.model.state_dict()[name], value)


def _train_linear_sgd(tmp_path, batch_size, accumulation_steps, epochs=2):
    train_ds, _ = _datasets()
    torch.manual_seed(0)
    model = LinearSVM(4, 2)
    optimizer = LinearSGD(model, alpha=1e-3, learning_rate="constant", eta0=0.05)
    trainer = PytorchModelTrainer(
        model, OneVsRestLoss("hinge", reduction="sum"), optimizer,
        train_ds=train_ds, batch_size=batch_size, epochs=epochs,
        gradient_accumulation_steps=accumulation_steps,
        model_output_folder=str(tmp_path / "models"),
    )
    trainer.train_evaluate(check_dl=False)
    return trainer


def test_linear_sgd_accumulation_matches_a_larger_batch(tmp_path):
    # LinearSGD steps on the summed loss: 2 accumulated batches of 8 (sample count 16 per step)
    # are one batch of 16, the loss is not averaged over the accumulated batches
    accumulated = _train_linear_sgd(tmp_path / "a", batch_size=8, accumulation_steps=2)
    large = _train_linear_sgd(tmp_path / "b", batch_size=16, accumulation_steps=1)
    for name, value in large.model.state_dict().items():
        torch.testing.assert_close(accumulated.model.state_dict()[name], value)
    assert accumulated.optimizer.state[accumulated.model.weight]["t"] == 129.0


def test_gradient_accumulation_steps_the_scheduler_per_optimizer_step(tmp_path):
    # 64 examples in batches of 16: groups of 3 and 1 batches, 2 optimizer steps per epoch
    trainer = _train_linear(tmp_path, batch_size=16, accumulation_steps=3, epochs=2, scheduler=True)
    assert trainer.lr_scheduler.last_epoch == 4


@pytest.mark.parametrize("steps", [0, -1, 1.5, True, "2"])
def test_invalid_gradient_accumulation_is_rejected(tmp_path, steps):
    with pytest.raises(ValueError, match="gradient_accumulation_steps"):
        _trainer(tmp_path, 1, [], gradient_accumulation_steps=steps)


def test_predict_uses_the_calibrated_model(tmp_path, monkeypatch):
    train_ds, val_ds = _datasets()
    trainer, fake_accuracy = _trainer(tmp_path, 2, [0.6, 0.7], calibrate=True)
    monkeypatch.setattr(trainer_module, "compute_accuracy", fake_accuracy)
    trainer.train_evaluate(check_dl=False)
    assert trainer.inference_model is trainer.calibrated_model

    x, _ = val_ds.tensors
    with torch.no_grad():
        logits = trainer.model(x.to(next(trainer.model.parameters()).device)).cpu()
        expected = torch.softmax(logits / trainer.temperature, dim=1).numpy()
    _, _, y_prob = trainer.predict(trainer.val_dl)
    np.testing.assert_allclose(y_prob, expected, rtol=1e-5, atol=1e-6)

    # A new trainer loading the checkpoint predicts the same calibrated probabilities
    restored, _ = _trainer(tmp_path / "restored", 1, [])
    assert restored.inference_model is restored.model
    restored.load_checkpoint(trainer.checkpoint_path)
    _, _, restored_prob = restored.predict(trainer.val_dl)
    np.testing.assert_allclose(restored_prob, y_prob, rtol=1e-5, atol=1e-6)


def test_subsets_keep_the_padding_and_bucketing_of_their_dataset(tmp_path):
    rng = np.random.default_rng(0)
    sequences = [rng.integers(1, 20, size=n) for n in rng.integers(1, 30, size=40)]
    labels = [int(len(s) > 15) for s in sequences]
    dataset = SequenceDataset(sequences, labels)
    fold = Subset(Subset(dataset, list(range(5, 40))), list(range(0, 35, 2)))  # nested, as a fold of a fold
    positions = [list(range(5, 40))[i] for i in range(0, 35, 2)]

    trainer, _ = _trainer(tmp_path, 1, [])
    trainer.batch_size = 4
    loader = trainer._data_loader(fold, shuffle=False)
    seen = []
    for x, y in loader:
        assert x.shape[1] == max(len(sequences[positions[i]]) for i in loader.batch_sampler.last_order[
            len(seen): len(seen) + len(y)])  # padded to the longest of the batch, not of the dataset
        seen.extend(y.tolist())
    order = loader.batch_sampler.last_order
    assert sorted(order) == list(range(len(positions)))
    assert seen == [labels[positions[i]] for i in order]
    lengths = [len(sequences[positions[i]]) for i in order]
    assert lengths == sorted(lengths)  # bucketed by length

    # Predictions of the fold come back in the fold order
    model = nn.Sequential(nn.EmbeddingBag(20, 2))
    logits, targets = predict_logits(model, loader, "cpu")
    assert targets.tolist() == [labels[p] for p in positions]


def test_mixed_precision_dtype_queries_bf16_on_the_requested_device(monkeypatch):
    state = {"current": 0, "entered": []}

    class FakeDeviceContext:
        def __init__(self, device):
            self.device = device

        def __enter__(self):
            state["entered"].append(self.device)
            state["current"] = self.device.index or 0

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(torch.cuda, "device", lambda device: FakeDeviceContext(device))
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation=True: state["current"] == 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (6, 1))
    # cuda:0 supports bf16 in this fake, the requested GTX 1080 on cuda:1 does not (and has no Tensor Cores)
    assert trainer_module.mixed_precision_dtype(True, torch.device("cuda:1")) is None
    assert state["entered"] == [torch.device("cuda:1")]
    assert trainer_module.mixed_precision_dtype(True, torch.device("cuda:0")) == torch.bfloat16


def test_lr_finder_reset_false_is_rejected_by_the_trainer(tmp_path, monkeypatch):
    trainer, fake_accuracy = _trainer(tmp_path, 1, [0.6])
    monkeypatch.setattr(trainer_module, "compute_accuracy", fake_accuracy)
    before = {k: v.clone() for k, v in trainer.model.state_dict().items()}
    with pytest.raises(ValueError, match=r"reset=False"):
        trainer.train_evaluate(check_dl=False, run_lr_finder=True, lr_finder_kwargs={"reset": False})
    for name, value in before.items():
        assert torch.equal(trainer.model.state_dict()[name], value)
    assert trainer.history == []


def test_run_ids_are_unique_within_one_second(monkeypatch):
    class FakeDatetime:
        @staticmethod
        def now():
            return datetime(2026, 1, 1, 12, 0, 0)

    monkeypatch.setattr(trainer_module, "datetime", FakeDatetime)
    first, second = trainer_module._new_run_id(), trainer_module._new_run_id()
    assert first != second and first.startswith("20260101_120000_")


def test_data_shapes_formats_dict_inputs_by_key(tmp_path):
    assert trainer_module._data_shapes({"input_ids": torch.zeros(2, 3)}) == "{'input_ids': (2, 3)}"

    class DictDataset(torch.utils.data.Dataset):
        def __len__(self):
            return 8

        def __getitem__(self, i):
            return {"input_ids": torch.randn(4)}, int(i % 2)

    class DictModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(4, 2)

        def forward(self, input_ids):
            return self.fc(input_ids)

    model = DictModel()
    trainer = PytorchModelTrainer(
        model, nn.CrossEntropyLoss(), torch.optim.SGD(model.parameters(), lr=0.1),
        train_ds=DictDataset(), batch_size=4, epochs=1, device="cpu",
        model_output_folder=str(tmp_path / "models"),
    )
    trainer.train_evaluate()  # check_dl=True formats the dict batch instead of raising AttributeError
    assert len(trainer.all_train_loss_hist) == 2


def test_history_is_cleared_when_a_later_run_fails_before_training(tmp_path, monkeypatch):
    trainer, fake_accuracy = _trainer(tmp_path, 1, [0.6])
    monkeypatch.setattr(trainer_module, "compute_accuracy", fake_accuracy)
    trainer.train_evaluate(check_dl=False)
    assert len(trainer.history) == 1

    def boom(data):
        raise RuntimeError("loader check boom")

    monkeypatch.setattr(trainer_module, "_data_shapes", boom)
    with pytest.raises(RuntimeError, match="loader check boom"):
        trainer.train_evaluate(check_dl=True)
    assert trainer.history == [] and trainer.best_epoch == -1


def test_loaded_grad_scaler_state_is_applied_by_the_next_run(tmp_path, monkeypatch):
    train_ds, _ = _datasets()
    model = nn.Linear(4, 2)
    trainer = PytorchModelTrainer(
        model, nn.CrossEntropyLoss(), torch.optim.SGD(model.parameters(), lr=0.1),
        train_ds=train_ds, batch_size=16, epochs=1, device="cpu",
        model_output_folder=str(tmp_path / "models"),
    )
    os.makedirs(os.path.dirname(trainer.checkpoint_path), exist_ok=True)
    torch.save({"model": model.state_dict(), "grad_scaler": {"scale": 123.0}}, trainer.checkpoint_path)
    trainer.load_checkpoint(trainer.checkpoint_path)
    assert trainer.grad_scaler is None  # a fresh trainer has no scaler yet: the state stays pending

    class FakeScaler:
        instances = []

        def __init__(self, device, enabled=True):
            self.enabled = enabled
            self.loaded = []
            FakeScaler.instances.append(self)

        def is_enabled(self):
            return self.enabled

        def load_state_dict(self, state):
            self.loaded.append(state)

        def state_dict(self):
            return {"scale": 456.0}

        def scale(self, loss):
            return loss

        def step(self, optimizer):
            optimizer.step()

        def update(self):
            pass

        def get_scale(self):
            return 1.0

    monkeypatch.setattr(torch.amp, "GradScaler", FakeScaler)
    monkeypatch.setattr(trainer_module, "mixed_precision_dtype", lambda mode, device: torch.float16)
    trainer.train_evaluate(check_dl=False)
    assert FakeScaler.instances[0].loaded == [{"scale": 123.0}]


def test_scheduler_is_not_stepped_when_the_scaler_skips_an_update(tmp_path, monkeypatch):
    train_ds, _ = _datasets()
    model = nn.Linear(4, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)
    trainer = PytorchModelTrainer(
        model, nn.CrossEntropyLoss(), optimizer, lr_scheduler=scheduler,
        train_ds=train_ds, batch_size=16, epochs=1, device="cpu",
        model_output_folder=str(tmp_path / "models"),
    )

    class FakeScaler:
        def __init__(self, device, enabled=True):
            self.enabled = enabled
            self._scale = 8.0
            self._skip = False
            self._steps = 0

        def is_enabled(self):
            return self.enabled

        def state_dict(self):
            return {"scale": self._scale}

        def scale(self, loss):
            return loss

        def get_scale(self):
            return self._scale

        def step(self, opt):
            self._steps += 1
            if self._steps == 1:
                self._skip = True  # as with nonfinite gradients: the scaler skips this update
            else:
                opt.step()

        def update(self):
            if self._skip:
                self._scale /= 2
                self._skip = False

    monkeypatch.setattr(torch.amp, "GradScaler", FakeScaler)
    monkeypatch.setattr(trainer_module, "mixed_precision_dtype", lambda mode, device: torch.float16)
    trainer.train_evaluate(check_dl=False)
    # 64 examples in batches of 16: four updates, the first skipped, so three scheduler steps
    assert scheduler.last_epoch == 3


def test_variable_batch_count_epoch_steps_every_group(tmp_path):
    class VariableSampler:
        """Two batches in the first epoch, three in the second, planned alike LengthBucketBatchSampler."""

        def __init__(self):
            self.epoch = 0
            self._planned = None

        def _plan(self):
            count = 2 if self.epoch % 2 == 0 else 3
            self.epoch += 1
            return [[i] for i in range(count)]

        def __iter__(self):
            batches = self._planned if self._planned is not None else self._plan()
            self._planned = None
            yield from batches

        def __len__(self):
            if self._planned is None:
                self._planned = self._plan()
            return len(self._planned)

    class VariableDataset(torch.utils.data.Dataset):
        def __len__(self):
            return 3

        def __getitem__(self, i):
            return torch.tensor([float(i), 1.0]), i % 2

        def batch_sampler(self, batch_size, shuffle):
            return VariableSampler()

    torch.manual_seed(0)
    model = nn.Linear(2, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
    steps = []
    optimizer.register_step_pre_hook(lambda opt, args, kwargs: steps.append(1))
    trainer = PytorchModelTrainer(
        model, nn.CrossEntropyLoss(), optimizer, train_ds=VariableDataset(), batch_size=1, epochs=2,
        gradient_accumulation_steps=2, device="cpu", report_train_accuracy=False,
        model_output_folder=str(tmp_path / "models"),
    )
    trainer.train_evaluate(check_dl=False)
    # epoch 1: one group of two batches; epoch 2: a group of two plus a final single batch, all stepped
    assert len(steps) == 3
    assert len(trainer.all_train_loss_hist) == 5


def test_gradient_accumulation_weights_batches_by_example_count(tmp_path):
    def run(batch_size, accumulation_steps):
        torch.manual_seed(0)
        x = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
        ds = TensorDataset(x, torch.tensor([0, 1, 0]))
        model = nn.Linear(2, 2)
        trainer = PytorchModelTrainer(
            model, nn.CrossEntropyLoss(), torch.optim.SGD(model.parameters(), lr=0.5), train_ds=ds,
            batch_size=batch_size, epochs=1, gradient_accumulation_steps=accumulation_steps, device="cpu",
            report_train_accuracy=False, model_output_folder=str(tmp_path / "models"),
        )
        trainer.train_evaluate(check_dl=False)
        return {k: v.clone() for k, v in model.state_dict().items()}

    accumulated = run(batch_size=2, accumulation_steps=2)  # batches of 2 and 1 examples
    large = run(batch_size=3, accumulation_steps=1)  # the same three examples in one batch
    for name, value in large.items():
        torch.testing.assert_close(accumulated[name], value)


class _RecordingScaler:
    instances = []

    def __init__(self, device, enabled=True):
        self.enabled = enabled
        self.loaded = []
        _RecordingScaler.instances.append(self)

    def is_enabled(self):
        return self.enabled

    def load_state_dict(self, state):
        self.loaded.append(state)

    def state_dict(self):
        return {"scale": 456.0}

    def scale(self, loss):
        return loss

    def step(self, optimizer):
        optimizer.step()

    def update(self):
        pass

    def get_scale(self):
        return 1.0


def _scaler_trainer(tmp_path, monkeypatch):
    train_ds, _ = _datasets()
    model = nn.Linear(4, 2)
    trainer = PytorchModelTrainer(
        model, nn.CrossEntropyLoss(), torch.optim.SGD(model.parameters(), lr=0.1),
        train_ds=train_ds, batch_size=16, epochs=1, device="cpu",
        model_output_folder=str(tmp_path / "models"),
    )
    os.makedirs(os.path.dirname(trainer.checkpoint_path), exist_ok=True)
    _RecordingScaler.instances = []
    monkeypatch.setattr(torch.amp, "GradScaler", _RecordingScaler)
    return trainer, model


def test_a_checkpoint_without_scaler_state_replaces_the_pending_one(tmp_path, monkeypatch):
    trainer, model = _scaler_trainer(tmp_path, monkeypatch)
    path_a, path_b = str(tmp_path / "a.pt"), str(tmp_path / "b.pt")
    torch.save({"model": model.state_dict(), "grad_scaler": {"scale": 123.0}}, path_a)
    torch.save({"model": model.state_dict()}, path_b)
    trainer.load_checkpoint(path_a)
    trainer.load_checkpoint(path_b)
    monkeypatch.setattr(trainer_module, "mixed_precision_dtype", lambda mode, device: torch.float16)
    trainer.train_evaluate(check_dl=False)
    assert _RecordingScaler.instances[0].loaded == []


def test_a_float32_run_discards_the_pending_scaler_state(tmp_path, monkeypatch):
    trainer, model = _scaler_trainer(tmp_path, monkeypatch)
    path = str(tmp_path / "a.pt")
    torch.save({"model": model.state_dict(), "grad_scaler": {"scale": 123.0}}, path)
    trainer.load_checkpoint(path)
    monkeypatch.setattr(trainer_module, "mixed_precision_dtype", lambda mode, device: None)
    trainer.train_evaluate(check_dl=False)
    monkeypatch.setattr(trainer_module, "mixed_precision_dtype", lambda mode, device: torch.float16)
    trainer.train_evaluate(check_dl=False)
    assert [s.loaded for s in _RecordingScaler.instances] == [[], []]


def test_autocast_construction_failure_restores_the_cuda_device(tmp_path, monkeypatch):
    trainer, _ = _trainer(tmp_path, 1, [0.6])
    events = []

    class FakeDeviceContext:
        def __init__(self, device):
            self.device = device

        def __enter__(self):
            events.append(("enter", self.device))

        def __exit__(self, *exc):
            events.append(("exit", self.device))
            return False

    def failing_autocast(*args, **kwargs):
        raise RuntimeError("bfloat16 is not supported on this device")

    monkeypatch.setattr(torch.cuda, "device", lambda device: FakeDeviceContext(device))
    monkeypatch.setattr(torch, "autocast", failing_autocast)
    trainer.amp_dtype = torch.bfloat16
    device = torch.device("cuda:1")
    with pytest.raises(RuntimeError, match="bfloat16"):
        with trainer._autocast(device):
            pass
    assert events == [("enter", device), ("exit", device)]
    # The LR finder enters the same contexts
    events.clear()
    finder = trainer_module.LRFinder.__new__(trainer_module.LRFinder)
    finder._run_device = device
    with pytest.raises(RuntimeError, match="bfloat16"):
        with finder._autocast_context(True, torch.bfloat16, "cuda"):
            pass
    assert events == [("enter", device), ("exit", device)]
