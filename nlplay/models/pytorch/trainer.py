import logging
import math
import numbers
import os
import random
import time
import warnings
from collections.abc import Callable, Sized
from contextlib import ExitStack, contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, cast
from uuid import uuid4

import numpy as np
import torch
from torch.torch_version import TorchVersion
from torch.utils.data import Dataset, DataLoader, Subset

from nlplay.models.pytorch.dataset import SparseCSRDataset
from nlplay.models.pytorch.lr_finder import LRFinder, compute_training_loss, linear_sgd_optimizers, set_learning_rate
from nlplay.models.pytorch.utils import set_seed, get_gpu_info
from nlplay.models.pytorch.calibration import (
    SMARTScaler, TemperatureScaledModel, TemperatureScaler, evaluate_calibration, fit_smart, fit_temperature,
    log_calibration, plot_reliability_diagram,
)
from nlplay.models.pytorch.metrics import (
    LOWER_IS_BETTER, MONITOR_METRICS, _to_device, compute_accuracy, evaluate, log_metrics, predict,
)
from nlplay.utils.utils import get_elapsed_time

logger = logging.getLogger(__name__)

MIXED_PRECISION_MODES = (False, True, "bf16", "fp16")


def mixed_precision_dtype(mode, device: torch.device):
    """
    Autocast dtype of a use_mixed_precision mode on a device, None to train in float32.
    True picks bfloat16 when the GPU supports it natively (Ampere and newer), else float16 on GPUs with Tensor
    Cores (compute capability >= 7.0), else float32: older GPUs such as Pascal gain nothing from it. "bf16" and
    "fp16" force the dtype on CUDA, a bfloat16 request on a GPU without native support falls back to float32.
    Mixed precision is CUDA only, float32 elsewhere.
    """
    if mode is False:
        return None
    if device.type != "cuda":
        logger.warning("Mixed precision is only used on CUDA devices, training in float32 on %s", device)
        return None
    # is_bf16_supported checks the current CUDA device, which need not be the requested one (cuda:1 while
    # cuda:0 is current): query it inside the target device's context. On a host without CUDA (the mocked
    # capability tests) entering the context fails and the plain query is the answer available there.
    try:
        device_ctx = torch.cuda.device(device)
        device_ctx.__enter__()
    except Exception:
        bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    else:
        try:
            bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
        finally:
            device_ctx.__exit__(None, None, None)
    if mode == "bf16" or (mode is True and bf16):
        if bf16:
            return torch.bfloat16
        logger.warning("This GPU has no native bfloat16 support, training in float32")
        return None
    if mode == "fp16" or torch.cuda.get_device_capability(device)[0] >= 7:
        return torch.float16
    logger.warning("This GPU has no Tensor Cores (compute capability < 7.0), training in float32")
    return None


def _atomic_save(obj, path: str) -> None:
    """torch.save through a temporary file renamed over path, so that a crash mid-write keeps the previous file."""
    tmp_path = f"{path}.tmp"
    torch.save(obj, tmp_path)
    os.replace(tmp_path, path)


def _new_run_id() -> str:
    # The timestamp alone collides for two runs started within one second, whose plot files would overwrite
    # each other: add a unique suffix (the checkpoint name does not use the run id and stays unchanged)
    return "{}_{}".format(datetime.now().strftime("%Y%m%d_%H%M%S"), uuid4().hex[:8])


def _data_shapes(data) -> str:
    """Shapes of one batch input, a tuple of tensors for pair models giving one shape per sentence."""
    if isinstance(data, dict):
        return "{" + ", ".join("{!r}: {}".format(key, _data_shapes(value)) for key, value in data.items()) + "}"
    if isinstance(data, (tuple, list)):
        return str([tuple(d.shape) if hasattr(d, "shape") else _data_shapes(d) for d in data])
    return str(tuple(data.shape))


def _seed_worker(worker_id: int):
    # torch seeds each worker from the loader seed, random and numpy are not
    seed = torch.initial_seed() % 2 ** 32
    random.seed(seed)
    np.random.seed(seed)


class PytorchModelTrainer(object):
    def __init__(
        self,
        model=None,
        criterion=None,
        optimizer=None,
        lr_scheduler=None,
        train_ds: Dataset | None = None,
        *,
        val_ds: Dataset | None = None,
        test_ds: Dataset | None = None,
        batch_size: int = 64,
        n_workers: int = 0,
        epochs: int = 5,
        model_output_folder: str | Path = "",
        max_grad_clip_norm: float | None = None,
        checkpoint_file_suffix: str = "",
        early_stopping=True,
        early_stopping_patience: int | None = 3,
        use_mixed_precision: bool | str = False,
        apex_opt_level: str | None = None,
        log_interval: int = 50,
        class_names: list | None = None,
        monitor: str = "accuracy",
        calibrate: bool | str = False,
        report_train_accuracy: bool = True,
        device: str | torch.device | None = None,
        multiprocessing_context=None,
        early_stopping_min_delta: float = 0.0,
        gradient_accumulation_steps: int = 1,
    ):
        """
        :param early_stopping_patience: epochs without improvement before stopping, None never stops early
            (the best epoch is still checkpointed and restored).
        :param early_stopping_min_delta: smallest change of the monitored metric counted as an improvement, for
            the best epoch and early stopping, e.g. 1e-3 to ignore accuracy gains of less than 0.1 point.
        :param gradient_accumulation_steps: batches whose gradients are summed before each optimizer step, for an
            effective batch of batch_size * gradient_accumulation_steps examples. Clipping and the learning rate
            scheduler act on optimizer steps only: a scheduler built for ceil(batches per epoch / steps) * epochs
            steps. The last group of an epoch may be shorter, its loss is averaged over its own batches,
            except for LinearSGD, whose summed loss (and sample count) covers the whole group.
        :param use_mixed_precision: native automatic mixed precision of the training steps and the per-epoch
            evaluations on CUDA: False (float32, the default), True (bfloat16 on GPUs that support it, else
            float16 on GPUs with Tensor Cores, else float32), "bf16" or "fp16". float16 uses a gradient scaler.
            The final metrics and the calibration are computed in float32.
        :param apex_opt_level: deprecated and ignored, Nvidia Apex is replaced by native mixed precision.
        :param class_names: class names of the final metrics report, the class indices by default.
        :param monitor: validation metric selecting the best epoch and driving early stopping, one of
            metrics.MONITOR_METRICS, e.g. "f1_macro" or "balanced_accuracy" for imbalanced datasets.
        :param calibrate: True or "temperature" fits a global temperature, and "smart" fits per-example
            temperatures. Fit on validation data and report on test data when supplied.
        :param n_workers: DataLoader worker processes, 0 loads the batches in the main process.
        :param device: training device, e.g. "cuda:1" or "mps", the first CUDA device or the CPU when None.
        :param multiprocessing_context: start method ("forkserver", "spawn", ...) of the DataLoader workers,
            forwarded when n_workers > 0. None keeps PyTorch's default (fork on Linux); pass "forkserver" or
            "spawn" when the calling process is multi-threaded, where fork() warns and may deadlock.
        """
        if isinstance(early_stopping_min_delta, bool) or not isinstance(early_stopping_min_delta, numbers.Real) \
                or not math.isfinite(early_stopping_min_delta) or early_stopping_min_delta < 0:
            raise ValueError(
                f"early_stopping_min_delta must be a finite number >= 0, got {early_stopping_min_delta!r}"
            )
        if isinstance(gradient_accumulation_steps, bool) \
                or not isinstance(gradient_accumulation_steps, numbers.Integral) or gradient_accumulation_steps < 1:
            raise ValueError(
                f"gradient_accumulation_steps must be a positive integer, got {gradient_accumulation_steps!r}"
            )
        if monitor not in MONITOR_METRICS:
            raise ValueError(f"monitor must be one of {MONITOR_METRICS}, got {monitor!r}")
        if calibrate not in (False, True, "temperature", "smart"):
            raise ValueError("calibrate must be a boolean, 'temperature', or 'smart'")
        if use_mixed_precision not in MIXED_PRECISION_MODES or isinstance(use_mixed_precision, int) and \
                not isinstance(use_mixed_precision, bool):
            raise ValueError(f"use_mixed_precision must be one of {MIXED_PRECISION_MODES}, got {use_mixed_precision!r}")
        if apex_opt_level is not None:
            warnings.warn("apex_opt_level is deprecated and ignored, mixed precision is native (torch.autocast)",
                          DeprecationWarning, stacklevel=2)
        if early_stopping_patience is not None and (
            isinstance(early_stopping_patience, bool)
            or not isinstance(early_stopping_patience, numbers.Integral)
            or early_stopping_patience < 1
        ):
            raise ValueError(
                f"early_stopping_patience must be a positive integer or None, got {early_stopping_patience!r}"
            )

        self.model = model
        self.criterion = criterion
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler
        self.batch_size = batch_size
        self.num_workers = n_workers
        self.multiprocessing_context = multiprocessing_context
        self.device = device
        self.n_epochs = epochs

        self.train_ds = train_ds
        self.val_ds = val_ds
        self.test_ds = test_ds
        self.train_dl = None
        self.test_dl = None
        self.val_dl = None

        self.all_train_loss_hist = []
        # One entry per epoch: epoch, validation score, training loop seconds (evaluation excluded), cumulated
        self.history = []
        self.apply_early_stopping = early_stopping and early_stopping_patience is not None
        self.early_stop = False
        self.best_score = None
        self.best_epoch = -1
        self.es_counter = 0
        self.es_patience = early_stopping_patience
        self.es_improvement_delta = float(early_stopping_min_delta)
        self.gradient_accumulation_steps = int(gradient_accumulation_steps)
        self.model_output_folder = model_output_folder
        self.checkpoint_file_suffix = checkpoint_file_suffix
        self.max_grad_clip_norm = max_grad_clip_norm
        self.log_interval = log_interval
        self.class_names = class_names
        self.val_metrics = None
        self.test_metrics = None
        self.monitor = monitor
        self.calibrate = calibrate
        self.report_train_accuracy = report_train_accuracy
        self.calibrated_model = None
        self.temperature = None
        self.calibration_metrics = None

        # Timestamp of the plots of a train_evaluate run, earlier runs keep theirs
        self.run_id = _new_run_id()
        self._checkpoint_run_id = uuid4().hex

        self.use_mixed_precision = use_mixed_precision
        # Resolved on the training device by train_evaluate, None trains in float32
        self.amp_dtype = None
        self.grad_scaler = None
        # FP16 scaler state loaded by load_checkpoint before train_evaluate creates its scaler, applied
        # to that scaler before the first resumed update
        self._pending_grad_scaler_state = None


    def train_evaluate(
        self,
        seed=42,
        check_dl=True,
        run_lr_finder=False,
        show_lr_plot: bool = False,
        lr_finder_kwargs: dict | None = None,
        apply_lr_finder: bool = False,
        epoch_callback: Callable[[int, float | None], bool | None] | None = None,
    ):
        """
        :param seed: random seed.
        :param check_dl: log the shapes of a first batch.
        :param run_lr_finder: run a learning rate range test first, the model and optimizer are restored after it.
        :param show_lr_plot: show the range test plot, training waits for its window to be closed outside of
            notebooks. The plot is always saved, see lr_finder_plot_path.
        :param lr_finder_kwargs: LRFinder.range_test arguments, e.g. dict(start_lr=1e-6, end_lr=10, num_iter=100).
        :param apply_lr_finder: train with the suggested learning rate, also as the scheduler base rate.
        :param epoch_callback: called after each epoch with (epoch, validation score), the score being None
            without validation data, e.g. to report to an Optuna trial (see nlplay.experiments.tuning). A true return value
            stops the training after this epoch, as early stopping does: the best epoch is still restored and
            evaluated, and stopped_by_callback is set.
        """

        if self.model is None or self.criterion is None or self.optimizer is None:
            raise ValueError("model, criterion and optimizer are required for training")
        if min(self.n_epochs, self.batch_size, self.log_interval) < 1 or self.num_workers < 0:
            raise ValueError("epochs, batch_size and log_interval must be positive, and n_workers non-negative")
        for name, dataset in (("train", self.train_ds), ("validation", self.val_ds), ("test", self.test_ds)):
            if (dataset is None and name == "train") or (dataset is not None and len(cast(Sized, dataset)) == 0):
                raise ValueError(f"{name} dataset must be nonempty")
        if self.calibrate and self.val_ds is None:
            raise ValueError("Calibration requires a validation dataset")
        self.best_score, self.best_epoch = None, -1
        self.es_counter, self.early_stop = 0, False
        self.stopped_by_callback = False
        self.all_train_loss_hist = []
        self.history = []
        self.val_metrics = self.test_metrics = self.calibration_metrics = None
        self.calibrated_model = self.temperature = None
        set_seed(seed)
        self.run_id = _new_run_id()
        self._checkpoint_run_id = uuid4().hex
        if run_lr_finder and lr_finder_kwargs and not lr_finder_kwargs.get("reset", True):
            raise ValueError(
                "lr_finder_kwargs must not set reset=False: the trainer's LR finder probe always restores "
                "the model, optimizer and learning rate before training (reset=False stays available to "
                "callers of LRFinder directly)"
            )
        device = torch.device(self.device if self.device is not None else
                              "cuda" if torch.cuda.is_available() else "cpu")
        self._pin_memory = device.type == "cuda"

        # train_ds was validated nonempty above; val/test are present by their None checks
        self.train_dl = self._data_loader(cast(Dataset, self.train_ds), shuffle=True)
        self.test_dl = self._data_loader(cast(Dataset, self.test_ds), shuffle=False) \
            if self.test_ds is not None else None
        self.val_dl = self._data_loader(cast(Dataset, self.val_ds), shuffle=False) \
            if self.val_ds is not None else None

        self.model = self.model.to(device)
        self.criterion = self.criterion.to(device)
        self.amp_dtype = mixed_precision_dtype(self.use_mixed_precision, device)
        # float16 needs loss scaling against gradient underflow, a disabled scaler is a pass-through
        scaler_device = str(device) if device.type == "cuda" else "cuda"
        self.grad_scaler = torch.amp.GradScaler(scaler_device, enabled=self.amp_dtype == torch.float16)
        # A scaler state loaded before this run (load_checkpoint on a fresh trainer) is applied to the
        # enabled scaler created here, before the first resumed update; fresh runs keep the default scale
        # A disabled scaler consumes it too, so it cannot carry over to a later, unrelated float16 run
        pending, self._pending_grad_scaler_state = self._pending_grad_scaler_state, None
        if pending is not None and self.grad_scaler.is_enabled():
            self.grad_scaler.load_state_dict(pending)
        if self.amp_dtype is not None:
            logger.info("Mixed precision training in %s", self.amp_dtype)

        if run_lr_finder:
            logger.info("LR Finder Running....")
            lr_finder = LRFinder(
                self.model, self.optimizer, criterion=self.criterion, device=device
            )
            # The range test runs in the precision of the training, lr_finder_kwargs can still override it
            precision = {"amp": True, "amp_dtype": self.amp_dtype} if self.amp_dtype is not None else {}
            suggested_lr = lr_finder.range_test(
                self.train_dl,
                **{"start_lr": 1e-6, "end_lr": 10, "num_iter": 100, **precision, **(lr_finder_kwargs or {}),
                   "reset": True}
            )
            if self.model_output_folder:
                os.makedirs(self.model_output_folder, exist_ok=True)
            lr_finder.plot(show=show_lr_plot, output_path=self.lr_finder_plot_path)
            logger.info("LR Finder Run Completed....")
            if apply_lr_finder and suggested_lr is not None:
                set_learning_rate(self.optimizer, suggested_lr, self.lr_scheduler)
                logger.info("Training with the suggested learning rate {:.3g}".format(suggested_lr))

        # Checking the dataloaders
        if check_dl:
            for data, labels in self.train_dl:
                logger.info("----------------------------------")
                logger.info("---       DATALOADER INFO      ---")
                logger.info("----------------------------------")
                logger.info("Train DataLoader Details:")
                logger.info("   batch dimensions: {}".format(_data_shapes(data)))
                logger.info("   label dimensions: {}".format(labels.shape))
                break

            for data, labels in self.val_dl if self.val_dl is not None else ():
                logger.info("Val DataLoader Details:")
                logger.info("   batch dimensions: {}".format(_data_shapes(data)))
                logger.info("   label dimensions: {}".format(labels.shape))
                break

        logger.info("----------------------------------")
        logger.info("---       MODEL TRAINING       ---")
        logger.info("----------------------------------")
        model_parameters_count = sum(
            p.numel() for p in self.model.parameters() if p.requires_grad
        )

        n_iters = len(self.train_dl)
        logger.info("Number of iterations/epoch : {}".format(n_iters))
        accumulation_steps = self.gradient_accumulation_steps
        # LinearSGD steps on the summed loss of its samples, accumulated batches keep that contract
        linear_sgd = bool(linear_sgd_optimizers(self.optimizer))
        if accumulation_steps > 1:
            logger.info("Gradient accumulation over %d batches, %d optimizer steps/epoch",
                         accumulation_steps, math.ceil(n_iters / accumulation_steps))
        log_interval = self.log_interval

        # Loop over epochs
        start_time = time.time()
        cumulated_train_seconds = 0.0
        for epoch in range(self.n_epochs):
            train_losses = []
            losses = []
            epoch_start_time = time.time()
            self.model.train()
            # Schedule-free optimizers keep the training point in train mode and the averaged one in eval mode
            if hasattr(self.optimizer, "train"):
                self.optimizer.train()
            train_start_time = time.time()
            # Detached batch losses, read back to the CPU only when logged: a .item() per batch would make
            # every step wait for the GPU
            pending_losses = []
            # The batch count of this epoch: with token-budget batching a shuffled epoch can hold more or
            # fewer batches than the first, so read len() immediately before the iterator consumes its plan
            n_iters = len(self.train_dl)
            train_iterator = iter(self.train_dl)
            batch_index = 0
            while True:
                # One accumulation group, fetched ahead so its example total is known before any backward:
                # the last group of the epoch may be shorter, and every fetched batch contributes to a step
                group = []
                while len(group) < accumulation_steps:
                    try:
                        group.append(next(train_iterator))
                    except StopIteration:
                        break
                if not group:
                    break
                group_examples = sum(len(group_labels) for _, group_labels in group)
                self.optimizer.zero_grad()
                for batch_train_data, batch_train_labels in group:
                    # transfer data to target device, tuples of tensors for pair models included
                    batch_train_data = _to_device(batch_train_data, device)
                    batch_train_labels = batch_train_labels.to(device)

                    # forward pass
                    # Model specific losses are supported, e.g. hierarchical softmax or the LEAM regularization
                    with self._autocast(device):
                        loss = compute_training_loss(self.model, self.criterion, batch_train_data,
                                                     batch_train_labels)
                    pending_losses.append(loss.detach().float())

                    # Gradient, scaled for float16, of the group's mean loss: each mean-reduced batch loss
                    # is weighted by its example count over the group's total (equal batches: 1/group size).
                    # LinearSGD steps on the summed loss of its samples, its batch losses are added unweighted
                    if linear_sgd:
                        weight = 1
                    else:
                        weight = len(batch_train_labels) / group_examples if group_examples else 1 / len(group)
                    self.grad_scaler.scale(loss * weight if weight != 1 else loss).backward()

                    # Report intermediate loss value after a certain amount of batches
                    if batch_index % log_interval == 0:
                        losses += self._flush_losses(pending_losses)
                        avg_train_loss = np.mean(losses)
                        train_losses.append(avg_train_loss)
                        logger.info(
                            "   Info | Epoch: %03d/%03d | Batch %04d/%04d | Average Loss: %.6f"
                            % (epoch + 1, self.n_epochs, batch_index + 1, n_iters, avg_train_loss)
                        )
                        losses = []
                    batch_index += 1

                # Gradient Clipping, on the unscaled gradients
                if self.max_grad_clip_norm is not None:
                    self.grad_scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_clip_norm)

                # Update model parameters, a float16 step with inf or nan gradients is skipped by the scaler
                # (its scale then drops in update()), in which case the scheduler must not advance either
                # get_scale() waits for the GPU: only read it when a scheduler depends on the answer
                watch_skips = self.lr_scheduler is not None and self.grad_scaler.is_enabled()
                get_scale = getattr(self.grad_scaler, "get_scale", None) if watch_skips else None
                scale_before = get_scale() if callable(get_scale) else None
                step_result = self.grad_scaler.step(self.optimizer)
                self.grad_scaler.update()
                step_skipped = (step_result is False
                                or (scale_before is not None and callable(get_scale)
                                    and cast(float, get_scale()) < cast(float, scale_before)))

                # Adjust learning rate / scheduler if specified, once per completed optimizer update
                if self.lr_scheduler is not None and not step_skipped:
                    self.lr_scheduler.step()

            losses += self._flush_losses(pending_losses)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                logger.info("   Info | " + get_gpu_info(device))
            train_seconds = time.time() - train_start_time
            cumulated_train_seconds += train_seconds

            # End of epoch - Evaluate the model performance
            self.model.eval()
            if hasattr(self.optimizer, "eval"):
                self.optimizer.eval()
            with torch.set_grad_enabled(False), self._autocast(device):  # save memory during inference
                if self.report_train_accuracy:
                    logger.info("Epoch: %03d/%03d | Train Accuracy: %.6f", epoch + 1, self.n_epochs,
                                 compute_accuracy(self.model, self.train_dl, device=device))
                current_score = self._validation_score(device) if self.val_dl is not None else None
                self.history.append({
                    "epoch": epoch + 1,
                    "score": current_score,
                    "train_seconds": train_seconds,
                    "cumulated_train_seconds": cumulated_train_seconds,
                })
                if current_score is not None:
                    logger.info("Epoch: %03d/%03d | Val %s: %.6f", epoch + 1, self.n_epochs,
                                 self.monitor, current_score)
                logger.info(
                    "Epoch: %03d/%03d | Epoch duration: %s"
                    % (epoch + 1, self.n_epochs, get_elapsed_time(epoch_start_time))
                )
                logger.info(
                    "Epoch: %03d/%03d | Total time elapsed: %s"
                    % (epoch + 1, self.n_epochs, get_elapsed_time(start_time))
                )

                # early stopping & checkpoint of the best epoch, with or without early stopping
                if current_score is not None:
                    if self._is_improvement(current_score):
                        self.best_score = current_score
                        self.best_epoch = epoch + 1
                        self.save_checkpoint()
                        self.es_counter = 0
                    else:
                        self.es_counter += 1
                        if self.apply_early_stopping:
                            logger.info(
                                f"EarlyStopping patience counter: {self.es_counter} out of {self.es_patience}"
                            )
                            # apply_early_stopping is only set when a patience was given
                            if self.es_counter >= cast(int, self.es_patience):
                                self.early_stop = True
                                logger.warning("/!\\ Early stopping model training /!\\ ")
                # Called after the checkpoint, so that the epoch it sees is saved if it is the best one
                if epoch_callback is not None and epoch_callback(epoch + 1, current_score):
                    self.stopped_by_callback = True
                    logger.info("Training stopped by the epoch callback after epoch %d", epoch + 1)
                    break
                if self.early_stop:
                    break

        # Keep the weights of the best epoch, not the last one
        if self.val_dl is None:
            self.best_epoch = self.history[-1]["epoch"]
            self.save_checkpoint()
        elif self.best_epoch > 0:
            self.load_checkpoint(self.checkpoint_path)
            # The scaler state of the best epoch was just applied to the current scaler: do not carry it
            # pending into a later, unrelated run
            self._pending_grad_scaler_state = None
            logger.info(
                "Restored the model of the best epoch from {}".format(self.checkpoint_path)
            )

        # Final results
        logger.info("------------------------------------------")
        logger.info("---              SUMMARY               ---")
        logger.info("------------------------------------------")
        logger.info("Number of model parameters : {}".format(model_parameters_count))
        logger.info("Total Training Time: {}".format(get_elapsed_time(start_time)))
        logger.info("Total Time: {}".format(get_elapsed_time(start_time)))
        if self.best_score is not None:
            logger.info("Best Epoch: %d - Val %s: %.6f", self.best_epoch, self.monitor, self.best_score)
        elif self.val_dl is None:
            logger.info("Kept final epoch %d", self.best_epoch)
        else:
            logger.warning("No finite validation score. No best checkpoint was selected.")
        logger.info("------------------------------------------")

        # Detailed metrics of the kept model (F1, AUC, per class scores, confusion matrix)
        self.model.eval()
        if hasattr(self.optimizer, "eval"):
            self.optimizer.eval()
        if self.val_dl is not None:
            self.val_metrics = evaluate(self.model, self.val_dl, device)
            log_metrics(self.val_metrics, "Validation metrics :", self.class_names)
        if self.test_dl is not None:
            self.test_metrics = evaluate(self.model, self.test_dl, device)
            log_metrics(self.test_metrics, "Test metrics :", self.class_names)
        if self.calibrate and self.val_dl is not None:
            self.calibrate_model(device)
        logger.info("------------------------------------------")

    def _data_loader(self, ds: Dataset, shuffle: bool) -> DataLoader:
        # Datasets may define their own batching, e.g. per batch padding of variable length inputs (collate_fn)
        # and batches of similar lengths (batch_sampler). A Subset (e.g. a cross-validation fold) uses the
        # batching of the dataset it selects from, restricted to its indices.
        base, indices = ds, None
        while isinstance(base, Subset):
            indices = base.indices if indices is None else [base.indices[i] for i in indices]
            base = base.dataset
        collate_fn = getattr(base, "collate_fn", None)
        # cast: batch_sampler is defined by some datasets, not by Dataset's stub
        batch_sampler = cast(Any, base).batch_sampler(self.batch_size, shuffle) \
            if hasattr(base, "batch_sampler") else None
        if batch_sampler is not None and indices is not None:
            if not hasattr(batch_sampler, "subset"):
                raise TypeError(f"The batch sampler of {type(base).__name__} cannot be restricted to a Subset")
            batch_sampler = batch_sampler.subset(indices)
        # Workers stay alive between epochs and the evaluation passes, and are seeded from the run seed
        pin_memory = getattr(self, "_pin_memory", False)
        # TorchVersion compares against a tuple at runtime; its stub has no such ordering
        if isinstance(base, SparseCSRDataset) and cast(Any, TorchVersion(torch.__version__)) < (2, 5):
            pin_memory = False
        workers: dict[str, Any] = dict(num_workers=self.num_workers, pin_memory=pin_memory)
        if self.num_workers > 0:
            workers.update(persistent_workers=True, worker_init_fn=_seed_worker,
                           multiprocessing_context=getattr(self, "multiprocessing_context", None))
        if batch_sampler is not None:
            return DataLoader(ds, batch_sampler=batch_sampler, collate_fn=collate_fn, **workers)
        return DataLoader(ds, batch_size=self.batch_size, shuffle=shuffle, collate_fn=collate_fn, **workers)

    def calibrate_model(self, device):
        """Fit on validation data and save the calibrator and reliability diagram."""
        if self.calibrate == "smart":
            method = "SMART"
            self.calibrated_model = fit_smart(self.model, self.val_dl, device)
            label = method
            calibration_state = {"smart_scaler": self.calibrated_model.scaler.state_dict()}
        else:
            method = "temperature scaling"
            self.calibrated_model = fit_temperature(self.model, self.val_dl, device)
            self.temperature = self.calibrated_model.scaler.temperature
            label = "T = {:.3f}".format(self.temperature)
            calibration_state = {"temperature": self.temperature}
        logger.info("Calibration on the validation set with %s (%s)", method, label)

        eval_dl, name = (self.test_dl, "Test") if self.test_dl is not None else (self.val_dl, "Val")
        if self.test_dl is None:
            logger.info("Calibration metrics use the same validation split that fitted the calibrator")
        before = evaluate_calibration(self.model, eval_dl, device)
        after = evaluate_calibration(self.calibrated_model, eval_dl, device)
        self.calibration_metrics = {"before": before, "after": after}
        log_calibration(before, f"{name} calibration before {method}")
        log_calibration(after, f"{name} calibration after {method}")

        if self.best_epoch > 0 and os.path.isfile(self.checkpoint_path):
            checkpoint = torch.load(self.checkpoint_path, map_location="cpu", weights_only=True)
            if checkpoint.get("run_id") == self._checkpoint_run_id:
                checkpoint.pop("temperature", None)
                checkpoint.pop("smart_scaler", None)
                checkpoint.update(calibration_state)
                _atomic_save(checkpoint, self.checkpoint_path)
        plot_reliability_diagram(
            [before, after],
            labels=["uncalibrated", label],
            output_path=self.reliability_diagram_path,
        )

    def _output_path(self, prefix: str, extension: str, run: bool = False) -> str:
        """<prefix>_<model class>[_<checkpoint_file_suffix>][_<run_id>]<extension> in model_output_folder."""
        f_name = "{}_{}".format(prefix, self.model.__class__.__name__)
        if self.checkpoint_file_suffix:
            f_name += "_{}".format(self.checkpoint_file_suffix)
        if run:
            f_name += "_{}".format(self.run_id)
        return os.path.join(self.model_output_folder, f_name + extension)

    @property
    def lr_finder_plot_path(self) -> str:
        """lr_finder_<model class>[_<checkpoint_file_suffix>]_<run_id>.png next to the checkpoint."""
        return self._output_path("lr_finder", ".png", run=True)

    @property
    def reliability_diagram_path(self) -> str:
        """reliability_<model class>[_<checkpoint_file_suffix>]_<run_id>.png next to the checkpoint."""
        return self._output_path("reliability", ".png", run=True)

    @contextmanager
    def _autocast(self, device):
        """Autocast context of the mixed precision dtype, a no-op in float32.

        Autocast initialisation checks the current CUDA device, so enter the requested device's context
        (e.g. cuda:1 while cuda:0 is current) around its creation and use. The stack is entered here, so a
        failing autocast construction restores the previous device too.
        """
        with ExitStack() as stack:
            if device.type == "cuda":
                stack.enter_context(torch.cuda.device(device))
            stack.enter_context(torch.autocast(device.type, dtype=self.amp_dtype or torch.float32,
                                               enabled=self.amp_dtype is not None))
            yield

    def _flush_losses(self, pending: list) -> list:
        """Reads the pending batch losses back in one transfer, records them and empties the list."""
        if not pending:
            return []
        values = torch.stack(pending).tolist()
        pending.clear()
        self.all_train_loss_hist.extend(values)
        return values

    def _validation_score(self, device) -> float:
        """Validation value of the monitored metric, plain accuracy is computed without the full metrics."""
        if self.monitor == "accuracy":
            return float(compute_accuracy(self.model, self.val_dl, device=device))
        results = evaluate(self.model, self.val_dl, device)
        if results[self.monitor] is None:
            raise ValueError(
                f"{self.monitor} is undefined on the validation set, e.g. a class has no example, "
                "monitor another metric"
            )
        logger.info("   Info | Val accuracy: %.6f" % results["accuracy"])
        return float(results[self.monitor])

    def _is_improvement(self, score: float) -> bool:
        if not math.isfinite(score):
            return False
        if self.best_score is None:
            return True
        if self.monitor in LOWER_IS_BETTER:
            return score < self.best_score - self.es_improvement_delta
        return score > self.best_score + self.es_improvement_delta

    @property
    def inference_model(self):
        """
        The model to predict with: the calibrated model (TemperatureScaledModel) when the training or the loaded
        checkpoint calibrated it, else the trained model. trainer.model always stays the uncalibrated model.
        """
        return self.calibrated_model if self.calibrated_model is not None else self.model

    def predict(self, data_loader, device=None):
        """
        Targets, predicted classes and class probabilities of a DataLoader, see metrics.predict, with the calibrated
        probabilities when the model is calibrated (inference_model).
        """
        model = self.inference_model
        if device is None:
            # the trained model is set by then; cast is a runtime no-op
            device = next(cast(torch.nn.Module, self.model).parameters(), torch.empty(0)).device
        return predict(model, data_loader, device)

    @property
    def checkpoint_path(self) -> str:
        """
        checkpoint_<model class>[_<checkpoint_file_suffix>].pt in model_output_folder, so that runs of
        different models do not overwrite each other, the suffix separates runs of the same model.
        """
        return self._output_path("checkpoint", ".pt")

    def save_checkpoint(self):
        """Saves the model when the monitored validation metric improves."""
        if self.model_output_folder:
            os.makedirs(self.model_output_folder, exist_ok=True)
        # a checkpoint needs a model; cast keeps a model-less trainer failing as before
        checkpoint = {"model": cast(torch.nn.Module, self.model).state_dict(), "run_id": self._checkpoint_run_id}
        if self.optimizer is not None:
            checkpoint["optimizer"] = self.optimizer.state_dict()
        if self.lr_scheduler is not None:
            checkpoint["scheduler"] = self.lr_scheduler.state_dict()
        if self.grad_scaler is not None and self.grad_scaler.is_enabled():
            checkpoint["grad_scaler"] = self.grad_scaler.state_dict()
        _atomic_save(checkpoint, self.checkpoint_path)

    def load_checkpoint(self, model_file_path: str):
        # Loaded on CPU, load_state_dict copies the weights to the device of the model
        checkpoint = torch.load(model_file_path, map_location="cpu", weights_only=True)
        # a checkpoint load needs a model; cast keeps a model-less trainer failing as before
        cast(torch.nn.Module, self.model).load_state_dict(checkpoint["model"])
        if self.optimizer is not None and "optimizer" in checkpoint:
            self.optimizer.load_state_dict(checkpoint["optimizer"])
        if self.lr_scheduler is not None and "scheduler" in checkpoint:
            self.lr_scheduler.load_state_dict(checkpoint["scheduler"])
        # Kept pending: train_evaluate creates a fresh scaler, which this state is applied to before the first
        # resumed update (and immediately, when an enabled scaler already exists). A checkpoint without scaler
        # state replaces the pending state of an earlier one, which belongs to other weights
        self._pending_grad_scaler_state = checkpoint.get("grad_scaler")
        if "grad_scaler" in checkpoint:
            if self.grad_scaler is not None and self.grad_scaler.is_enabled():
                self.grad_scaler.load_state_dict(checkpoint["grad_scaler"])
        self.calibrated_model = self.temperature = None
        if "smart_scaler" in checkpoint:
            scaler = SMARTScaler()
            scaler.load_state_dict(checkpoint["smart_scaler"])
        elif "temperature" in checkpoint:
            self.temperature = checkpoint["temperature"]
            scaler = TemperatureScaler()
            with torch.no_grad():
                scaler.log_inv_temperature.fill_(-math.log(self.temperature))
        else:
            return
        device = next(cast(torch.nn.Module, self.model).parameters(), torch.empty(0)).device
        self.calibrated_model = TemperatureScaledModel(cast(torch.nn.Module, self.model), scaler.to(device))
