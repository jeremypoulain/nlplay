"""
Several optimizers, and their schedulers, used as one, e.g. SparseAdam for sparse embeddings and AdamW for the
other parameters (see fasttext_optimizer). The PytorchModelTrainer, LRFinder and Lookahead support them.
"""
from collections.abc import Sequence

import torch


class CombinedOptimizer:
    """Several optimizers stepped together, e.g. SparseAdam for sparse embeddings and AdamW for the rest."""

    def __init__(self, optimizers: Sequence[torch.optim.Optimizer]):
        self.optimizers = list(optimizers)

    @property
    def param_groups(self) -> list[dict]:
        return [group for opt in self.optimizers for group in opt.param_groups]

    def zero_grad(self, set_to_none: bool = True):
        for opt in self.optimizers:
            opt.zero_grad(set_to_none=set_to_none)

    @property
    def state(self) -> dict:
        """Per parameter states of all the optimizers, as torch.optim.Optimizer.state."""
        return {param: state for opt in self.optimizers for param, state in opt.state.items()}

    def step(self, closure=None):
        """
        :param closure: optional closure recomputing the loss and the gradients, evaluated once before the steps
            of all the optimizers. Closures that must be reevaluated by the optimizer (e.g. LBFGS) are not supported.
        """
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for opt in self.optimizers:
            opt.step()
        return loss

    def train(self):
        """Train mode of the optimizers defining one, e.g. schedule-free ones."""
        for opt in self.optimizers:
            if hasattr(opt, "train"):
                opt.train()

    def eval(self):
        """Eval mode of the optimizers defining one, e.g. schedule-free ones."""
        for opt in self.optimizers:
            if hasattr(opt, "eval"):
                opt.eval()

    def state_dict(self) -> dict:
        return {"optimizers": [opt.state_dict() for opt in self.optimizers]}

    def load_state_dict(self, state_dict: dict):
        if len(state_dict["optimizers"]) != len(self.optimizers):
            raise ValueError(
                f"The state has {len(state_dict['optimizers'])} optimizers, this CombinedOptimizer {len(self.optimizers)}"
            )
        for opt, state in zip(self.optimizers, state_dict["optimizers"], strict=True):
            opt.load_state_dict(state)


class CombinedScheduler:
    """Learning rate schedulers of a CombinedOptimizer stepped together."""

    def __init__(self, schedulers: Sequence[torch.optim.lr_scheduler.LRScheduler]):
        self.schedulers = list(schedulers)

    def step(self):
        for scheduler in self.schedulers:
            scheduler.step()

    def get_last_lr(self) -> list[float]:
        return [lr for scheduler in self.schedulers for lr in scheduler.get_last_lr()]

    def state_dict(self) -> dict:
        return {"schedulers": [scheduler.state_dict() for scheduler in self.schedulers]}

    def load_state_dict(self, state_dict: dict):
        if len(state_dict["schedulers"]) != len(self.schedulers):
            raise ValueError(
                f"The state has {len(state_dict['schedulers'])} schedulers, this CombinedScheduler {len(self.schedulers)}"
            )
        for scheduler, state in zip(self.schedulers, state_dict["schedulers"], strict=True):
            scheduler.load_state_dict(state)
