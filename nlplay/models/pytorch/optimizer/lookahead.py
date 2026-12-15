"""
Title    : Lookahead Optimizer: k steps forward, 1 step back - 2019
Authors  : Michael R. Zhang, James Lucas, Geoffrey Hinton, Jimmy Ba
Papers   : https://arxiv.org/abs/1907.08610
Source   : https://github.com/lonePatient/lookahead_pytorch
           https://github.com/alphadl/lookahead.pytorch
Note     : Wrapper around any optimizer: the fast weights take k steps of the base optimizer, then the slow
           weights move by alpha towards them and the fast weights restart from the slow ones.
"""
from collections import OrderedDict

import torch


class Lookahead(torch.optim.Optimizer):
    """
    Optimizer subclass so that torch lr schedulers accept the wrapper (they reject plain classes
    since PyTorch 2.4). The parameter groups and the per-parameter state stay delegated to the
    base optimizer, which may itself be a plain CombinedOptimizer.
    """

    def __init__(self, base_optimizer, alpha: float = 0.5, k: int = 6):
        """
        :param base_optimizer: inner optimizer, e.g. torch.optim.AdamW or a CombinedOptimizer.
        :param alpha: slow weights step size, in [0, 1].
        :param k: number of fast steps between two slow updates.
        """
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"Invalid slow update rate: {alpha}")
        if k < 1:
            raise ValueError(f"Invalid lookahead steps: {k}")
        self.base_optimizer = base_optimizer
        self.alpha = alpha
        self.k = k
        self.step_count = 0
        # Slow weights start from the initial weights, as in the paper
        self.slow_weights = [p.detach().clone() for p in self._params()]
        # Optimizer plumbing (defaults and step / state_dict hooks) without calling
        # Optimizer.__init__, which would take over param_groups and state from the base.
        # The base defaults (momentum, betas...) are visible to schedulers such as CyclicLR and OneCycleLR
        self.defaults = {**getattr(base_optimizer, "defaults", {}), "alpha": alpha, "k": k}
        self._optimizer_step_pre_hooks = OrderedDict()
        self._optimizer_step_post_hooks = OrderedDict()
        self._optimizer_state_dict_pre_hooks = OrderedDict()
        self._optimizer_state_dict_post_hooks = OrderedDict()
        self._optimizer_load_state_dict_pre_hooks = OrderedDict()
        self._optimizer_load_state_dict_post_hooks = OrderedDict()
        self._warned_capturable_if_run_uncaptured = True
        if hasattr(self, "_patch_step_function"):
            self._patch_step_function()

    def __getstate__(self):
        # The Optimizer default would keep only defaults/state/param_groups and lose the wrapper. An lr
        # scheduler installs an instance-level step closure bound to this object: a copy must not keep it,
        # or stepping the copy would step the original
        state = dict(self.__dict__)
        state.pop("step", None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        # Objects pickled while Lookahead was a plain class carry no Optimizer plumbing.
        self.__dict__.setdefault("defaults", {
            **getattr(self.base_optimizer, "defaults", {}), "alpha": getattr(self, "alpha", 0.5), "k": getattr(self, "k", 6),
        })
        for hook_name in (
            "_optimizer_step_pre_hooks", "_optimizer_step_post_hooks", "_optimizer_state_dict_pre_hooks",
            "_optimizer_state_dict_post_hooks", "_optimizer_load_state_dict_pre_hooks",
            "_optimizer_load_state_dict_post_hooks",
        ):
            self.__dict__.setdefault(hook_name, OrderedDict())
        if hasattr(self, "_patch_step_function"):
            self._patch_step_function()

    def _params(self):
        return [p for group in self.param_groups for p in group["params"]]

    @property
    def param_groups(self):
        return self.base_optimizer.param_groups

    @property
    def state(self):
        return self.base_optimizer.state

    def train(self):
        """Forward the train mode to the base optimizer, e.g. a schedule-free one."""
        if hasattr(self.base_optimizer, "train"):
            self.base_optimizer.train()

    def eval(self):
        """Forward the eval mode to the base optimizer, e.g. a schedule-free one."""
        if hasattr(self.base_optimizer, "eval"):
            self.base_optimizer.eval()

    def zero_grad(self, set_to_none: bool = True):
        self.base_optimizer.zero_grad(set_to_none=set_to_none)

    def add_param_group(self, param_group):
        add = getattr(self.base_optimizer, "add_param_group", None)
        if add is None:
            raise TypeError(
                "Cannot add a parameter group to a Lookahead wrapping an optimizer without "
                "add_param_group, such as a CombinedOptimizer"
            )
        add(param_group)
        # The base converted params to a list in place; their slow weights start from here.
        params = param_group["params"]
        if isinstance(params, torch.Tensor):
            params = [params]
        self.slow_weights.extend(p.detach().clone() for p in params)

    def _align_slow_weights(self):
        # The model may move (e.g. .to("cuda") or .double()) after the wrapper is built
        self.slow_weights = [
            slow if (slow.device, slow.dtype) == (fast.device, fast.dtype) else slow.to(fast.device, fast.dtype)
            for fast, slow in zip(self._params(), self.slow_weights, strict=True)
        ]

    @torch.no_grad()
    def sync_lookahead(self):
        """Move the slow weights towards the fast ones and restart the fast weights from them."""
        self._align_slow_weights()
        for fast, slow in zip(self._params(), self.slow_weights, strict=True):
            slow.add_(fast.detach() - slow, alpha=self.alpha)
            fast.copy_(slow)

    def step(self, closure=None):
        loss = self.base_optimizer.step(closure)
        self.step_count += 1
        if self.step_count % self.k == 0:
            self.sync_lookahead()
        return loss

    def state_dict(self) -> dict:
        for pre_hook in self._optimizer_state_dict_pre_hooks.values():
            pre_hook(self)
        # Slow weights stored in parameter order, so that the state can be loaded in another process
        state_dict = {
            "base": self.base_optimizer.state_dict(),
            "slow_weights": [w.clone() for w in self.slow_weights],
            "step_count": self.step_count,
            "alpha": self.alpha,
            "k": self.k,
        }
        for post_hook in self._optimizer_state_dict_post_hooks.values():
            hook_result = post_hook(self, state_dict)
            if hook_result is not None:
                state_dict = hook_result
        return state_dict

    def load_state_dict(self, state_dict: dict):
        for pre_hook in self._optimizer_load_state_dict_pre_hooks.values():
            hook_result = pre_hook(self, state_dict)
            if hook_result is not None:
                state_dict = hook_result
        # Checkpoints saved before alpha/k were stored keep this wrapper's own settings.
        alpha = state_dict.get("alpha", self.alpha)
        k = state_dict.get("k", self.k)
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"Invalid slow update rate: {alpha}")
        if k < 1:
            raise ValueError(f"Invalid lookahead steps: {k}")
        if len(state_dict["slow_weights"]) != len(self.slow_weights):
            raise ValueError("The Lookahead state does not match the number of parameters")
        self.base_optimizer.load_state_dict(state_dict["base"])
        self._align_slow_weights()
        with torch.no_grad():
            for slow, saved in zip(self.slow_weights, state_dict["slow_weights"], strict=True):
                slow.copy_(saved)
        self.step_count = state_dict["step_count"]
        self.alpha = alpha
        self.k = k
        self.defaults.update(alpha=alpha, k=k)
        for post_hook in self._optimizer_load_state_dict_post_hooks.values():
            post_hook(self)
