import random

import numpy as np
import pytest
import torch


@pytest.fixture(autouse=True)
def _restore_global_rng_states():
    """Undo the process-wide RNG seeding many tests (and the trainer, the dataset generators and the
    experiments, through ``nlplay.models.pytorch.utils.set_seed`` and ``np.random.seed``) leave behind,
    so that a test's result cannot depend on which tests ran before it in the same worker."""
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_state = torch.get_rng_state()
    # Only when CUDA is already initialized: querying its RNG would otherwise create a CUDA context in
    # every worker, for every test, including the CPU-only ones.
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
    yield
    random.setstate(python_state)
    np.random.set_state(numpy_state)
    torch.set_rng_state(torch_state)
    if cuda_states is not None:
        torch.cuda.set_rng_state_all(cuda_states)
