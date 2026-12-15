# Installation

Requirements: Python >= 3.10, PyTorch >= 2.4 and scikit-learn >= 1.6, see `pyproject.toml` / `requirements.txt` for the other lower bounds.

From PyPI, where the package is published as `nlplay-ml` and imported as `nlplay` (the core install pulls in
PyTorch and scikit-learn; pick your PyTorch CUDA build first, see below):

```bash
pip install nlplay-ml              # core: sklearn + PyTorch classifiers, datasets, features
pip install "nlplay-ml[hf]"        # transformers / sentence-transformers / tokenizers / Hugging Face Hub downloads
pip install "nlplay-ml[tuning]"    # Optuna hyperparameter search (nlplay.experiments.tuning)
pip install "nlplay-ml[explore]"   # cleanlab label-quality scoring and Embedding Atlas error exploration
pip install "nlplay-ml[fasttext]"  # scikit-learn FastText wrapper (source build, see [fastText](fasttext.md))
pip install "nlplay-ml[sru]"       # ninja, for the SRU / SRU++ kernels compiled on first use
pip install "nlplay-ml[dev]"       # pytest, pytest-xdist, pytest-cov and ruff, for the test suite and the lint
```

From a clone (development: every dependency, the test suite and the training scripts):

```bash
git clone https://github.com/jeremypoulain/nlplay.git
cd nlplay
pip install -r requirements.txt
pip install -e . --no-deps   # nlplay-ml itself, editable, its dependencies came with requirements.txt
```

The wheel is pure Python: the SRU native kernels (`sru_cpu_impl.cpp`, `sru_cuda_kernel.cu`) are compiled on first
use, which needs `ninja` (`pip install "nlplay-ml[sru]"`, and its executable on the `PATH`) and a C++ compiler, plus the CUDA toolkit matching your PyTorch
build for GPU execution. Without them SRU still runs, on a pure-PyTorch loop over the time steps: silently for CPU
inference, with one warning on GPU, where that loop is about 100x slower than the kernel (see the SRU
[README](https://github.com/jeremypoulain/nlplay/blob/master/nlplay/models/pytorch/classifiers/sru/README.md)).

`pip install torch` installs the default CUDA build of PyTorch, which may not support your GPU. Pick the wheel matching
your GPU generation from the [PyTorch install page](https://pytorch.org/get-started/locally/), for example:

| GPU generation | Compute capability | PyTorch build |
| -------------- | ------------------ | ------------- |
| Turing, Ampere, Ada, Hopper, Blackwell (RTX 20xx and newer) | >= 7.5 | default CUDA 13 build |
| Maxwell, Pascal, Volta (e.g. GTX 9xx / 10xx, Titan V) | 5.x - 7.0 | CUDA 12.6 build, 2.14 is the last official release with it |
| No GPU | - | CPU build |

For a Pascal GPU such as a GTX 1080, install PyTorch before the other requirements:

```bash
pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cu126
```

Check that the installed build supports the GPU, `get_arch_list()` must contain its architecture or an earlier one of
the same major version (`sm_60` or `sm_61` for a GTX 1080, compute capability 6.1):

```python
import torch

print(torch.__version__, torch.version.cuda)       # e.g. 2.14.0+cu126 12.6
print(torch.cuda.is_available(), torch.cuda.get_device_name(), torch.cuda.get_device_capability())
print(torch.cuda.get_arch_list())
```

GPUs without Tensor Cores (Pascal and older) gain little from mixed precision, FP32 (the default) is the sensible choice.

The test suite is in the repository and the source distribution, not in the wheel. Run the unit tests with `pip install pytest pytest-xdist` then `python -m pytest` (about 20 s on CPU). Tests that need a CUDA GPU are marked `gpu` and those that compile a C++ extension `native_build`: `python -m pytest -m "not gpu and not native_build"` leaves them out. To run in parallel, limit the PyTorch threads, otherwise the workers fight over the cores and the run gets slower: `OMP_NUM_THREADS=1 python -m pytest -n 4`.
