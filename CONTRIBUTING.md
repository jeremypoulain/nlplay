# Contributing to nlplay

## Development setup

```bash
git clone https://github.com/jeremypoulain/nlplay.git
cd nlplay
pip install torch --index-url https://download.pytorch.org/whl/cpu   # or the CUDA wheel of your GPU
pip install -e ".[dev,hf,tuning]"
```

Add the `sru` extra (and `ninja` on the PATH) to build the SRU kernels, and `fasttext` for the scikit-learn
fastText wrapper, see the [installation guide](docs/installation.md). How the package fits together is in
[docs/architecture.md](docs/architecture.md).

## Tests

```bash
python -m pytest -m "not gpu and not native_build"      # what the CI runs
OMP_NUM_THREADS=1 python -m pytest -n 4                   # everything, in parallel
python -m pytest --cov --cov-report=term-missing          # with coverage
```

Tests that need a CUDA GPU are marked `gpu`, and tests that compile a C++ or CUDA extension `native_build`. The CI
runs neither: when you change a GPU code path (trainer mixed precision, SRU kernels...), run them on a GPU and say
so in the pull request. GPU code must keep working on older GPUs (e.g. Pascal, no bfloat16 or TF32): features of
recent GPUs are opt-in or fall back automatically.

## Code style

```bash
ruff check nlplay tests scripts
```

- Lines up to 120 characters.
- Imports at module scope, grouped as standard library, third-party, then nlplay. Optional dependencies
  (transformers, fastText, Optuna...) are imported lazily through the existing helpers, with an error message
  naming the extra to install.
- A bug fix comes with a test that fails without it.

## Pull requests

Keep a pull request to one topic, describe what changed and why, and list how you tested it (CPU suite, GPU
tests, training scripts).
The [pull request template](.github/pull_request_template.md) lists these checks.

## Code of conduct

Everyone taking part in this project follows the [code of conduct](CODE_OF_CONDUCT.md).
