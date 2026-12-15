# Repository instructions

nlplay is a Python library (published on PyPI) of text classification models: scikit-learn estimators, PyTorch
classifiers with a shared trainer, SRU/SRU++ C++ and CUDA kernels compiled just in time, dataset and word-vector
downloads. `scripts/` holds runnable training examples on IMDB, `tests/` the pytest suite.

## Commands

- Install for development: `pip install -e ".[dev,hf,tuning]"` (CPU PyTorch is enough for the CI subset).
- CI test subset, run it before finishing a change: `pytest -m "not gpu and not native_build" -n 4`
- Full suite, on a machine with a CUDA GPU, ninja and the CUDA toolkit: `pytest -n 4`
- One file or test: `pytest tests/test_trainer.py -k accumulation`
- Lint, must pass: `ruff check nlplay tests scripts` (configuration in `pyproject.toml`)
- Types, must pass: `pyright` (1.1.414, basic mode; the typed areas are `include` under `[tool.pyright]`). Code
  in a typed area stays at zero errors, without blanket `# type: ignore`.
- Coverage: CI fails below 85 % on the CPU subset: `pytest -m "not gpu and not native_build" --cov=nlplay`
- Release check: `python -m build && twine check --strict dist/*` (needs `pip install build twine`).
- Building the SRU kernels for an older GPU needs `CUDA_HOME` set to the toolkit and
  `TORCH_CUDA_ARCH_LIST` to its architecture, for example `6.1` for a GTX 1080.

## Hardware compatibility

- Code runs on Python 3.10 to 3.13: no syntax or `typing` names newer than 3.10.
- Everything must keep running on a GTX 1080 (compute capability 6.1, no bfloat16, no tensor cores) and on CPU.
- Features of recent GPUs (bf16, TF32, `torch.compile`, flash attention, sm_70+ intrinsics) are opt-in or fall
  back silently. The CUDA and C++ sources stay C++17.
- Kernels that allocate with `new_empty` / `torch::empty` must write every element, padding steps included;
  `tests/test_sru.py` fills the CUDA kernels' `new_empty` allocations with NaN to catch unwritten outputs.

## Python imports

- Keep imports at module scope. Do not place imports inside functions, methods, fixtures, or tests merely to limit
  their apparent scope.
- Defer an import only for an optional dependency or a native build, through the existing lazy loaders
  (`_huggingface_hub` in `nlplay/data/cache.py`, `_tokenizers`, `_fasttext`, `_optuna`, the SRU `_lazy_load_*`
  functions, `nlplay.utils.lazy_exports` for package re-exports) and document the reason when it is not obvious.
- An optional dependency missing at call time raises an `ImportError` naming the extra to install, for example
  `pip install "nlplay-ml[hf]"`.
- Group imports as standard library, third-party packages, and local project modules.

## Library conventions

- Log through a module logger, `logger = logging.getLogger(__name__)`. The library never calls
  `logging.basicConfig` and never prints; scripts configure logging themselves.
- Partitions always come in the order train, val, test: `DSManager.get_partition_paths()` and every dataset
  generator's `from_csv` / `from_numpy` return `nlplay.data.Partitions(train, val, test)`, with `None` for a
  partition that was not given. Arguments naming val and test partitions are keyword-only.
- The validation set comes from the training data (`val_size`) or a provided validation file, never from the test
  set. Vectorizers, tokenizers and label encoders are fitted on the training part only.
- Vocabulary ids must be deterministic: never number tokens by iterating a `set` or by hash order.
- A change to how preprocessing cache keys are computed keeps the key of every existing, unchanged configuration,
  so users' caches stay valid; `test_ordinary_cleaner_cache_keys_are_unchanged` in `tests/test_cache.py` guards this.
- Datasets are pinned in `nlplay/config/cache_config.yml` (Hugging Face commit `revision`, optional `sha256`); a new
  dataset entry gets a pinned revision.
- User-visible behavior changes go in `CHANGELOG.md` under the unreleased version.

## Tests

- Tests for lazy-loading behavior should exercise the public or internal lazy-loader boundary instead of importing the
  deferred implementation directly.
- Mark tests that need a CUDA GPU with `@pytest.mark.gpu` and those that compile an extension with
  `@pytest.mark.native_build`; skip, rather than fail, when an optional package (tokenizers, pyarrow, fasttext) is
  missing.
- The CPU suite also runs on Windows: build paths with `pathlib`, use `/` in cache names, and open test data in binary
  mode or with an explicit `newline=`.
- Tests never download: use the fakes in the existing tests (for example `_fake_hub` in `tests/test_cache.py`).

## Scripts

- Each training script ends with a comment giving its reference test result and the hardware it was measured on.
  When a change of defaults moves that result, rerun the script and update the comment; keep the previous recipe and
  its result in a short comment when the defaults change.
