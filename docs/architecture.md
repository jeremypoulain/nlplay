# Architecture

This page is for contributors: how the package is organized, how data reaches a model, and the few mechanisms
that are not obvious from a single file. The rules every change follows are in [AGENTS.md](../AGENTS.md) and
[CONTRIBUTING.md](../CONTRIBUTING.md).

## Package layout

| Package | Contents |
|---|---|
| `nlplay.data` | `DSManager` and `WordVectorsManager` (download and cache), `Partitions`, `dataset_report` |
| `nlplay.features` | text cleaning, tf-idf and n-gram vectorizers, sequence encoders (`WordEncoder`, `ByteBPEEncoder`), sentence embeddings (LEAF-MT and other Sentence-Transformers models, Model2Vec, SIF, uSIF), fastText features |
| `nlplay.models.sklearn` | scikit-learn estimators (NBSVM, FastText, LEAF-MT + logistic regression), usable in any pipeline |
| `nlplay.models.pytorch` | `PytorchModelTrainer`, datasets and their generators, losses, calibration, LR finder, metrics |
| `nlplay.models.pytorch.classifiers` | one module per model; SRU and SRU++ in `classifiers/sru/` with their C++ and CUDA sources |
| `nlplay.models.pytorch.layers`, `.optimizer`, `.dropout` | shared building blocks, optimizers and schedules |
| `nlplay.experiments` | benchmark runners, cross-validation, error analysis, Optuna tuning |
| `nlplay.utils` | lazy exports, parallel processing (`parlib`), plotting, download helpers |
| `nlplay/config/cache_config.yml` | every dataset and word-vector source, pinned |

`scripts/` (one training script per model, the benchmark and the Optuna search) and `tests/` live in the
repository only, not in the wheel.

## From a dataset to a trained model

```
DSManager("IMDB").get_partition_paths()      ->  Partitions(train, val, test) of csv paths
        |
a dataset generator, or an encoder + SequenceDataset
        |                                     ->  Partitions of torch Datasets
a classifier from nlplay.models.pytorch.classifiers (returns raw logits)
        |
PytorchModelTrainer(model, loss, optimizer, train_ds=..., val_ds=..., test_ds=...).train_evaluate()
```

1. **Partitions.** `DSManager` downloads a dataset once and returns its csv paths as
   `Partitions(train, val, test)`, `None` for a partition the dataset does not have. The order is always train,
   val, test, everywhere in the library.
2. **Features.** A generator turns the partitions into PyTorch datasets: `CSRDatasetGenerator` and
   `NBSVMDatasetGenerator` (sparse bags of n-grams), `NNDatasetGenerator` and `DSGenerator` (padded token ids),
   `FastTextDatasetGenerator` (hashed n-grams), `SequenceDatasetGenerator` (variable-length sequences, padded per
   batch and grouped by length). Alternatively, fit a `WordEncoder` or `ByteBPEEncoder` and wrap its output in a
   `SequenceDataset`. Vectorizers, tokenizers and label encoders are fitted on the training part only; a
   validation set comes from the training data (`val_size`) or a given validation file, never from the test set.
3. **Training.** `PytorchModelTrainer.train_evaluate` optionally runs the LR range test first, then trains with
   early stopping on a validation metric, saves the best epoch as a checkpoint and restores it, evaluates on
   validation and test, and optionally calibrates the probabilities (temperature or SMART scaling, saved in the
   checkpoint). Mixed precision and gradient accumulation are opt-in.
4. **Experiments.** `run_torch` / `run_sklearn` (benchmark), `cross_validate_torch` (out-of-fold predictions),
   the error-analysis tables and the Optuna search all build on the same trainer and datasets.

The scikit-learn side skips steps 2 to 3: its estimators take texts or vectorized features in a regular pipeline.

## Optional dependencies and lazy imports

Importing `nlplay` must not import PyTorch, transformers or an optional extra. Package `__init__` files
re-export their public names through `nlplay.utils.lazy_exports`, which imports a module on first access only.
Optional dependencies go through a lazy loader (`_huggingface_hub` in `nlplay/data/cache.py`, `_tokenizers`,
`_fasttext`, `_optuna`) that raises an `ImportError` naming the extra to install, for example
`pip install "nlplay-ml[hf]"`. Everything else is imported at module scope.

## SRU and SRU++ kernels

The wheel is pure Python. The SRU kernels are compiled on first use with `torch.utils.cpp_extension`, which needs
`ninja` on the `PATH`, a C++ compiler and, for the GPU kernel, the CUDA toolkit matching the PyTorch build:

- **CPU:** the C++ kernel runs inference without gradients; training on CPU uses the pure-PyTorch loop over the
  time steps.
- **GPU:** the CUDA kernel runs forward and backward. When it cannot be built, a warning is logged once and the
  same pure-PyTorch loop runs on the GPU instead: same results, about 100x slower. `NLPLAY_SRU_PYTHON=1` forces
  that loop.

Prebuilt kernels are deliberately left for after the first release: a stable-ABI wheel per platform, built in
GitHub Actions, is the planned route. The Hugging Face Kernel Hub cannot target the GTX 1080 (sm_61) that nlplay
must keep supporting.

Kernels that allocate with `new_empty` / `torch::empty` must write every element, padding steps included;
`tests/test_sru.py` fills those allocations with NaN to catch an unwritten output.

## Data cache

Sources are pinned in `nlplay/config/cache_config.yml`: a Hugging Face commit (`revision`) for each Hub dataset,
a `sha256` for each word-vector file, except the per-language fastText Wikipedia vectors
(`FASTTEXT_XXWIKI_300`), which have no recorded hash. The cache lives under `~/nlplay_data_cache`
(`NLPLAY_CACHE_DIR` overrides it):

```
<cache>/<DATASET>/.current-<identity>     text file naming the current generation
<cache>/<DATASET>/.generation-<uuid>/     train / val / test csv files of one download
<cache>/preprocessed/                     csv files cleaned by a preprocessing function
<cache>/<VECTOR FAMILY>/                  word vectors and their converted binary form
```

- `<identity>` is a hash of the dataset's configuration: changing an entry in `cache_config.yml` (a new
  revision, for example) rebuilds the dataset instead of reusing a stale copy.
- A refresh builds the partitions in a temporary folder, moves them into a new generation, then switches the
  pointer. A reader therefore holds paths into one complete generation, even while another process refreshes.
  Those paths are not kept for the reader's lifetime: a generation replaced more than an hour ago can be removed
  by a later refresh, so a long-running reader should open its files soon after getting the paths.
- After a refresh, generations that no pointer names are removed, except the one just replaced and any modified
  within the last hour, which may belong to a refresh still in progress.
- `CacheManager` reports the size of the cache, per entry, and clears it.

## Hardware compatibility

Everything must run on CPU and on a GTX 1080 (compute capability 6.1: no bfloat16, no tensor cores). Features of
recent GPUs (bfloat16, TF32, `torch.compile`, flash attention, sm_70+ intrinsics) are opt-in or fall back
silently, and the C++ and CUDA sources stay C++17. Tests that need a GPU are marked `gpu`, tests that compile an
extension `native_build`; the CI runs neither, so run them on a GPU when you change those paths.

## Conventions

- Logging goes through module loggers (`logging.getLogger(__name__)`); the library never prints and never
  configures logging.
- Vocabulary ids are deterministic: tokens are never numbered by iterating a `set` or by hash order.
- Arguments naming the val and test partitions are keyword-only.
- User-visible changes get a line in `CHANGELOG.md`.

## Type checking

Pyright (1.1.414, basic mode, see `[tool.pyright]` in `pyproject.toml`) currently checks only `nlplay/data` and
`nlplay/models/pytorch/trainer.py`: with the project installed, run `python -m pip install pyright==1.1.414`, then
`pyright --pythonpath "$(python -c 'import sys; print(sys.executable)')"` (CI runs the same on the Python 3.12 job).
More areas are added over time, and new code in a typed area must keep the check at zero errors.

## Adding a model

1. Add its module under `nlplay/models/pytorch/classifiers/` or `nlplay/models/sklearn/classifiers/`, and
   register its name in the package's `lazy_exports` map. A PyTorch model is an `nn.Module` whose forward
   returns raw logits (no softmax); a scikit-learn model is an estimator with `fit` and `predict` (and
   `predict_proba` or `decision_function` when it has scores), usable in a `Pipeline`.
2. Add tests: output shapes, gradients, padding ignored where it applies.
3. Add `scripts/<model>_train_script.py`, ending with a comment that gives its reference result and the hardware it
   was measured on.
4. List it in [models](models.md) with its paper and the source it is adapted from; add the upstream license to
   `LICENSES/` and `NOTICE` when code is adapted.

## Adding a dataset

1. Add an entry to `nlplay/config/cache_config.yml` with a pinned `revision` (and a `sha256` for a file downloaded
   from a URL), and a member to the `DS` enum in `nlplay/data/cache.py`.
2. Add a test that builds it from a fake Hub download: tests never download.
3. List it in [datasets](datasets.md).
