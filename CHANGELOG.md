# Changelog

All notable changes to nlplay are documented here, following
[Keep a Changelog](https://keepachangelog.com/) and semantic versioning.

## [0.1.0] - Unreleased

First public release on PyPI.

### Added

- Packaging: `pyproject.toml` (MIT license, `nlplay.__version__`), package data
  (`cache_config.yml`, SRU C++/CUDA sources), `LICENSE` and `NOTICE` attributions.
- Optional extras: `nlplay[hf]` (transformers, sentence-transformers, tokenizers,
  huggingface_hub, safetensors), `nlplay[tuning]` (Optuna), `nlplay[fasttext]`
  (source-only fastText), `nlplay[dev]` (pytest), `nlplay[all]`.
- GitHub Actions: CPU test suite on pull requests, trusted-publishing release on `v*` tags
  (tests and a tag/version check first), manual TestPyPI rehearsal workflow.
- Cross-validation for the PyTorch models: `nlplay.experiments.cross_validate_torch` trains one model per
  stratified fold, selects the best epoch on an inner validation split, and returns out-of-fold probabilities.
- Dataset report: `nlplay.data.dataset_report` summarises a text classification dataset per partition and across
  partitions (class balance, lengths, vocabulary and OOV rate, leakage, warnings, optional length histogram).
- Error analysis: `nlplay.experiments` prediction tables from cross-validation with confusion, length and
  truncation diagnostics, cleanlab label-quality scoring, and Embedding Atlas exploration (optional `nlplay[explore]`).
- SRU and SRU++ run on a GPU without the CUDA toolkit: when the kernel cannot be built they log a warning once and use a
  pure-PyTorch recurrence, with the same results but about 100x slower (`NLPLAY_SRU_PYTHON=1` forces it).
- Documentation in `docs/`: installation, models, datasets, tools, training scripts, fastText, and an
  architecture overview for contributors. The readme keeps the overview, installation and quickstart.

### Conventions

- Partitions come in the usual train, validation, test order:
  `DSManager.get_partition_paths()` and the `from_csv` / `from_numpy` of every dataset
  generator return `nlplay.data.Partitions(train, val, test)`, a named tuple of three
  fields where a partition that was not given is `None`. Unpack it as
  `train_ds, val_ds, test_ds = ...` or read `.train`, `.val`, `.test`. The arguments after
  the training file, and `val_ds` / `test_ds` of `PytorchModelTrainer`, are keyword-only.
- Optional dependencies are imported lazily: the core install imports without them, and
  a feature that needs one raises an `ImportError` naming the extra to install.
- The library logs through module loggers (`logging.getLogger("nlplay....")`) and never
  configures logging: configure it in your application.
- Vocabulary ids are deterministic: `DataVectorizer` (used by `DSGenerator`) numbers its
  vocabulary in sorted order, the same in every process.

### Fixed

- CUDA loaders skip pinning sparse CSR batches on PyTorch 2.4.
- Dataset refreshes publish all partitions together. Unversioned 20 Newsgroups caches are rebuilt using the original label-first column order.
- Dataset refreshes remove generations older than the previous one once they are an hour old, so repeated
  refreshes no longer leave a full copy of the dataset behind.
- Calibration updates the checkpoint from the current run and replaces any previous calibration state.
- Embedding Atlas notebook widgets only write a Parquet file when an output path is supplied.
- Plots use one quieter, color-blind-safe style (only on the figures nlplay creates, never on axes passed in):
  the LR finder labels its minimum and suggestion on the curve, the reliability diagram's histogram uses
  outlined steps, and the dataset report's token-length histogram shows shares per partition, stops at the
  99th percentile and gives each partition's median and 95th percentile.
- Saving a plot (`LRFinder.plot`, `plot_reliability_diagram`) works on Matplotlib 3.8 and 3.9, which the
  package accepts, instead of raising a `TypeError`.
- The license texts of the bundled third-party code (Apache-2.0, BSD-2-Clause and MIT projects listed in
  `NOTICE`) ship in `LICENSES/` with every distribution, and the package license is declared as
  `MIT AND Apache-2.0 AND BSD-2-Clause`.
- Word-vector downloads are checked against a pinned sha256, and the GloVe archives are read from a fixed
  Hugging Face commit: a file changed upstream is refused instead of cached.
- SRU/SRU++: a failed CUDA kernel build is logged once through the module logger instead of warned, so
  `-W error::RuntimeWarning` no longer breaks the first forward before the pure-PyTorch fallback. The native CPU
  kernel now returns a 2-D `(batch, hidden)` state for a 2-D single-step input, like the Python path, and the
  Python path reshapes an empty batch with its known width instead of failing on `view(-1)`.
- SRU++ rejects nonpositive `num_heads` and `attention_every_n_layers` with a `ValueError` naming the argument
  instead of a `ZeroDivisionError`, and its classifier masks the padding token the embedding actually uses
  (for example token `vocabulary_size - 1` for `padding_idx=-1`).
- SRU/SRU++ on CUDA with float16 or bfloat16 weights: backward now recomputes the gates from the cell state at
  the accumulation precision the forward pass used, instead of that state rounded to the weight dtype, which
  changed gradients of later steps.
- SRU/SRU++ pure-PyTorch recurrence (CPU training and the GPU fallback): padded positions are selected with a
  boolean mask and their projections are zeroed before the gates, so a non-finite padded value no longer reaches
  the carried state or the gradients, and a training-mode cell-dropout mask under `no_grad` runs the Python loop
  instead of hitting the native CPU kernel. A `mask_pad` whose shape is not `(length, batch)` is rejected with a
  `ValueError` instead of being read past its end by the native CPU kernel.

### Coming from the GitHub code

nlplay was used from its GitHub repository before this first release. Code written
against it needs these updates:

- Remove `apply_sm` from calls to `AttentiveConvNet`, `CharCNN_Zhang`, `CustomRNN`, `DAN2L`, `DAN3L`, and `DPCNN`.
  These classifiers return raw logits. Pass them directly to `torch.nn.CrossEntropyLoss`, or apply
  `torch.log_softmax(logits, dim=-1)` before `torch.nn.NLLLoss` or when callers need log probabilities.
- `NBSVMDatasetGenerator` returned its Naive Bayes ratios before the datasets: read them
  from its `r` attribute.
- `keras_preprocessing` is replaced by an internal tokenizer with the same semantics and
  JSON format (`NNDatasetGenerator`); existing `tokenizer.json` files still load.
- The scikit-learn training scripts (`skl_nbsvm_train_script.py`, `skl_sgdlinear_train_script.py`) search their
  hyperparameters with Optuna through `nlplay.experiments.tuning` instead of hyperopt, which is no longer a
  dependency of the scripts: install `nlplay[tuning]` to run them.

### Documentation

- Readme ready for PyPI: absolute logo URLs, `pip install nlplay[...]` extras, a
  dedicated fastText section; the to-do list moves to `ROADMAP.md`.
