# Changelog

All notable changes to nlplay are documented here, following
[Keep a Changelog](https://keepachangelog.com/) and semantic versioning.

## [0.1.1] - 2026-12-15

### Fixed

- `CacheManager.size()` names nested entries with `/` on every OS (`preprocessed/IMDB`), as on Linux, instead
  of the Windows separator.
- Preprocessed-csv cache keys identify more of a cleaner's configuration, without moving the key of an
  unchanged ordinary configuration (those keep their 0.1.0 keys): a module-level function's closure,
  defaults and attributes, a `functools.partial`'s target and arguments, dataclass fields (including
  `repr=False` ones) and other object state (`__dict__`/`__slots__`), a `defaultdict`'s `default_factory`,
  and exact `datetime`/`decimal`, compiled-pattern and `pathlib.Path` values are all part of the key,
  with set fields keeping their generated-repr order. Anything bound to a class defined inside a factory
  (a class value, an instance, a bound method or built-in), a captured descriptor, a function or module
  not reachable from its module, an unidentifiable code constant and nesting past a depth limit are
  instead rebuilt afresh on every call. Keys move only where the 0.1.0 key was unstable or did not
  identify the configuration: a dataclass field holding a set or frozenset of strings (its iteration
  followed the per-process hash order), a primitive-subclass instance (keyed by plain value alone),
  a callable inherited by a subclass (keyed by the base name alone), and a cleaner decorated with
  `functools.wraps`, whose `__wrapped__` target is now part of the key (rebuilt once). Still not
  tracked: edits to the source of a helper module, run-time changes to its globals or class
  attributes, and run-time changes to a captured module-level function's defaults (pass
  `force_rebuild=True` after such a change).
- Removing a stale preprocessed copy now also requires its recorded `text_col`, `header`, `sep` and
  `encoding` to match the new call, so copies made with different reading arguments are kept; a copy
  whose metadata does not record them is never removed.
- The PyTorch tuning objective records each trial's `checkpoint_path` user attribute when
  `keep_checkpoints=True` and the checkpoint file exists, failed trials included (nothing is recorded when
  checkpoints are deleted, as by default).
- Loading word vectors in memory for a read-only source allocates only the rows the parser keeps, so
  blank lines in the file no longer inflate the allocation behind the returned vectors.
- The SRU CPU kernel is built with MSVC flags (`/O2 /openmp`, no OpenMP ldflag) on Windows instead of GCC-only
  flags that failed the build, and `NLPLAY_SRU_NATIVE` is skipped there with a debug log because
  `-march=native` has no MSVC equivalent.
- `DSGenerator.from_csv` no longer reseeds the caller's global NumPy RNG: its seed only controls the
  validation split (through `train_test_split(random_state=...)`), as in the other dataset generators, so
  fitted vectors and partitions for a given seed are unchanged.
- `FastTextClassifier.save_model` size-checks the staged native file whenever no expected size can be derived
  in memory (a model loaded already quantized, or words that are not UTF-8) against the layout stored in that
  file, in the plain save and in the quantize pass alike (fastText 0.9.2 exposes no quantized input matrix to
  Python), so a truncated save is refused instead of replacing a good model; asking to quantize a model that
  is already quantized keeps its staged quantized file instead of crashing in fastText.
- `LEAM` and `TextCNN` no longer share mutable list defaults between instances: their list parameters now default
  to `None` and build the previous values per instance (stored types and values are unchanged). Pairings that are
  equal-length by construction now use `zip(..., strict=True)`, so a malformed pairing raises `ValueError` instead
  of silently truncating; intended truncations (one direction in minGRU/minLSTM, incomplete n-gram windows, extra
  trailing fields carried by some items of a collate batch) stay `strict=False`.
- `human_readable_size` shows sizes of 1 PiB and more in TiB (`2048.00TiB`) instead of dividing once too many
  (`2.00TiB`).

### CI

- The CPU test suite also runs on Windows (`test-windows` job).
- The Python 3.12 Linux job gates the CPU suite on line coverage (`--cov-fail-under=85`).
- Pyright 1.1.414 in basic mode checks `nlplay/data` and `nlplay/models/pytorch/trainer.py` on the Python 3.12
  Linux job.

### Documentation

- Code of conduct, issue templates (bug report, feature request) and a pull request template.
- Eleven training scripts (AttConv, custom RNN, DAN, DPCNN, Ettin, minGRU, QRNN, uSIF, SWEM, TextCNN, TF-IDF
  linear) were rerun on their current defaults; their closing comment gives the new result and the hardware.
  The other scripts keep their earlier recorded results.

## [0.1.0] - 2026-12-15

First public release on PyPI, as `nlplay-ml` (`pip install nlplay-ml`, `import nlplay`): the name `nlplay` is
too close to an existing PyPI project for PyPI to accept it.

### Added

- Packaging: `pyproject.toml` (MIT license, `nlplay.__version__`), package data
  (`cache_config.yml`, SRU C++/CUDA sources), `LICENSE` and `NOTICE` attributions.
- Optional extras: `nlplay-ml[hf]` (transformers, sentence-transformers, tokenizers,
  huggingface_hub, pyarrow, safetensors), `nlplay-ml[tuning]` (Optuna), `nlplay-ml[explore]` (cleanlab,
  Embedding Atlas), `nlplay-ml[fasttext]` (source-only fastText), `nlplay-ml[sru]` (ninja, for the SRU kernels),
  `nlplay-ml[dev]` (pytest, pytest-xdist, pytest-cov, ruff), `nlplay-ml[all]`.
- GitHub Actions: CPU test suite on pull requests, trusted-publishing release on `v*` tags
  (tests and a tag/version check first), manual TestPyPI rehearsal workflow.
- Cross-validation for the PyTorch models: `nlplay.experiments.cross_validate_torch` trains one model per
  stratified fold, selects the best epoch on an inner validation split, and returns out-of-fold probabilities.
- Dataset report: `nlplay.data.dataset_report` summarises a text classification dataset per partition and across
  partitions (class balance, lengths, vocabulary and OOV rate, leakage, warnings, optional length histogram).
- Error analysis: `nlplay.experiments` prediction tables from cross-validation with confusion, length and
  truncation diagnostics, cleanlab label-quality scoring, and Embedding Atlas exploration (optional `nlplay-ml[explore]`).
- SRU and SRU++ run on a GPU without the CUDA toolkit: when the kernel cannot be built they log a warning once and use a
  pure-PyTorch recurrence, with the same results but about 100x slower (`NLPLAY_SRU_PYTHON=1` forces it).
- Documentation in `docs/`: installation, models, datasets, tools, training scripts, fastText, and an
  architecture overview for contributors. The readme keeps the overview, installation and quickstart.
- Trainer calibration: `PytorchModelTrainer(calibrate=True)` fits temperature scaling on the validation set and
  `calibrate="smart"` fits SMART per-example temperatures; the fitted state is stored in the checkpoint,
  `trainer.predict` returns the calibrated probabilities, and a reliability diagram is saved next to the checkpoint.
- Schedule-free optimizers (`AdamWScheduleFree`, `SGDScheduleFree`, and the schedule-free options of
  `fasttext_optimizer`): the trainer calls `optimizer.train()` while training and `optimizer.eval()` to use the
  averaged weights. Callers who step these optimizers without the trainer must do the same themselves: call
  `train()` before stepping and `eval()` for prediction, or the averaged weights are not used.
- LR finder reset and scheduler support: `LRFinder.range_test` restores the model, optimizer, learning rates and
  RNG state afterwards by default (`reset=True`), and `set_learning_rate` applies a suggested peak rate to an
  attached scheduler, rebasing its base (and, for `OneCycleLR`, its `max_lr` / `min_lr` / `initial_lr`) bounds.
  Through the trainer, `run_lr_finder=True` runs the probe and `apply_lr_finder=True` trains at the suggestion.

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

- Training scripts: the benchmark keeps one checkpoint folder per tokenizer condition instead of letting
  later conditions overwrite earlier models; an Optuna study refuses to resume with a different monitor
  than the one it was created for (the search scripts' default study names now carry the monitor, and the
  final retraining monitors the searched metric); the embedding search applies `--max-length` (and
  `--truncate-dim`) to Potion-8M, includes the CV fold count and seed in its study identity, and publishes
  cached embeddings atomically so an interrupted save is rebuilt instead of failing every later run; the
  Ettin, MinGRU and QRNN scripts seed before constructing the model, so `--seed` also fixes the initial
  weights; cached empty documents are filled to `""` in the scikit-learn scripts instead of reaching the
  vectorizer as NaN.
- `DataVectorizer` and `DSGenerator.from_csv` take an explicit `punctuation_tokenizer` option, decoupled
  from whether a preprocessing cleaner runs, so reading a preprocessed cache tokenizes exactly like
  cleaning the raw texts (the default keeps the historical coupling, and EXAM checkpoints record the
  choice). The legacy PyTorch training scripts pass `punctuation_tokenizer=True` for this.
- CUDA loaders skip pinning sparse CSR batches on PyTorch 2.4.
- `DiffGrad` is rewritten from the paper's update rule (same API, saved state and results up to float rounding),
  so it no longer derives from code published without a license.
- `NNDatasetGenerator(max_features=0)` now means no cutoff like `None`: the reported vocabulary covers every
  emitted unigram id and n-gram ids no longer reuse unigram ids. Re-fitting a `FastTextDatasetGenerator`
  without `pretrained_vec_file` clears the previous fit's pretrained words and vectors.
- Fitted SIF/uSIF sentence embeddings load into a fresh instance from a checkpoint, tensor embedding matrices
  (including an `nn.Embedding` weight) are accepted without a NumPy round trip, and `fit_components` keeps the
  module dtype set before fitting (for example after `.double()`).
- Predictions through a bucket sampler with `drop_last=True` return the retained rows in dataset order instead
  of failing, `encode_batch([])` returns no offsets, and word vectors on a read-only source load in memory
  when no binary sidecars can be written next to them.
- Dataset refreshes publish all partitions together. Unversioned 20 Newsgroups caches are rebuilt using the original label-first column order.
- Default dataset downloads are built from the Hugging Face Hub and require `nlplay-ml[hf]`: a core-only
  install with an empty cache raises an `ImportError` naming the extra. Datasets that still have a
  Google Drive archive can instead be downloaded from it by setting `manager.cfg[...]["type_url"]`
  to `"gdrive"` before downloading.
- `load_word_vectors` no longer counts spaces inside the first token as vector dimensions: the
  dimension of a headerless file is inferred from its trailing numeric fields, or supplied with
  `dim=`/`expected_dim=` when a token ends in a numeric word.
- Preprocessed-csv cache keys include a factory-made cleaner's bound configuration (closure
  values, defaults, `functools.partial` arguments, or the state of a callable instance or of a bound method's
  owner, `__slots__` included); a configuration that cannot
  be identified stably is cleaned afresh instead of reusing another configuration's cached file.
  A function captured by the cleaner is identified by its qualified name, plus its code for a
  lambda or nested function, not by the values that function itself captures.
  A failed rebuild, `force_rebuild=True` included, keeps the last successful cleaned csv and its
  metadata until the replacement is fully written; superseded copies are removed only afterwards.
- `DSManager.clear_cache` and `WordVectorsManager.clear_cache` now work with relative
  `cache_dir` values, which previously looked under a doubled path and removed nothing.
- Cross-validation, benchmark and tuning runs write checkpoints under a run id unique to each
  call (each trial for tuning), so concurrent or repeated runs sharing an output folder, or studies
  sharing one objective, cannot overwrite or delete each other's checkpoints.
- The benchmark harness measures peak VRAM on the device the trainer actually trains on (`None`
  for CPU runs), and `time_to_target` honours lower-is-better monitors such as `log_loss`.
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
- PyTorch optimizers and dropout: `WeightDrop` keeps dropped weights out of the parameter registry, so a
  train / eval / train sequence no longer raises `TypeError`; `Lookahead` is a `torch.optim.Optimizer` again
  (schedulers accept it) and its checkpoint stores `alpha` and `k`; Prodigy truly freezes `lr=0` groups
  (parameters, gradients and per-parameter state); Ranger stays in the rectification domain for per-group
  `N_sma_threshhold` below 4; Schedule-Free optimizers validate each group's interpolation coefficient when
  the group is registered and require every group to be in train mode before stepping; the shared Adam
  hyperparameter check rejects `betas` that do not contain exactly two values.
- Learning-rate schedules (`linear_decay`, `cosine_decay`) return their floor at and after `total_steps`,
  including when the warmup consumes the whole schedule.
- SRU/SRU++ pure-PyTorch recurrence (CPU training and the GPU fallback): padded positions are selected with a
  boolean mask and their projections are zeroed before the gates, so a non-finite padded value no longer reaches
  the carried state or the gradients, and a training-mode cell-dropout mask under `no_grad` runs the Python loop
  instead of hitting the native CPU kernel. A `mask_pad` whose shape is not `(length, batch)` is rejected with a
  `ValueError` instead of being read past its end by the native CPU kernel.
- Training hardening from review: accumulated batches are weighted by their example counts and every batch
  group of an epoch (whose batch count can vary with token-budget batching) reaches an optimizer step; the
  scheduler does not advance when an FP16 scaler skips an update, and a scaler state loaded from a checkpoint
  is restored before the first resumed update; LR finder scans reject zero accumulation, empty validation
  loaders and all-zero loss curves, preserve loader generators, and check file-backed snapshots before training,
  while the trainer rejects `lr_finder_kwargs={"reset": False}`; binary float targets are normalised for
  calibration, which now validates its targets without allocating a square identity; float64 scores keep their
  precision when selecting a class, metric probabilities are reordered to the sorted label order sklearn
  expects, each run gets a unique plot identifier, and benchmark CUDA peaks follow the requested device.
- LinearSVM/LinearSGD: restoring different weights after an averaged evaluation no longer resurrects the old
  average on the next evaluation, gradient accumulation counts every sample of the window and keeps the
  summed loss, and the LR finder rejects the `optimal` schedule (which ignores the tested rates).
- Several PyTorch classifiers now use the padding row `nn.Embedding` actually resolves (negative
  `padding_idx`) and exclude interior padding before their convolutions (LEAM, QRNN, MLP; `CrossEncoder`
  resolves padding against its vocabulary so the separator stays a real token), EXAM checkpoints keep a
  cleaner identity for callables without a qualified name and zero-length sequences keep no tokens, and
  zero-width batches score through FastText and the masked reductions instead of raising.
- HashedFastText: `fasttext_optimizer` no longer substitutes `lr` for an explicit `sparse_lr=0`, applies
  weight decay to dense parameters only next to sparse SGD, and rejects `SparseAdam` for models with dense
  parameters; native fastText conversion goes through the lazy `nlplay-ml[fasttext]` loader and only accepts
  native softmax or hierarchical-softmax models, rejecting conflicting keywords.
- Legacy QRNN checkpoints (one convolution per gate, `num_layers` counting one unbuilt layer) load with
  `num_layers=old_num_layers - 1` (see the `QRNN` docstring), ModernEncoder local blocks require a window
  radius and its `dropout` is documented as residual-branch dropout only (none on the pooled vector),
  `MLP` generates activation/dropout defaults for a lone `fc_hidden_sizes` override, minGRU promotes
  half-precision coefficients before multiplying its gates, the log scan keeps a signed initial state,
  and object training labels are only converted to a portable dtype when every class value is preserved.
- scikit-learn, features and utilities review fixes: `WordEncoder` keeps `<pad>` at id 0 and `<unk>` at id 1
  (literal reserved text encodes as unknown, ordinary ids stay contiguous) and `ByteBPEEncoder` encodes a
  literal `<pad>` as ordinary text instead of the padding id; a failed `NBSVM.fit` leaves a previously
  fitted model untouched (and an unfitted one unfitted), the dense Naive Bayes counts no longer allocate a
  class identity matrix, and smoothing is added after the other-class counts are computed so a tiny
  `alpha` stays finite; `logreg_strength` treats NumPy scalars and zero-dimensional arrays as scalars.
- `FastTextFeaturizer.tokenize` stops at the first `</s>` or newline with exactly one `</s>` as native
  fastText does, and a fit whose vocabulary is empty (every word below `min_count`) still transforms
  through hashed features; `SIFVectorizer`/`USIFVectorizer` accept gensim `KeyedVectors` (via
  `vector_size`), and a uSIF fit on an all-unknown corpus stores zero (never NaN) `lambdas_`.
- `parallelApply` sets `group.name` to the group key before calling the function (without touching a
  `name` column), concatenates Series group results whose indexes differ (and SeriesGroupBy Series
  results) into a Series like pandas, and restores transform row order with one sort instead of a scan
  per group; `df_optimize` leaves an integer column with no numeric minimum (all missing) unchanged,
  `download_from_url` accepts a 416 only when the declared total matches the file on disk, validates
  partial-content ranges and requests the remainder of a short response instead of reporting success,
  and `postprocess_pretrained_vecs` uses the dimension declared in a vector-file header.
- `FastTextClassifier.save_model` writes exactly the requested path (gzipped when `compress=True`,
  recognized by contents on load) and returns it, validates the staged native file size so a truncated
  native write raises instead of replacing a good model (with fastText 0.9.2 and the plain or quantized
  layouts the wrapper writes; the check is skipped for other fastText versions, qout/qnorm outputs and
  models loaded already quantized), and publishes the model and its labels sidecar together, restoring
  the previous artifacts on failure on a best-effort basis; literal `</s>` tokens and tokens starting
  with the native default label prefix are escaped in documents, `label="</s>"` is rejected before
  training, and a document with no native prediction gets a uniform probability row (and its first
  class from `predict`) instead of an error or an all-zero row.
- Documented, under "Coming from the GitHub code" below, the migrations for `parallelApply` verbosity,
  `NBSVM` (`c=` to `sgd_alpha=`, the `binarize` default, prior serialized models),
  `FastTextClassifier.predict_proba` arguments, and `postprocess_pretrained_vecs` POS suffixes.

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
  dependency of the scripts: install `nlplay-ml[tuning]` to run them.
- Checkpoints are now saved under a model-specific filename, `checkpoint_<ModelClass>[_<suffix>].pt`, instead
  of the shared `checkpoint_.pt`: find the new file through `trainer.checkpoint_path` and use
  `checkpoint_file_suffix` to separate runs of the same model.
- Apex is no longer used: `apex_opt_level` is deprecated and ignored (it only warns), so it does not select
  the training precision any more. Use `use_mixed_precision` (`False`, `True`, `"bf16"` or `"fp16"`) instead.
- `parallelApply(data, func, numCores, verbose, ...)` no longer takes the joblib verbosity as the fourth
  positional argument: extra positional arguments are now passed to `func`. Pass verbosity as a keyword,
  e.g. `parallelApply(data, func, numCores, verbose=0)`.
- `NBSVM` renamed its SGD regularization parameter from `c=` to `sgd_alpha=` (the `alpha=` Naive Bayes
  smoothing is unchanged), and its defaults now binarize features (`binarize=True`, one-hot values as in
  the paper) instead of using raw counts: pass `binarize=False` for the previous counts. The fallback that
  refolds estimators without stored folded weights only supports nlplay-fitted models carrying
  `estimators_` and `ratios_`; models serialized by the prior GitHub implementation carry `classifiers`
  instead (and have no `binarize`), so refit those rather than loading them.
- `FastTextClassifier.predict_proba` no longer accepts `k_best=`, `threshold=` or
  `order_by_confidence=`: it always returns the full probability matrix in `classes_` order (and
  `predict_log_proba` its log). Take the top entries from the returned rows when only the best classes
  are needed; `predict` still returns the single best class.
- `postprocess_pretrained_vecs` no longer strips a POS suffix by default: it writes `run_VERB` where the
  GitHub code wrote `run`, so a target vocabulary keyed by `run` would miss it. Pass
  `strip_pos_suffix=True` for inputs whose words carry a single POS suffix.
- `FastTextClassifier.save_model("m.bin")` no longer appends `.gz`: with `compress=True` (the default) the
  gzipped model is written to exactly the requested path and that path is returned, so pass a path ending
  in `.gz` explicitly if other code expects that suffix.

### Documentation

- Readme ready for PyPI: absolute logo URLs, `pip install nlplay-ml[...]` extras, and the fastText build
  notes in `docs/fasttext.md`; the to-do list moves to `ROADMAP.md`.
