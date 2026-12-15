# Training scripts and benchmark

The `scripts/` folder is **not** shipped in the PyPI package: it lives only in the repository. It holds one
training script per model (`scripts/<model>_train_script.py`), the IMDB benchmark of the recurrent models and
pretrained encoders (`benchmark_script.py`) and the Optuna search (`optuna_search_script.py`). To run them,
clone the repository and install it as shown in [Installation](installation.md), then from its root:

```bash
python scripts/textcnn_train_script.py
python scripts/benchmark_script.py --help
```

- The datasets (IMDB, AG News, SNLI...) and word vectors are downloaded and cached on first use by
  `DSManager` / `WordVectorsManager`, under `~/nlplay_data_cache` (set `NLPLAY_CACHE_DIR` to use another folder).
- `skl_nbsvm_train_script.py`, `skl_sgdlinear_train_script.py` and `optuna_search_script.py` search
  hyperparameters with Optuna: `pip install "nlplay-ml[tuning]"`. `embedding_search_script.py` also needs the
  Hugging Face extra: `pip install "nlplay-ml[hf,tuning]"`.
- The end of each script records the output of a reference run to compare a run against; the details vary by
  script (accuracy, and often the best epoch, training time and hardware).
