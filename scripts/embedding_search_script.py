"""
Optuna search of the classifier on frozen pretrained sentence embeddings (LEAF-MT, Harrier-270M, Ettin-17M,
Potion-8M) on IMDB, with the cleaned partitions and split of benchmark_script.py. The texts are encoded once and
the embeddings cached as .npy files, keyed by the encoder settings, so that a resumed or repeated search does not
encode again. The trials rank a logistic regression (C, optional standardization) by stratified cross-validation
on the train part, the test partition is only scored at the end with the best values.

On Ampere and newer GPUs --dtype bfloat16 encodes about twice as fast; float32 (the default) runs everywhere,
Pascal GPUs and CPUs included. Requires optuna and the [hf] extra (pip install "nlplay-ml[hf,tuning]").
"""
import argparse
import hashlib
import json
import logging
import os
import tempfile
import time

import numpy as np
import optuna
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from nlplay.data.cache import DS, DSManager
from nlplay.experiments.tuning import create_study, make_sklearn_objective
from nlplay.features.leaf_mt import HARRIER_270M, IMDB_SENTIMENT_PROMPT, LeafMTEncoder
from nlplay.features.model2vec import Model2VecEncoder
from nlplay.features.text_cleaner import base_cleaner
from nlplay.models.pytorch.classifiers.ettin import ETTIN_17M
from nlplay.models.sklearn.utils import logreg_strength

logging.basicConfig(format='%(asctime)s %(message)s', level=logging.INFO, datefmt="%Y-%m-%d %H:%M:%S")

val_size = 0.1  # the benchmark's validation part, left out of the train part here too
output_root = os.path.join(os.path.expanduser("~"), "nlplay_benchmarks", "embeddings")


def make_encoder(args):
    if args.model == "Potion-8M":
        # Only the requested settings: an omitted cap keeps the encoder default (512), not no cap.
        options = {}
        if args.max_length is not None:
            options["max_length"] = args.max_length
        if args.truncate_dim is not None:
            options["truncate_dim"] = args.truncate_dim
        return Model2VecEncoder(**options)
    options = dict(device=args.device, batch_size=args.batch_size, max_seq_length=args.max_length,
                   model_dtype=args.dtype)
    if args.model == "LEAF-MT":
        return LeafMTEncoder(truncate_dim=args.truncate_dim, **options)
    if args.model == "Harrier-270M":
        return LeafMTEncoder(model_name=HARRIER_270M, prompt=IMDB_SENTIMENT_PROMPT, **options)
    return LeafMTEncoder(model_name=ETTIN_17M, **options)


def _publish_atomically(path, write):
    """Publish a file only once written in full: write to a temp file in the same folder, then replace."""
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=directory, prefix=os.path.basename(path) + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as fh:
            write(fh)
        # mkstemp creates 0600 files; a cache other users or workers may read gets the usual 0644.
        try:
            os.chmod(tmp_path, 0o644)
        except OSError:
            pass
        os.replace(tmp_path, path)
    except BaseException:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def encode_cached(args, X_train, X_test, cache_dir):
    """Train and test embeddings, read from the cache when these encoder settings were already encoded."""
    settings = {key: getattr(args, key) for key in ("model", "max_length", "truncate_dim", "dtype")}
    if args.model == "Potion-8M":
        # Entries written before the Potion-8M options were applied hold the encoder defaults under
        # the requested settings' key: this marker gives the corrected entries new keys.
        settings["options"] = 2
    key = hashlib.sha1(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:12]
    paths = [os.path.join(cache_dir, f"{args.model}_{key}_{part}.npy") for part in ("train", "test")]
    if all(os.path.isfile(path) for path in paths):
        try:
            vectors = [np.load(path) for path in paths]
        except (EOFError, OSError, ValueError) as error:
            # A save interrupted by the old in-place write left a truncated array behind: rebuild it
            # instead of failing on every later run that finds both files present.
            logging.warning("Cached embeddings %s are incomplete (%s), encoding again", settings, error)
        else:
            logging.info("Embeddings %s read from the cache %s", settings, cache_dir)
            return vectors
    encoder = make_encoder(args)
    start = time.perf_counter()
    vectors = [encoder.fit_transform(X_train), encoder.transform(X_test)]
    logging.info("%s encoded train and test in %.1fs, %s", args.model, time.perf_counter() - start, settings)
    for path, array in zip(paths, vectors, strict=True):
        _publish_atomically(path, lambda fh, array=array: np.save(fh, array))
    _publish_atomically(os.path.join(cache_dir, f"{args.model}_{key}.json"),
                        lambda fh: fh.write(json.dumps(settings).encode()))
    return vectors


def suggest(trial):
    return {
        **logreg_strength(trial.suggest_float("C", 1e-3, 1e2, log=True), "clf__"),
        "scaler": StandardScaler() if trial.suggest_categorical("standardize", [False, True]) else "passthrough",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["LEAF-MT", "Harrier-270M", "Ettin-17M", "Potion-8M"], default="LEAF-MT")
    parser.add_argument("--max-length", type=int, default=None, help="token cap of the encoder, its default if None")
    parser.add_argument("--truncate-dim", type=int, default=None, help="LEAF-MT embedding dimensions to retain")
    parser.add_argument("--dtype", choices=["float32", "bfloat16"], default="float32",
                        help="encoder weights dtype, bfloat16 needs an Ampere or newer GPU")
    parser.add_argument("--device", default=None, help="encoding device, the first GPU or the CPU by default")
    parser.add_argument("--batch-size", type=int, default=32, help="encoding batch size")
    parser.add_argument("--n-trials", type=int, default=30)
    parser.add_argument("--cv", type=int, default=5, help="cross-validation folds of a trial")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cache-dir", default=os.path.join(output_root, "cache"))
    args = parser.parse_args()
    torch.set_float32_matmul_precision("high")

    # cv and seed define the folds a trial is scored on, so they belong to the study identity: resuming
    # with another fold count or seed must not rank old scores as comparable to new ones.
    study_name = f"{args.model}_len{args.max_length}_dim{args.truncate_dim}_{args.dtype}_cv{args.cv}_seed{args.seed}"
    output_folder = os.path.join(output_root, study_name)
    os.makedirs(output_folder, exist_ok=True)

    train_csv, _, test_csv = DSManager(DS.IMDB.value).get_partition_paths(base_cleaner)
    df_train, df_test = pd.read_csv(train_csv), pd.read_csv(test_csv)
    X, y = df_train.iloc[:, 0].fillna("").astype(str).tolist(), df_train.iloc[:, 1].to_numpy()
    X_test, y_test = df_test.iloc[:, 0].fillna("").astype(str).tolist(), df_test.iloc[:, 1].to_numpy()
    X_train, _, y_train, _ = train_test_split(X, y, stratify=y, test_size=val_size, random_state=123)
    E_train, E_test = encode_cached(args, X_train, X_test, args.cache_dir)

    estimator = Pipeline([("scaler", "passthrough"), ("clf", LogisticRegression(max_iter=2000))])
    study = create_study(direction="maximize", study_name=study_name, seed=args.seed, pruner="median",
                         storage="sqlite:///" + os.path.join(output_folder, "study.db"))
    study.optimize(make_sklearn_objective(estimator, suggest, E_train, y_train, cv=args.cv, seed=args.seed),
                   n_trials=args.n_trials)

    best = estimator.set_params(**suggest(optuna.trial.FixedTrial(study.best_params))).fit(E_train, y_train)
    test_accuracy = float(best.score(E_test, y_test))
    row = {"model": args.model, "max_length": args.max_length, "truncate_dim": args.truncate_dim,
           "dtype": args.dtype, "dims": E_train.shape[1], "cv_accuracy": study.best_value,
           "test_accuracy": test_accuracy, **study.best_params}
    pd.DataFrame([row]).to_csv(os.path.join(output_folder, "result.csv"), index=False)
    logging.info("Best CV accuracy %.4f with %s, test accuracy %.4f", study.best_value, study.best_params,
                 test_accuracy)
    print("Results in", output_folder)


if __name__ == "__main__":
    main()
# Optuna search, 30 trials, 5-fold CV accuracy of a logistic regression on the frozen embeddings (IMDB train),
# test accuracy of the best trial refitted on the train part:
#        model  max_length  truncate_dim     dtype  dims  cv_accuracy  test_accuracy  encode_s
# Harrier-270M        1024          None  bfloat16   640       0.9650         0.9555     162.4
# Harrier-270M         512          None  bfloat16   640       0.9604         0.9526     106.6
#      LEAF-MT     default          None  bfloat16  1024       0.9267         0.9298      25.6
#      LEAF-MT     default           256  bfloat16   256       0.9251         0.9280      25.3
#    Potion-8M     default          None   float32   256       0.8587         0.8573      25.3
#    Ettin-17M        2048          None  bfloat16   256       0.8430         0.8405      26.3
#    Ettin-17M         512          None  bfloat16   256       0.8372         0.8356      24.1
# Measured on an RTX 4080 SUPER
