import logging
import multiprocessing
import time

import pandas as pd
from sklearn.metrics import accuracy_score

from nlplay.data.cache import DS, DSManager
from nlplay.features.text_cleaner import base_cleaner
from nlplay.models.sklearn.classifiers.skl_fasttext import FastTextClassifier
from nlplay.utils.parlib import parallelApply
from nlplay.utils.utils import get_elapsed_time


logging.basicConfig(
    format="%(asctime)s %(message)s", level=logging.INFO, datefmt="%Y-%m-%d %H:%M:%S"
)


if __name__ == "__main__":
    # Text cleaning, when use_preprocessed_cache is True the cleaned csv files are
    # cached on disk after the first run and loaded directly on the next ones
    use_preprocessed_cache = True
    train_csv, val_csv, test_csv = DSManager(DS.IMDB.value).get_partition_paths(
        base_cleaner if use_preprocessed_cache else None
    )

    # Data preparation, matching the other sklearn IMDB training scripts.
    start_time = time.time()
    df_train = pd.read_csv(train_csv).sample(frac=1, random_state=42)
    df_test = pd.read_csv(test_csv)
    # An empty review is an empty CSV field, which read_csv returns as NaN: fit expects strings
    # (the cleaner would have turned NaN into "" on the direct path).
    df_train[df_train.columns[0]] = df_train[df_train.columns[0]].fillna("")
    df_test[df_test.columns[0]] = df_test[df_test.columns[0]].fillna("")
    X_train = df_train[df_train.columns[0]]
    if not use_preprocessed_cache:
        X_train = parallelApply(X_train, base_cleaner, 3)
    X_train = X_train.tolist()
    X_test = df_test[df_test.columns[0]]
    if not use_preprocessed_cache:
        X_test = parallelApply(X_test, base_cleaner, 3)
    X_test = X_test.tolist()
    y_train = df_train[df_train.columns[1]].to_numpy(copy=True)
    y_test = df_test[df_test.columns[1]].to_numpy(copy=True)
    logging.info(
        "Prepared %d train and %d test documents - Time elapsed: %s",
        len(X_train),
        len(X_test),
        get_elapsed_time(start_time),
    )

    # Paper-aligned configuration: Joulin et al. use 10 hidden dimensions, word
    # bigrams, five epochs, and select the learning rate from 0.05, 0.1, 0.25,
    # and 0.5. The largest candidate avoids underfitting on this IMDB split.
    threads = max(1, multiprocessing.cpu_count() - 1)
    model = FastTextClassifier(
        lr=0.5,
        dim=10,
        epoch=5,
        minCount=1,
        wordNgrams=2,
        loss="softmax",
        thread=threads,
        verbose=2,
    )

    start_time = time.time()
    model.fit(X_train, y_train)
    train_seconds = time.time() - start_time
    logging.info(
        "FastText fit with %d threads - Time elapsed: %s (%.0f documents/s)",
        threads,
        get_elapsed_time(start_time),
        len(X_train) / train_seconds,
    )

    start_time = time.time()
    train_predictions = model.predict(X_train)
    logging.info(
        "Train prediction - Time elapsed: %s", get_elapsed_time(start_time)
    )

    start_time = time.time()
    test_predictions = model.predict(X_test)
    test_seconds = time.time() - start_time
    logging.info(
        "Test prediction - Time elapsed: %s (%.0f documents/s)",
        get_elapsed_time(start_time),
        len(X_test) / test_seconds,
    )

    print("Training accuracy : " + str(accuracy_score(y_train, train_predictions)))
    print("Test accuracy : " + str(accuracy_score(y_test, test_predictions)))
    # 2026-09-25 10:37:09 Prepared 25000 train and 25000 test documents - Time elapsed: 0m 2s
    # 2026-09-25 10:37:12 FastText fit with 15 threads - Time elapsed: 0m 3s (6753 documents/s)
    # 2026-09-25 10:37:16 Train prediction - Time elapsed: 0m 3s
    # 2026-09-25 10:37:19 Test prediction - Time elapsed: 0m 3s (7920 documents/s)
    # Training accuracy : 0.97016
    # Test accuracy : 0.89708
