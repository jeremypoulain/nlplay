import logging
import multiprocessing
import time

import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

from nlplay.data.cache import DS, DSManager
from nlplay.features.text_cleaner import ft_cleaner
from nlplay.models.sklearn.classifiers.skl_fasttext import FastTextClassifier
from nlplay.utils.utils import get_elapsed_time


logging.basicConfig(
    format="%(asctime)s %(message)s", level=logging.INFO, datefmt="%Y-%m-%d %H:%M:%S"
)

# Test accuracy reported in Table 1 of Joulin et al. (2016), fastText h=10
PAPER_ACCURACY = {1: 0.915, 2: 0.925}
LEARNING_RATES = [0.05, 0.1, 0.25, 0.5]


def train(X, y, lr, word_ngrams, threads):
    # Paper configuration: 10 hidden units, 5 epochs, hashed bigrams in 10M buckets
    model = FastTextClassifier(
        lr=lr,
        dim=10,
        epoch=5,
        minCount=1,
        wordNgrams=word_ngrams,
        bucket=10000000,
        loss="softmax",
        thread=threads,
        verbose=0,
    )
    return model.fit(X, y)


if __name__ == "__main__":
    # AG News csv files have no header, the label in the first column and the
    # title + description merged in the second one after the download reformatting.
    # ft_cleaner mirrors the normalize_text step of the fastText reproduction scripts.
    start_time = time.time()
    train_csv, _, test_csv = DSManager(DS.AG_NEWS.value).get_partition_paths(ft_cleaner)
    df_train = pd.read_csv(train_csv, header=None).sample(frac=1, random_state=42)
    df_test = pd.read_csv(test_csv, header=None)
    X_train = df_train[1].fillna("").tolist()
    y_train = df_train[0].to_numpy(copy=True)
    X_test = df_test[1].fillna("").tolist()
    y_test = df_test[0].to_numpy(copy=True)
    logging.info(
        "Prepared %d train and %d test documents - Time elapsed: %s",
        len(X_train),
        len(X_test),
        get_elapsed_time(start_time),
    )

    # The paper selects the learning rate on a validation set, AG News has none so
    # 10% of the training set is held out for the selection only
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train, y_train, test_size=0.1, random_state=42, stratify=y_train
    )
    threads = max(1, multiprocessing.cpu_count() - 1)

    results = []
    for word_ngrams in (1, 2):
        val_scores = {}
        for lr in LEARNING_RATES:
            model = train(X_fit, y_fit, lr, word_ngrams, threads)
            val_scores[lr] = accuracy_score(y_val, model.predict(X_val))
            logging.info("wordNgrams=%d lr=%.2f val accuracy : %.4f", word_ngrams, lr, val_scores[lr])
        best_lr = max(val_scores, key=val_scores.get)

        start_time = time.time()
        model = train(X_train, y_train, best_lr, word_ngrams, threads)
        train_seconds = time.time() - start_time
        test_accuracy = accuracy_score(y_test, model.predict(X_test))
        results.append(
            {
                "model": "fastText, h=10" + (", bigram" if word_ngrams == 2 else ""),
                "lr": best_lr,
                "train_s": round(train_seconds, 1),
                "train_acc": round(accuracy_score(y_train, model.predict(X_train)), 4),
                "test_acc": round(test_accuracy, 4),
                "paper_acc": PAPER_ACCURACY[word_ngrams],
                "delta": round(test_accuracy - PAPER_ACCURACY[word_ngrams], 4),
            }
        )

    print(pd.DataFrame(results).to_string(index=False))
#                  model   lr  train_s  train_acc  test_acc  paper_acc   delta
#         fastText, h=10 0.10      2.3     0.9515    0.9151      0.915  0.0001
# fastText, h=10, bigram 0.25      8.1     0.9946    0.9226      0.925 -0.0024
# Measured on an AMD Ryzen 7 9700X (CPU, fastText)
