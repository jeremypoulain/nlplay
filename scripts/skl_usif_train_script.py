import logging
import time
from pprint import pprint
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from nlplay.data.cache import DSManager, DS, WordVectorsManager, WV
from nlplay.features.fasttext_features import read_word_vectors
from nlplay.features.sentence_embeddings import USIFVectorizer
from nlplay.features.text_cleaner import base_cleaner
from nlplay.models.sklearn.utils import logreg_strength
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
    pretrained_vec = WordVectorsManager(WV.GLOVE_EN6B_300.value).get_wv_path()

    # Inputs & Model Parameters
    m = 5  # number of common discourse vectors removed
    normalize = "reference"  # word vectors normalization of the uSIF reference code
    C_grid = np.logspace(-3, 2, 6).tolist()

    # Data preparation, base_cleaner lowercases and splits the punctuation as in GloVe 6B
    df_train = pd.read_csv(train_csv)
    df_test = pd.read_csv(test_csv)
    # An empty review is an empty CSV field, which read_csv returns as NaN: downstream code splits and
    # tokenizes strings (the cleaner would have turned NaN into "" on the direct path).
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

    start_time = time.time()
    words, vectors = read_word_vectors(pretrained_vec)
    word_vectors = dict(zip(words, vectors, strict=True))
    logging.info(
        "{} word vectors loaded - Time elapsed: {}".format(
            len(word_vectors), get_elapsed_time(start_time)
        )
    )

    # uSIF sentence embeddings, unsupervised: word probabilities and common components
    # estimated on the train texts, n is the average text length (about 11 for STS)
    n = int(round(np.mean([len(x.split()) for x in X_train])))
    start_time = time.time()
    usif = USIFVectorizer(word_vectors, n=n, m=m, normalize=normalize)
    E_train = usif.fit_transform(X_train)
    E_test = usif.transform(X_test)
    logging.info(
        "uSIF embeddings (n={}, a={:.2e}) - Time elapsed: {}".format(
            n, usif.a_, get_elapsed_time(start_time)
        )
    )
    del word_vectors, vectors

    # Classifier tuned with a cross validation on the train embeddings
    pipeline = Pipeline(
        [("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=2000))]
    )
    search = GridSearchCV(
        pipeline,
        logreg_strength(C_grid, "clf__"),
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        scoring="accuracy",
        n_jobs=-1,
    )
    search.fit(E_train, y_train)

    print("Best Parameters:")
    pprint(search.best_params_)
    print("CV accuracy : " + str(search.best_score_))
    print("Training accuracy : " + str(search.score(E_train, y_train)))

    # Score with the test data
    y_preds = search.predict(E_test)
    print("Test accuracy : " + str(accuracy_score(y_test, y_preds)))
    # Reference result, 2026-12-15, AMD Ryzen 7 9700X (CPU), with the defaults above:
    # 2026-12-15 06:04:58 400001 word vectors loaded - Time elapsed: 0m 2s
    # 2026-12-15 06:05:14 uSIF embeddings (n=274, a=5.71e-02) - Time elapsed: 0m 16s
    # Best Parameters:
    # {'clf__alpha': 10.0}  (alpha = 1 / C on scikit-learn >= 1.10, so C = 0.1)
    # CV accuracy : 0.83956
    # Training accuracy : 0.84632
    # Test accuracy : 0.83516
    # Previous reference (2026-09-25, hardware not recorded, before empty reviews were filled with ""):
    #   best C = 0.01, CV accuracy 0.83944, test accuracy 0.83672.
