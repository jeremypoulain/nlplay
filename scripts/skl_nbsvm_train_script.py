import re
import string
from pprint import pprint
import optuna
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline
from nlplay.data.cache import DSManager, DS
from nlplay.experiments.tuning import create_study, make_sklearn_objective
from nlplay.features.text_cleaner import base_cleaner
from nlplay.models.sklearn.classifiers.skl_nbsvm import NBSVM
from nlplay.utils.parlib import parallelApply

re_tok = re.compile("([%s“”¨«»®´·º½¾¿¡§£₤‘’])" % string.punctuation)


def tokenizer(text):
    # Punctuation kept as tokens, as in the NBSVM paper
    return re_tok.sub(r" \1 ", text).split()


if __name__ == "__main__":

    # Text cleaning, when use_preprocessed_cache is True the cleaned csv files are
    # cached on disk after the first run and loaded directly on the next ones
    use_preprocessed_cache = True
    train_csv, val_csv, test_csv = DSManager(DS.IMDB.value).get_partition_paths(
        base_cleaner if use_preprocessed_cache else None
    )

    # Data preparation
    df_train = pd.read_csv(train_csv)
    # An empty review is an empty CSV field, which read_csv returns as NaN: the tokenizer needs strings
    # (the cleaner would have turned NaN into "" on the direct path).
    df_train[df_train.columns[0]] = df_train[df_train.columns[0]].fillna("")
    df_train = df_train.sample(frac=1, random_state=42)
    df_test = pd.read_csv(test_csv)
    df_test[df_test.columns[0]] = df_test[df_test.columns[0]].fillna("")
    if not use_preprocessed_cache:
        df_train[df_train.columns[0]] = parallelApply(
            df_train[df_train.columns[0]], base_cleaner, 3
        )
    if not use_preprocessed_cache:
        df_test[df_test.columns[0]] = parallelApply(
            df_test[df_test.columns[0]], base_cleaner, 3
        )

    # Train/test set creation
    X_train = df_train[df_train.columns[0]].tolist()
    y_train = df_train[df_train.columns[1]].tolist()
    X_test = df_test[df_test.columns[0]].tolist()
    y_test = df_test[df_test.columns[1]].tolist()

    # Pipeline definition, NBSVM binarizes the counts (binarize=True) as in the paper
    pipeline = Pipeline(
        [
            ("vect", CountVectorizer(tokenizer=tokenizer, token_pattern=None)),
            ("clf", NBSVM(random_state=42)),
        ]
    )

    # Parameter search space, given to each Optuna trial as set_params arguments
    def suggest(trial):
        return {
            "vect__ngram_range": (1, trial.suggest_int("max_ngram", 2, 3)),
            "vect__min_df": trial.suggest_int("vect__min_df", 1, 3),
            "clf__loss": trial.suggest_categorical("clf__loss", ["log_loss", "hinge", "modified_huber"]),
            "clf__alpha": trial.suggest_float("clf__alpha", 0.1, 1.0),
            "clf__sgd_alpha": trial.suggest_float("clf__sgd_alpha", 1e-8, 1e-3, log=True),
        }

    # 5-fold cross-validated accuracy on the training data, the median pruner stops a trial
    # after a fold when its running mean is below the median of the previous trials
    objective = make_sklearn_objective(pipeline, suggest, X_train, y_train, cv=5, seed=42)
    study = create_study(direction="maximize", seed=42, pruner="median", n_startup_trials=5)
    study.optimize(objective, n_trials=15)

    best_params = suggest(optuna.trial.FixedTrial(study.best_params))
    print("Best CV accuracy : " + str(study.best_value))
    print("Best Parameters:")
    pprint(best_params)

    # Fit the model with the optimal hyperparameters
    pipeline.set_params(**best_params)
    pipeline.fit(X_train, y_train)
    print("Training accuracy : " + str(pipeline.score(X_train, y_train)))

    # Score with the test data
    y_preds = pipeline.predict(X_test)
    print("Test accuracy : " + str(accuracy_score(y_test, y_preds)))
    # Optuna, 15 trials (4 pruned), 12 min on an AMD Ryzen 7 9700X (CPU):
    # Best CV accuracy : 0.91948
    # Best Parameters:
    # {'clf__alpha': 0.6775070183170271,
    #  'clf__loss': 'log_loss',
    #  'clf__sgd_alpha': 0.0004046643682834122,
    #  'vect__min_df': 2,
    #  'vect__ngram_range': (1, 3)}
    # Training accuracy : 0.9998
    # Test accuracy : 0.91784
    # Previously with hyperopt TPE (15 trials, best CV accuracy 0.91908, alpha 0.882, sgd_alpha 0.00097,
    # min_df 3, ngram_range (1, 3)): test accuracy 0.918
