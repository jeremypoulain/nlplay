"""
Linear SVM on TF-IDF features with the sklearn SGDClassifier update rules (LinearSVM + LinearSGD), trained by the
PytorchModelTrainer, then sklearn SGDClassifier on the same features as the reference, with the same model
selection: one epoch at a time, the best validation epoch kept, and the same early stopping patience.
"""
import copy
import logging
import re
import string
import time

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.model_selection import train_test_split

from nlplay.data.cache import DSManager, DS
from nlplay.features.text_cleaner import base_cleaner
from nlplay.models.pytorch.classifiers.linear_svm import LinearSGD, LinearSVM
from nlplay.models.pytorch.dataset import SparseCSRDataset
from nlplay.models.pytorch.losses import OneVsRestLoss
from nlplay.models.pytorch.trainer import PytorchModelTrainer

logging.basicConfig(format="%(asctime)s %(message)s", level=logging.INFO, datefmt="%Y-%m-%d %H:%M:%S")

# Input data files, the cleaned csv files are cached on disk after the first run
train_csv, _, test_csv = DSManager(DS.IMDB.value).get_partition_paths(base_cleaner)

# Inputs & Model Parameters
ngram_range = (1, 2)
min_df = 2
loss = "modified_huber"
penalty = "l2"  # "l2", "l1", "elasticnet" or None
alpha = 1e-5
l1_ratio = 0.15
learning_rate = "optimal"
average = False
num_epochs = 10
early_stopping_patience = 3
batch_size = 32
val_size = 0.1

re_tok = re.compile("([%s“”¨«»®´·º½¾¿¡§£₤‘’])" % string.punctuation)


def tokenizer(text):
    return re_tok.sub(r" \1 ", text).split()


if __name__ == "__main__":
    df_train, df_test = pd.read_csv(train_csv), pd.read_csv(test_csv)
    X, y = df_train.iloc[:, 0].fillna("").astype(str).tolist(), df_train.iloc[:, 1].to_numpy()
    X_test, y_test = df_test.iloc[:, 0].fillna("").astype(str).tolist(), df_test.iloc[:, 1].to_numpy()
    X_train, X_val, y_train, y_val = train_test_split(X, y, stratify=y, test_size=val_size, random_state=123)

    # TF-IDF rows are L2 normalized, which keeps the summed minibatch steps close to consecutive ones
    vectorizer = TfidfVectorizer(tokenizer=tokenizer, token_pattern=None, ngram_range=ngram_range, min_df=min_df,
                                 sublinear_tf=True)
    X_train = vectorizer.fit_transform(X_train)
    X_val, X_test = vectorizer.transform(X_val), vectorizer.transform(X_test)
    num_classes = int(y.max()) + 1
    logging.info(f"{X_train.shape[1]} features, {X_train.nnz / X_train.shape[0]:.0f} non zeros per text")

    probability = loss if loss in ("log_loss", "modified_huber") else "softmax"
    model = LinearSVM(X_train.shape[1], num_classes, probability=probability)
    # sum: the step uses the sum of the per sample gradients, as sklearn
    criterion = OneVsRestLoss(loss, reduction="sum")
    optimizer = LinearSGD(model, alpha=alpha, penalty=penalty, l1_ratio=l1_ratio, learning_rate=learning_rate,
                          average=average)
    trainer = PytorchModelTrainer(model, criterion, optimizer,
                                  train_ds=SparseCSRDataset(X_train, y_train), val_ds=SparseCSRDataset(X_val, y_val),
                                  test_ds=SparseCSRDataset(X_test, y_test), batch_size=batch_size, n_workers=0,
                                  epochs=num_epochs, early_stopping_patience=early_stopping_patience)
    start = time.time()
    trainer.train_evaluate()
    torch_seconds = time.time() - start

    # Reference: sklearn on the same features, one epoch per partial_fit, selected as the trainer does
    clf = SGDClassifier(loss=loss, penalty=penalty, alpha=alpha, l1_ratio=l1_ratio, learning_rate=learning_rate,
                        average=average, random_state=0)
    best_score, best_epoch, best_clf, counter = -np.inf, 0, None, 0
    start = time.time()
    for epoch in range(1, num_epochs + 1):
        clf.partial_fit(X_train, y_train, classes=np.arange(num_classes))
        score = clf.score(X_val, y_val)
        if score > best_score:
            best_score, best_epoch, best_clf, counter = score, epoch, copy.deepcopy(clf), 0
        else:
            counter += 1
            if counter >= early_stopping_patience:
                break
    sklearn_seconds = time.time() - start
    logging.info(f"sklearn SGDClassifier: best epoch {best_epoch}, validation accuracy {best_score:.4f}, "
                 f"test accuracy {best_clf.score(X_test, y_test):.4f}, {sklearn_seconds:.1f} s for {epoch} epochs "
                 f"including the evaluations")
    logging.info(f"LinearSVM: test accuracy {trainer.test_metrics['accuracy']:.4f}, {torch_seconds:.1f} s "
                 f"including the evaluations, see the trainer summary above")
# ngram_range = (1, 2)
# min_df = 2
# loss = 'modified_huber'
# penalty = 'l2'
# alpha = 1e-05
# l1_ratio = 0.15
# learning_rate = 'optimal'
# average = False
# num_epochs = 10
# early_stopping_patience = 3
# batch_size = 32
# val_size = 0.1
# 2026-12-14 16:56:49 ------------------------------------------
# 2026-12-14 16:56:49 ---              SUMMARY               ---
# 2026-12-14 16:56:49 ------------------------------------------
# 2026-12-14 16:56:49 Number of model parameters : 412688
# 2026-12-14 16:56:49 Total Training Time: 0m 20s
# 2026-12-14 16:56:49 Total Time: 0m 20s
# 2026-12-14 16:56:49 Best Epoch: 9 - Val accuracy: 0.917600
# 2026-12-14 16:56:49 ------------------------------------------
# 2026-12-14 16:56:49 Test metrics :
# 2026-12-14 16:56:49    accuracy          : 0.903760
# 2026-12-14 16:56:49    f1_macro          : 0.903759
# 2026-12-14 16:56:49    roc_auc           : 0.962756
# 2026-12-14 16:56:49    log_loss          : 0.324543
# 2026-12-14 16:56:50 sklearn SGDClassifier: best epoch 6, validation accuracy 0.9164, test accuracy 0.8935, 0.3 s for 9 epochs including the evaluations
# 2026-12-14 16:56:50 LinearSVM: test accuracy 0.9038, 21.9 s including the evaluations, see the trainer summary above
# Measured on a GTX 1080
