"""
Title    : Baselines and Bigrams: Simple, Good Sentiment and Topic Classification - 2012
Authors  : Sida Wang and Christopher D. Manning
Papers   : https://www.aclweb.org/anthology/P12-2018.pdf
Source   : https://github.com/lrei/nbsvm (Luis Rei)
Note     : Multiclass (One-vs-Rest) NB-SVM using SGDClassifier as the base classifier instead of
           LinearSVC, which allows to switch between losses (logistic regression, SVM, modified huber)
           and speeds up training. Each feature is scaled by its Naive Bayes log-count ratio
           r = log((p / |p|_1) / (q / |q|_1)), with p and q the smoothed feature counts of the
           class and of all the other classes.
"""
import numpy as np
from joblib import Parallel, delayed
from scipy.sparse import csr_matrix, issparse
from scipy.special import log_expit, logsumexp
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import SGDClassifier
from sklearn.utils.metaestimators import available_if
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import _check_sample_weight, check_is_fitted, validate_data


def _fit_binary(estimator, X, y, sample_weight=None):
    return estimator.fit(X, y, sample_weight=sample_weight)


class NBSVM(ClassifierMixin, BaseEstimator):
    def __init__(
        self,
        loss: str = "log_loss",
        alpha: float = 1.0,
        sgd_alpha: float = 0.001,
        binarize: bool = True,
        max_iter: int = 10000,
        tol: float | None = 1e-3,
        n_jobs: int | None = None,
        random_state: int | None = None,
    ):
        """
        :param loss: SGDClassifier loss, e.g. "log_loss", "hinge" or "modified_huber".
        :param alpha: additive smoothing of the Naive Bayes feature counts.
        :param sgd_alpha: SGDClassifier regularization strength, higher → stronger regularization.
        :param binarize: use 1{x > 0} instead of the raw feature values, as in the paper.
        :param max_iter: maximum number of SGD epochs.
        :param tol: SGD stopping criterion.
        :param n_jobs: number of One-vs-Rest classifiers trained in parallel.
        :param random_state: seed of the SGD shuffling, for reproducible results.
        """
        self.loss = loss
        self.alpha = alpha
        self.sgd_alpha = sgd_alpha
        self.binarize = binarize
        self.max_iter = max_iter
        self.tol = tol
        self.n_jobs = n_jobs
        self.random_state = random_state

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.sparse = True
        tags.input_tags.positive_only = True
        return tags

    def _preprocess(self, X):
        if (X.data if issparse(X) else X).min(initial=0) < 0:
            raise ValueError("Negative values in data passed to NBSVM, X must be non-negative")
        if self.binarize:
            X = (X > 0).astype(np.float64)
        return X

    @staticmethod
    def _scale(X, r):
        return X.multiply(r).tocsr() if issparse(X) else X * r

    def fit(self, X, y, sample_weight=None):
        """
        :param X: non-negative feature matrix of shape (n_samples, n_features), e.g. ngram counts.
        :param y: class labels of shape (n_samples,).
        :param sample_weight: optional weights of shape (n_samples,), applied to the Naive Bayes feature counts
            (an integer weight counts a document that many times) and to the SGD losses.
        :returns: the fitted estimator.
        """
        if not np.isfinite(self.alpha) or self.alpha <= 0:
            raise ValueError("alpha must be finite and positive for Naive Bayes smoothing")
        # Stage everything locally and commit only after training succeeds, so a failed (re)fit
        # leaves a previously fitted model intact and an unfitted one without fitted attributes.
        # validate_data also writes n_features_in_ on self, hence the snapshot taken here.
        state = dict(self.__dict__)
        try:
            X, y = validate_data(self, X, y, accept_sparse="csr", dtype=np.float64)
            check_classification_targets(y)
            X = self._preprocess(X)
            weights = _check_sample_weight(sample_weight, X, dtype=np.float64)
            classes, y_idx = np.unique(y, return_inverse=True)
            n_classes = len(classes)
            if n_classes < 2:
                raise ValueError(f"NBSVM requires at least 2 classes, got {n_classes} class")

            # Feature counts per class (n_classes, n_features), then class vs rest log-count ratios.
            # The sparse indicator accumulates the weighted rows of dense and sparse X alike,
            # without allocating a dense (n_classes, n_classes) identity.
            indicator = csr_matrix((weights, (y_idx, np.arange(len(y_idx)))), shape=(n_classes, len(y_idx)))
            counted = indicator @ X
            counts = counted.toarray() if issparse(counted) else np.asarray(counted, dtype=np.float64)
            # Smooth the other-class counts after subtracting this class, so a tiny alpha is not
            # rounded away by adding it to a dominant total before the subtraction.
            p = counts + self.alpha
            q = counts.sum(axis=0) - counts + self.alpha
            ratios = np.log(p / p.sum(axis=1, keepdims=True)) - np.log(q / q.sum(axis=1, keepdims=True))

            # Binary → a single classifier for the positive class, as in the paper
            positives = [1] if n_classes == 2 else range(n_classes)
            staged_ratios = ratios[list(positives)]
            estimators = Parallel(n_jobs=self.n_jobs)(
                delayed(_fit_binary)(
                    SGDClassifier(
                        loss=self.loss,
                        alpha=self.sgd_alpha,
                        max_iter=self.max_iter,
                        tol=self.tol,
                        random_state=self.random_state,
                    ),
                    self._scale(X, r),
                    (y_idx == k).astype(int),
                    None if sample_weight is None else weights,
                )
                for k, r in zip(positives, staged_ratios, strict=True)
            )
            coef, intercept = self._fold_parameters(estimators, staged_ratios)
            n_iter = max(est.n_iter_ for est in estimators)
        except BaseException:
            self.__dict__.clear()
            self.__dict__.update(state)
            raise
        self.classes_ = classes
        self.ratios_ = staged_ratios
        self.estimators_ = estimators
        self._coef, self._intercept = coef, intercept
        self.n_iter_ = n_iter
        return self

    def _fold_parameters(self, estimators=None, ratios=None):
        estimators = self.estimators_ if estimators is None else estimators
        ratios = self.ratios_ if ratios is None else ratios
        coef = np.stack([est.coef_[0] for est in estimators]) * ratios
        intercept = np.array([est.intercept_[0] for est in estimators])
        return coef, intercept

    def decision_function(self, X):
        """
        :param X: non-negative feature matrix of shape (n_samples, n_features).
        :returns: scores of shape (n_samples,) for binary problems, (n_samples, n_classes) otherwise.
        """
        check_is_fitted(self, ["classes_", "estimators_", "ratios_"])
        X = self._preprocess(validate_data(self, X, accept_sparse="csr", dtype=np.float64, reset=False))
        # Serialized nlplay estimators fitted before the folded weights was stored have estimators_
        # and ratios_ but no _coef/_intercept; refold them here. Objects from the prior GitHub
        # implementation (which carry ``classifiers``, not ``estimators_``, and no ``binarize``)
        # are not supported by this fallback and fail the check_is_fitted above: refit those.
        coef, intercept = (self._coef, self._intercept) if hasattr(self, "_coef") else self._fold_parameters()
        scores = X @ coef.T + intercept
        return scores.ravel() if len(self.classes_) == 2 else scores

    def predict(self, X):
        """
        :param X: non-negative feature matrix of shape (n_samples, n_features).
        :returns: predicted class labels of shape (n_samples,).
        """
        scores = self.decision_function(X)
        if scores.ndim == 1:
            return self.classes_[(scores > 0).astype(int)]
        return self.classes_[scores.argmax(axis=1)]

    def _has_proba(self):
        return self.loss in ("log_loss", "modified_huber")

    @available_if(_has_proba)
    def predict_proba(self, X):
        """
        Probability estimates, only for loss="log_loss" or "modified_huber".
        Multiclass → One-vs-Rest probabilities normalized to sum to 1, as in SGDClassifier.
        :param X: non-negative feature matrix of shape (n_samples, n_features).
        :returns: probabilities of shape (n_samples, n_classes).
        """
        if self.loss == "log_loss":
            return np.exp(self.predict_log_proba(X))
        scores = self.decision_function(X)
        prob = (np.clip(scores, -1.0, 1.0) + 1.0) / 2.0
        if scores.ndim == 1:
            return np.column_stack([1.0 - prob, prob])
        norm = prob.sum(axis=1, keepdims=True)
        # Rows where every OvR probability is 0 get a uniform distribution
        uniform = np.full_like(prob, 1.0 / prob.shape[1])
        return np.where(norm > 0, prob / np.where(norm > 0, norm, 1.0), uniform)

    @available_if(_has_proba)
    def predict_log_proba(self, X):
        """
        :param X: non-negative feature matrix of shape (n_samples, n_features).
        :returns: log probabilities of shape (n_samples, n_classes).
        """
        if self.loss == "log_loss":
            scores = self.decision_function(X)
            if scores.ndim == 1:
                return np.column_stack([log_expit(-scores), log_expit(scores)])
            log_prob = log_expit(scores)
            return log_prob - logsumexp(log_prob, axis=1, keepdims=True)
        with np.errstate(divide="ignore"):
            return np.log(self.predict_proba(X))
