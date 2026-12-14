import numpy as np
import pytest
from scipy.sparse import csr_matrix

from nlplay.models.sklearn.classifiers.skl_nbsvm import NBSVM


@pytest.mark.parametrize("n_classes", [2, 3])
@pytest.mark.parametrize("loss", ["log_loss", "modified_huber"])
@pytest.mark.parametrize("sparse", [False, True])
def test_folded_nbsvm_matches_native_estimators(n_classes, loss, sparse):
    rng = np.random.default_rng(42)
    labels = np.tile(np.arange(n_classes), 20)
    X = rng.integers(0, 3, size=(len(labels), 8))
    X[np.arange(len(labels)), labels] += 3
    X = csr_matrix(X) if sparse else X
    model = NBSVM(loss=loss, binarize=False, random_state=0).fit(X, labels)
    scaled = [model._scale(X, ratio) for ratio in model.ratios_]
    scores = np.column_stack([est.decision_function(data) for est, data in zip(model.estimators_, scaled)])
    proba = np.column_stack([est.predict_proba(data)[:, 1] for est, data in zip(model.estimators_, scaled)])
    if n_classes == 2:
        scores = scores[:, 0]
        proba = np.column_stack([1 - proba[:, 0], proba[:, 0]])
    else:
        denom = proba.sum(axis=1, keepdims=True)
        proba = np.divide(proba, denom, out=np.full_like(proba, 1 / n_classes), where=denom != 0)

    np.testing.assert_allclose(model.decision_function(X), scores, atol=1e-12)
    np.testing.assert_allclose(model.predict_proba(X), proba, atol=1e-12)
    del model._coef, model._intercept
    np.testing.assert_allclose(model.decision_function(X), scores, atol=1e-12)


def _weighted_problem(n_classes=3):
    rng = np.random.default_rng(0)
    labels = np.tile(np.arange(n_classes), 10)
    X = rng.integers(0, 3, size=(len(labels), 8))
    X[np.arange(len(labels)), labels] += 3
    return X, labels, rng.integers(1, 4, size=len(labels))


@pytest.mark.parametrize("sparse", [False, True])
def test_sample_weight_counts_documents_in_the_naive_bayes_ratios(sparse):
    X, labels, weights = _weighted_problem()
    repeated = np.repeat(np.arange(len(labels)), weights)
    data, repeated_data = (csr_matrix(X), csr_matrix(X[repeated])) if sparse else (X, X[repeated])
    weighted = NBSVM(random_state=0).fit(data, labels, sample_weight=weights)
    duplicated = NBSVM(random_state=0).fit(repeated_data, labels[repeated])
    np.testing.assert_allclose(weighted.ratios_, duplicated.ratios_)


def test_unit_sample_weight_changes_nothing():
    X, labels, _ = _weighted_problem()
    plain = NBSVM(random_state=0).fit(X, labels)
    unit = NBSVM(random_state=0).fit(X, labels, sample_weight=np.ones(len(labels)))
    np.testing.assert_allclose(unit.decision_function(X), plain.decision_function(X))
