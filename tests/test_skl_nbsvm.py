import numpy as np
import pytest
from scipy.sparse import csr_matrix
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_is_fitted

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
    scores = np.column_stack([est.decision_function(data) for est, data in zip(model.estimators_, scaled, strict=True)])
    proba = np.column_stack([est.predict_proba(data)[:, 1]
                             for est, data in zip(model.estimators_, scaled, strict=True)])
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


def test_failed_refit_preserves_the_fitted_model():
    X = np.array([[1.0, 0], [0, 1], [1, 0], [0, 1]])
    y = np.array([0, 1, 0, 1])
    model = NBSVM(random_state=0).fit(X, y)
    classes, predictions = model.classes_.copy(), model.predict(X)
    proba = model.predict_proba(X)

    with pytest.raises(ValueError, match="at least 2 classes"):
        model.fit(X, ["c", "c", "c", "c"])
    np.testing.assert_array_equal(model.classes_, classes)
    np.testing.assert_array_equal(model.predict(X), predictions)
    np.testing.assert_allclose(model.predict_proba(X), proba)

    # A training failure part way through (here an invalid SGD loss) preserves it too.
    model.set_params(loss="not_a_loss")
    with pytest.raises(ValueError, match="loss"):
        model.fit(X, y)
    model.set_params(loss="log_loss")
    np.testing.assert_array_equal(model.predict(X), predictions)

    # A successful refit still replaces the fitted state.
    model.fit(X, np.array(["yes", "no", "yes", "no"]))
    np.testing.assert_array_equal(model.classes_, ["no", "yes"])


def test_failed_first_fit_is_not_fitted():
    X = np.array([[1.0, 0], [0, 1]])
    model = NBSVM()
    with pytest.raises(ValueError, match="at least 2 classes"):
        model.fit(X, ["c", "c"])
    with pytest.raises(NotFittedError):
        check_is_fitted(model)
    with pytest.raises(NotFittedError):
        model.predict(X)


@pytest.mark.parametrize("sparse", [False, True])
def test_tiny_alpha_keeps_ratios_finite(sparse):
    X = np.array([[1.0, 0], [0, 1]])
    if sparse:
        X = csr_matrix(X)
    model = NBSVM(alpha=1e-20, binarize=False, random_state=0).fit(X, [0, 1])
    assert np.isfinite(model.ratios_).all()
    assert np.isfinite(model.decision_function(X)).all()
    # The usual smoothing value is unchanged in behaviour.
    plain = NBSVM(alpha=1.0, binarize=False, random_state=0).fit(X, [0, 1])
    assert np.isfinite(plain.ratios_).all()


# One example per class on purpose (the counts are what is tested): sklearn's regression-target hint
# and the short SGD run's convergence warnings are expected
@pytest.mark.filterwarnings("ignore:The number of unique classes:UserWarning")
@pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")
def test_many_classes_dense_counts():
    n_classes, n_features = 60, 8
    X = np.zeros((n_classes, n_features))
    X[np.arange(n_classes), np.arange(n_classes) % n_features] = 1.0
    X[np.arange(n_classes), (np.arange(n_classes) + 1) % n_features] += 0.5
    model = NBSVM(max_iter=20, random_state=0).fit(X, np.arange(n_classes))
    assert model.ratios_.shape == (n_classes, n_features)
    assert np.isfinite(model.ratios_).all()
    assert model.predict(X).shape == (n_classes,)


def test_unit_sample_weight_changes_nothing():
    X, labels, _ = _weighted_problem()
    plain = NBSVM(random_state=0).fit(X, labels)
    unit = NBSVM(random_state=0).fit(X, labels, sample_weight=np.ones(len(labels)))
    np.testing.assert_allclose(unit.decision_function(X), plain.decision_function(X))
