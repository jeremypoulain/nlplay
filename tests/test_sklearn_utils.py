import warnings

import numpy as np
from sklearn.linear_model import LogisticRegression

from nlplay.models.sklearn import utils


def test_logreg_strength_fits_like_c_without_deprecation_warning():
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(40, 3)), np.arange(40) % 2
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        model = LogisticRegression().set_params(**utils.logreg_strength(0.5)).fit(X, y)
    reference = LogisticRegression(**({"alpha": 2.0} if utils.LOGREG_HAS_ALPHA else {"C": 0.5})).fit(X, y)
    np.testing.assert_allclose(model.coef_, reference.coef_)


def test_logreg_strength_prefix_and_grids(monkeypatch):
    monkeypatch.setattr(utils, "LOGREG_HAS_ALPHA", True)
    assert utils.logreg_strength([0.5, 2.0], "clf__") == {"clf__alpha": [2.0, 0.5]}
    assert utils.logreg_strength(np.array([4.0]), "clf__") == {"clf__alpha": [0.25]}
    monkeypatch.setattr(utils, "LOGREG_HAS_ALPHA", False)
    assert utils.logreg_strength(0.5, "clf__") == {"clf__C": 0.5}


def test_logreg_strength_treats_numpy_scalars_as_scalars(monkeypatch):
    monkeypatch.setattr(utils, "LOGREG_HAS_ALPHA", True)
    assert utils.logreg_strength(np.float64(0.5), "clf__") == {"clf__alpha": 2.0}
    assert utils.logreg_strength(np.float32(0.5), "clf__") == {"clf__alpha": 2.0}
    assert utils.logreg_strength(np.array(0.5), "clf__") == {"clf__alpha": 2.0}
    assert utils.logreg_strength(np.array([0.5, 2.0]), "clf__") == {"clf__alpha": [2.0, 0.5]}
    monkeypatch.setattr(utils, "LOGREG_HAS_ALPHA", False)
    assert utils.logreg_strength(np.float64(0.5), "clf__") == {"clf__C": np.float64(0.5)}
