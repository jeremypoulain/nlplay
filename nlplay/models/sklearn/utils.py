"""scikit-learn version compatibility helpers."""

from collections.abc import Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression

# scikit-learn 1.10 deprecates LogisticRegression(C) for alpha = 1 / C (same fit), removed in 1.14; the older
# supported versions (>= 1.6) only have C.
LOGREG_HAS_ALPHA = "alpha" in LogisticRegression().get_params()


def logreg_strength(C: float | Sequence[float], prefix: str = "") -> dict:
    """
    LogisticRegression parameter of an inverse regularization strength C, as alpha = 1 / C on scikit-learn >= 1.10
    and as C before, e.g. ``pipeline.set_params(**logreg_strength(0.5, "clf__"))``.
    :param C: inverse regularization strength, or a list of them for a GridSearchCV grid. NumPy scalars and
        zero-dimensional arrays count as scalars, one-dimensional arrays and sequences as grids.
    :param prefix: parameter prefix of the classifier in a pipeline, e.g. "clf__".
    """
    if not LOGREG_HAS_ALPHA:
        return {prefix + "C": C}
    if isinstance(C, Sequence) or np.ndim(C) > 0:
        return {prefix + "alpha": [1.0 / c for c in C]}
    scalar = C.item() if hasattr(C, "item") else C
    return {prefix + "alpha": 1.0 / scalar}
