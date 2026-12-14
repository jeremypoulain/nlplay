"""scikit-learn classifiers, e.g. ``from nlplay.models.sklearn.classifiers import NBSVM`` (imported on first use)."""

from nlplay.utils.lazy_exports import lazy_exports

__all__, __getattr__, __dir__ = lazy_exports(__name__, {
    "FastTextClassifier": ".skl_fasttext",
    "NBSVM": ".skl_nbsvm",
})
