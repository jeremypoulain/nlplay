"""NLPlay: text classification, sentiment analysis, sentence embeddings and question answering
with scikit-learn and PyTorch."""

from importlib.metadata import PackageNotFoundError, version

# pyproject.toml carries the authoritative version; tests/test_packaging.py guards that this
# fallback (used only in a source checkout without installation) stays in sync with it.
_FALLBACK_VERSION = "0.1.1"

try:
    __version__ = version("nlplay-ml")
except PackageNotFoundError:
    __version__ = _FALLBACK_VERSION
