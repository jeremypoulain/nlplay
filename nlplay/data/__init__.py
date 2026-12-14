"""Dataset and word vector downloads and cache, e.g. ``from nlplay.data import DSManager, DS`` (imported on first
use)."""

from nlplay.utils.lazy_exports import lazy_exports

__all__, __getattr__, __dir__ = lazy_exports(__name__, {
    "DS": ".cache",
    "Partitions": ".partitions",
    "WV": ".cache",
    "DSManager": ".cache",
    "WordVectorsManager": ".cache",
    "CacheManager": ".cache",
    "load_word_vectors": ".cache",
    "DatasetReport": ".report",
    "dataset_report": ".report",
})
