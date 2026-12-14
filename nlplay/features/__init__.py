"""Text features and encoders, e.g. ``from nlplay.features import WordEncoder`` (imported on first use)."""

from nlplay.utils.lazy_exports import lazy_exports

__all__, __getattr__, __dir__ = lazy_exports(__name__, {
    "FastTextFeaturizer": ".fasttext_features",
    "LeafMTEncoder": ".leaf_mt",
    "Model2VecEncoder": ".model2vec",
    "SIFVectorizer": ".sentence_embeddings",
    "USIFVectorizer": ".sentence_embeddings",
    "SequenceEncoder": ".sequence_encoders",
    "WordEncoder": ".sequence_encoders",
    "ByteBPEEncoder": ".sequence_encoders",
    "DataVectorizer": ".text_vectorizer",
    "base_cleaner": ".text_cleaner",
})
