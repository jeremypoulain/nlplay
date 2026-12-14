"""
Title    : Model2Vec: Fast State-of-the-Art Static Embeddings - 2024
Authors  : Stephan Tulkens, Thomas van Dongen (MinishLab)
Source   : https://github.com/MinishLab/model2vec
Note     : A sentence transformer distilled into one static vector per token (per-token teacher
           forward passes, PCA reduction, SIF-style reweighting of the token vectors); a sentence
           embedding is the mean of its token vectors, so encoding is a lookup and an average with
           no neural network at inference. This module reimplements that inference path in numpy
           for the released checkpoints (POTION, Blink - MIT) instead of depending on the upstream
           package: the embedding table (model.safetensors) and fast tokenizer (tokenizer.json) are
           downloaded from the Hugging Face Hub on first use, like LeafMTEncoder, or read from a
           local checkpoint folder. huggingface_hub, safetensors and tokenizers are imported lazily
           in load_static_embeddings, the optional-dependency case, so the rest of the repo imports
           without them.
"""
from numbers import Integral
from pathlib import Path

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


POTION_BASE_8M = "minishlab/potion-base-8M"
BLINK_8M = "minishlab/blink-8M"
POTION_MULTILINGUAL_128M = "minishlab/potion-multilingual-128M"
DEFAULT_MODEL = POTION_BASE_8M


def load_static_embeddings(model_name, *, revision=None, local_files_only=False):
    """
    :returns: (embeddings, tokenizer, weights, token_mapping) of a Model2Vec checkpoint such as
        POTION or Blink: the (vocab, dim) static table as float32, its fast tokenizer, and the
        optional per-token weights / vocabulary mapping of vocabulary-quantized checkpoints
        (None when the checkpoint has none).
    :raises ImportError: huggingface_hub, safetensors or tokenizers is not installed.
    """
    # huggingface_hub, safetensors and tokenizers are optional for users of the other classifiers.
    try:
        from huggingface_hub import snapshot_download
        from safetensors.numpy import load_file
        from tokenizers import Tokenizer
    except ImportError as error:
        raise ImportError(
            "Model2VecEncoder requires huggingface_hub, safetensors and tokenizers: "
            "pip install huggingface_hub safetensors tokenizers"
        ) from error

    folder = Path(model_name)
    if not folder.is_dir():
        folder = Path(snapshot_download(
            model_name, revision=revision, local_files_only=local_files_only,
            allow_patterns=["model.safetensors", "tokenizer.json", "config.json"],
        ))
    model_path = folder / "model.safetensors"
    if not model_path.is_file():
        raise ValueError(f"No model.safetensors in {folder}: not a Model2Vec checkpoint folder")
    tokenizer_path = folder / "tokenizer.json"
    if not tokenizer_path.is_file():
        raise ValueError(f"No tokenizer.json in {folder}: not a Model2Vec checkpoint folder")
    tensors = load_file(str(model_path))
    embeddings = tensors.get("embeddings", tensors.get("embedding"))
    if embeddings is None:
        raise ValueError(f"{model_path} holds no embeddings tensor (keys: {sorted(tensors)})")
    return (np.asarray(embeddings, dtype=np.float32), Tokenizer.from_file(str(tokenizer_path)),
            tensors.get("weights"), tensors.get("token_mapping"))


class Model2VecEncoder(TransformerMixin, BaseEstimator):
    """Encode plain text with a Model2Vec static model for a scikit-learn classifier or embedding export.

    Fitting loads the checkpoint table and tokenizer. The model is pretrained and frozen: `transform`
    tokenizes each document without the special tokens of the tokenizer post-processor (e.g. [CLS] and
    [SEP] for POTION), truncates the token list to `max_length`, then drops the unknown token, remaps and
    weights the token ids when the checkpoint carries a vocabulary mapping / per-token weights, and
    averages the static vectors, as the upstream StaticModel.encode does. `truncate_dim` retains a prefix of each embedding, `transform` returns L2-normalized
    float32 vectors by default, and `transform_binary` returns packed sign bits for storage.
    Documents without any token become zero vectors.
    """

    def __init__(
        self,
        model_name=DEFAULT_MODEL,
        *,
        truncate_dim=None,
        normalize_embeddings=True,
        max_length=512,
        revision=None,
        local_files_only=False,
    ):
        self.model_name = model_name
        self.truncate_dim = truncate_dim
        self.normalize_embeddings = normalize_embeddings
        self.max_length = max_length
        self.revision = revision
        self.local_files_only = local_files_only

    def fit(self, X, y=None):
        if self.truncate_dim is not None and (
            isinstance(self.truncate_dim, bool)
            or not isinstance(self.truncate_dim, Integral)
            or self.truncate_dim < 1
        ):
            raise ValueError("truncate_dim must be a positive integer or None")
        if self.max_length is not None and (
            isinstance(self.max_length, bool)
            or not isinstance(self.max_length, Integral)
            or self.max_length < 1
        ):
            raise ValueError("max_length must be a positive integer or None")

        embeddings, tokenizer, weights, token_mapping = load_static_embeddings(
            self.model_name, revision=self.revision, local_files_only=self.local_files_only,
        )
        if embeddings.ndim != 2:
            raise ValueError(f"The checkpoint embeddings must be a 2D table, got shape {embeddings.shape}")
        if token_mapping is None and embeddings.shape[0] != tokenizer.get_vocab_size():
            raise ValueError(
                f"The checkpoint holds {embeddings.shape[0]} vectors for a tokenizer vocabulary "
                f"of {tokenizer.get_vocab_size()} tokens, without a vocabulary mapping"
            )
        dimension = embeddings.shape[1]
        if self.truncate_dim is not None and self.truncate_dim > dimension:
            raise ValueError(f"truncate_dim must not exceed the checkpoint dimension ({dimension})")
        self.embedding_dim_ = dimension if self.truncate_dim is None else int(self.truncate_dim)
        self.embeddings_ = embeddings[:, : self.embedding_dim_]
        self.tokenizer_ = tokenizer
        # The unknown token is dropped from the average, as upstream
        unk_token = getattr(tokenizer.model, "unk_token", None)
        self.unk_token_id_ = None if unk_token is None else tokenizer.token_to_id(unk_token)
        self.weights_ = None if weights is None else np.asarray(weights, dtype=np.float64)
        self.token_mapping_ = None if token_mapping is None else np.asarray(token_mapping)
        return self

    def transform(self, X):
        check_is_fitted(self, "embeddings_")
        if isinstance(X, str):
            raise ValueError("Pass a sequence of documents, for example [text]")
        documents = list(X)
        if not documents:
            return np.empty((0, self.embedding_dim_), dtype=np.float32)
        max_length = None if self.max_length is None else int(self.max_length)
        out = np.zeros((len(documents), self.embedding_dim_), dtype=np.float64)
        for i, document in enumerate(documents):
            ids = self.tokenizer_.encode(document, add_special_tokens=False).ids
            if max_length is not None:
                ids = ids[:max_length]
            if self.unk_token_id_ is not None:
                ids = [i for i in ids if i != self.unk_token_id_]
            if not ids:
                continue
            rows = ids if self.token_mapping_ is None else self.token_mapping_[ids]
            vectors = self.embeddings_[rows].astype(np.float64)
            if self.weights_ is not None:
                vectors = vectors * self.weights_[ids][:, None]
            out[i] = vectors.mean(axis=0)
        if self.normalize_embeddings:
            norms = np.linalg.norm(out, axis=1, keepdims=True)
            out = out / np.where(norms > 0, norms, 1.0)
        return out.astype(np.float32)

    def transform_binary(self, X):
        """Return uint8 sign bits, packed most significant bit first with zero padding in the last byte."""
        return np.packbits(self.transform(X) > 0, axis=1)
