"""Frozen text embeddings for scikit-learn classifiers."""

from numbers import Integral

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


DEFAULT_MODEL = "MongoDB/mdbr-leaf-mt"
HARRIER_270M = "microsoft/harrier-oss-v1-270m"
IMDB_SENTIMENT_PROMPT = "Instruct: Classify the sentiment of the movie review as positive or negative\nQuery: "


def instruct_prompt(task: str) -> str:
    """Prompt of the instruction-tuned embedding models (E5-instruct, Harrier...): one line describing the task."""
    if not task or not task.strip():
        raise ValueError("task must describe the classification task, e.g. 'Classify the topic of the news article'")
    return f"Instruct: {task.strip()}\nQuery: "


# Sentence-Transformers checkpoints that load without remote code, with the prompt their authors recommend for
# classification: "instruct" models take instruct_prompt(task), the others a fixed prefix or none.
EMBEDDING_PRESETS = {
    "leaf-mt": {"model_name": DEFAULT_MODEL, "instruct": True},
    "harrier-270m": {"model_name": HARRIER_270M, "instruct": True},
    "e5-base-v2": {"model_name": "intfloat/e5-base-v2", "prompt": "query: "},
    "multilingual-e5-large-instruct": {"model_name": "intfloat/multilingual-e5-large-instruct", "instruct": True},
    "bge-base-en-v1.5": {"model_name": "BAAI/bge-base-en-v1.5", "prompt": ""},
    "bge-m3": {"model_name": "BAAI/bge-m3", "prompt": ""},
    "gte-modernbert-base": {"model_name": "Alibaba-NLP/gte-modernbert-base", "prompt": ""},
}


def load_leaf_mt(model_name, *, device, revision, local_files_only, model_kwargs=None):
    # Sentence Transformers is optional for users of the other classifiers.
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as error:
        raise ImportError('LeafMTEncoder requires sentence-transformers>=5.0: pip install "nlplay-ml[hf]"') from error

    # Hub kernels are off: transformers >= 5.x enables them by default, which needs the kernels package and
    # fails on GPUs older than sm70 for its rotary variants. A caller's explicit use_kernels still wins.
    model_kwargs = {"use_kernels": False, **(model_kwargs or {})}
    return SentenceTransformer(
        model_name, device=device, revision=revision, local_files_only=local_files_only,
        trust_remote_code=False, model_kwargs=model_kwargs,
    )


class LeafMTEncoder(TransformerMixin, BaseEstimator):
    """Encode plain text with LEAF-MT for a scikit-learn classifier or embedding export.

    Fitting loads the checkpoint. The encoder is pretrained and its weights are
    frozen. `truncate_dim` retains a prefix of each embedding. `transform`
    returns L2-normalized float32 vectors by default. Use `transform_binary`
    for packed sign bits suitable for storage.
    """

    def __init__(
        self,
        model_name=DEFAULT_MODEL,
        *,
        truncate_dim=None,
        batch_size=32,
        device=None,
        normalize_embeddings=True,
        revision=None,
        local_files_only=False,
        prompt="",
        max_seq_length=None,
        model_dtype=None,
    ):
        self.model_name = model_name
        self.truncate_dim = truncate_dim
        self.batch_size = batch_size
        self.device = device
        self.normalize_embeddings = normalize_embeddings
        self.revision = revision
        self.local_files_only = local_files_only
        self.prompt = prompt
        self.max_seq_length = max_seq_length
        self.model_dtype = model_dtype

    @classmethod
    def from_preset(cls, name: str, task: str | None = None, **params):
        """
        Encoder of an EMBEDDING_PRESETS model with its recommended prompt, e.g.
        LeafMTEncoder.from_preset("e5-base-v2") or LeafMTEncoder.from_preset("harrier-270m", task="Classify the
        sentiment of the movie review as positive or negative"). Instruction models need task.
        """
        if name not in EMBEDDING_PRESETS:
            raise ValueError(f"Unknown preset {name!r}, one of {sorted(EMBEDDING_PRESETS)}")
        preset = EMBEDDING_PRESETS[name]
        if preset.get("instruct"):
            if task is None:
                raise ValueError(f"{name} is an instruction model: pass task, the classification task in one line")
            prompt = instruct_prompt(task)
        elif task is not None:
            raise ValueError(f"{name} takes no task instruction")
        else:
            prompt = preset["prompt"]
        return cls(preset["model_name"], prompt=prompt, **params)

    def fit(self, X, y=None):
        if self.truncate_dim is not None and (
            isinstance(self.truncate_dim, bool)
            or not isinstance(self.truncate_dim, Integral)
            or self.truncate_dim < 1
        ):
            raise ValueError("truncate_dim must be a positive integer or None")
        if isinstance(self.batch_size, bool) or not isinstance(self.batch_size, Integral) or self.batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        if self.max_seq_length is not None and (
            isinstance(self.max_seq_length, bool)
            or not isinstance(self.max_seq_length, Integral)
            or self.max_seq_length < 1
        ):
            raise ValueError("max_seq_length must be a positive integer or None")

        model_options = {"model_kwargs": {"dtype": self.model_dtype}} if self.model_dtype is not None else {}
        model = load_leaf_mt(
            self.model_name, device=self.device, revision=self.revision, local_files_only=self.local_files_only,
            **model_options,
        )
        if self.max_seq_length is not None:
            model.max_seq_length = min(model.max_seq_length, int(self.max_seq_length))
        get_dimension = getattr(model, "get_embedding_dimension", None)
        if get_dimension is None:
            get_dimension = model.get_sentence_embedding_dimension
        dimension = get_dimension()
        if dimension is None:
            raise ValueError("The checkpoint does not expose a sentence embedding dimension")
        if self.truncate_dim is not None and self.truncate_dim > dimension:
            raise ValueError(f"truncate_dim must not exceed the checkpoint dimension ({dimension})")
        self.embedding_dim_ = dimension if self.truncate_dim is None else int(self.truncate_dim)
        self.model_ = model
        return self

    def transform(self, X):
        check_is_fitted(self, "model_")
        if isinstance(X, str):
            raise ValueError("Pass a sequence of documents, for example [text]")
        documents = list(X)
        if not documents:
            return np.empty((0, self.embedding_dim_), dtype=np.float32)
        return np.asarray(
            self.model_.encode(
                documents, batch_size=int(self.batch_size), prompt=self.prompt, truncate_dim=self.embedding_dim_,
                normalize_embeddings=self.normalize_embeddings, convert_to_numpy=True, show_progress_bar=False,
            ),
            dtype=np.float32,
        )

    def transform_binary(self, X):
        """Return uint8 sign bits, packed most significant bit first with zero padding in the last byte."""
        return np.packbits(self.transform(X) > 0, axis=1)
