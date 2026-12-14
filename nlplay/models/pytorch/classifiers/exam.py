"""
Title   : Explicit Interaction Model towards Text Classification
Author  : Cunxiao Du, Zhaozheng Chin, Fuli Feng, Lei Zhu, Tian Gan, Liqiang Nie
Papers  : https://arxiv.org/pdf/1811.09386.pdf
"""
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.nn as nn
from torch.nn import functional as F, init

from nlplay.features.text_vectorizer import DataVectorizer
from nlplay.models.pytorch.utils import copy_pretrained_vectors, warn_unused_device, compact_padding, get_activation_module, reset_padding_embedding


class EXAM(nn.Module):
    def __init__(
        self,
        num_classes: int,
        vocabulary_size: int,
        embedding_size: int = 128,
        region_size: int = 7,
        max_sent_len: int = 256,
        activation_function: str = "relu",
        padding_idx: int = 0,
        drop_out: float = 0.2,
        pretrained_vec=None,
        update_embedding: bool = True,
        device: str | None = None,
    ):
        """
        Args:
            num_classes (int) : number of classes
            vocabulary_size (int): number of items in the vocabulary
            embedding_size (int): size of the embeddings
            padding_idx (int): default 0; Embedding will not use this index
            max_sent_len (int): aggregation width, and the maximum number of input tokens
            drop_out (float) : deprecated and unused, kept for backward compatibility (the reference model has no dropout)
            pretrained_vec (nd.array): default None : numpy matrix containing pretrained word vectors
            update_embedding: bool (boolean) : default True : option to train/freeze the word embedding layer
            device (str) : deprecated and unused, kept for backward compatibility, the input device is used
        """
        super(EXAM, self).__init__()
        if region_size < 1 or region_size % 2 == 0 or max_sent_len < region_size:
            raise ValueError("region_size must be positive, odd, and no greater than max_sent_len")
        self.num_classes = num_classes
        self.vocabulary_size = vocabulary_size
        self.max_sent_len = max_sent_len
        self.region_size = region_size
        self.region_radius = self.region_size // 2
        self.embedding_size = embedding_size
        self.activation_function = activation_function.lower()
        self.drop_out = drop_out
        self.pretrained_vec = pretrained_vec
        self.update_embedding = update_embedding
        self.padding_idx = padding_idx
        warn_unused_device(device, "EXAM")
        self.device = None if device is None else torch.device(device)

        # Embedding layers required for the region embedding (Word Context Scenario)
        self.embedding = nn.Embedding(
            num_embeddings=vocabulary_size,
            embedding_dim=region_size * self.embedding_size,
            padding_idx=padding_idx,
        )
        self.embedding_region = nn.Embedding(
            num_embeddings=vocabulary_size,
            embedding_dim=self.embedding_size,
            padding_idx=padding_idx,
        )

        self.activation = get_activation_module(activation_function.lower())

        # EXAM adds 2 extra linear layers (dense1/dense2) on top of the default region embedding models
        self.dense0 = nn.Linear(self.embedding_size, num_classes)
        self.dense1 = nn.Linear(self.max_sent_len, self.max_sent_len * 2)
        self.dense2 = nn.Linear(self.max_sent_len * 2, 1)

        # Pretrained vectors are word embeddings (embedding_size), the context units stay random
        init.xavier_uniform_(self.embedding.weight)
        if self.pretrained_vec is not None:
            copy_pretrained_vectors(self.embedding_region.weight, self.pretrained_vec)
        reset_padding_embedding(self.embedding)
        reset_padding_embedding(self.embedding_region)
        self.embedding.weight.requires_grad = update_embedding
        self.embedding_region.weight.requires_grad = update_embedding

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        key = prefix + "dense1.weight"
        weight = state_dict.get(key)
        radius = self.region_radius
        if radius and weight is not None and weight.shape == (2 * self.max_sent_len, self.max_sent_len - 2 * radius):
            # Old checkpoints omitted the boundary centers.
            state_dict[key] = F.pad(weight, (radius, radius))
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def forward(self, x):
        x, mask = compact_padding(x, self.embedding_region.padding_idx)
        x, mask = x[:, :self.max_sent_len], mask[:, :self.max_sent_len]
        if x.size(1) == 0:
            x = F.pad(x, (0, 1), value=self.embedding_region.padding_idx or 0)
            mask = F.pad(mask, (0, 1), value=False)

        # Center a region at each token, including tokens at the document edges.
        border = (self.region_radius, self.region_radius)
        regions = F.pad(x, border, value=self.embedding_region.padding_idx or 0).unfold(1, self.region_size, 1)
        neighbors = F.pad(mask, border, value=False).unfold(1, self.region_size, 1)
        context = self.embedding(x).unflatten(-1, (self.region_size, self.embedding_size))
        projected = self.embedding_region(regions) * context
        features = projected.masked_fill(~neighbors.unsqueeze(-1), float("-inf")).amax(dim=2)
        features = features.masked_fill(~mask.unsqueeze(-1), 0)
        interaction = self.dense0(features).masked_fill(~mask.unsqueeze(-1), 0).transpose(1, 2)
        # Only the small class-by-position tensor needs the fixed checkpoint width.
        padded = F.pad(interaction, (0, self.max_sent_len - interaction.size(-1)))
        return self.dense2(self.activation(self.dense1(padded))).squeeze(-1) + padded.sum(dim=2)


def _cleaner_identity(cleaner):
    """Checkpoint identity of a text cleaner: None when absent, its qualified name when it has one,
    and an explicit description for callables without one (e.g. functools.partial), so a present
    cleaner is never recorded as an absent one."""
    if cleaner is None:
        return None
    qualname = getattr(cleaner, "__qualname__", None)
    if isinstance(qualname, str) and qualname:
        return qualname
    func = getattr(cleaner, "func", None)
    if func is not None and hasattr(cleaner, "args"):
        # functools.partial: identify it by its wrapped callable and arguments, keywords sorted so that
        # partials differing only by keyword order get the same identity
        name = getattr(func, "__qualname__", type(func).__name__)
        keywords = dict(sorted((getattr(cleaner, "keywords", None) or {}).items()))
        return f"partial:{name}:{getattr(cleaner, 'args', ())!r}:{keywords!r}"
    return f"<unidentifiable callable: {type(cleaner).__qualname__}>"


def save_exam_checkpoint(path, model, vectorizer, *, ds_max_seq=None, raw_preprocess_func=None):
    """Save EXAM weights, model settings and the fitted token IDs in one checkpoint."""
    model_config = {
        key: getattr(model, key)
        for key in ("num_classes", "vocabulary_size", "embedding_size", "region_size",
                    "max_sent_len", "activation_function", "padding_idx", "update_embedding")
    }
    vocabulary = list(vectorizer.index2w)
    if len(vocabulary) != model.vocabulary_size or vectorizer.w2index != {
        token: index for index, token in enumerate(vocabulary)
    }:
        raise ValueError("The fitted vocabulary does not match the model embedding IDs")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True) if path.is_file() else {}
    checkpoint.update(
        model={key: value.detach().cpu() for key, value in model.state_dict().items()},
        exam={
            "model_config": model_config,
            "vocabulary": vocabulary,
            "vectorizer_config": {
                key: getattr(vectorizer, key) for key in ("ngram_range", "stop_words", "use_unk_tok")
            } | {"punctuation_tokenizer": getattr(vectorizer, "punctuation_tokenizer", None)},
            "ds_max_seq": model.max_sent_len if ds_max_seq is None else ds_max_seq,
            "preprocess_func": _cleaner_identity(vectorizer.preprocess_func),
            "raw_preprocess_func": _cleaner_identity(raw_preprocess_func),
        },
    )
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / path.name
        torch.save(checkpoint, temporary)
        os.replace(temporary, path)


class EXAMTextPredictor:
    """Encode raw text with the fitted vocabulary and score it with EXAM."""

    def __init__(self, model, vectorizer, *, seq_len, raw_preprocess_func=None):
        self.model = model
        self.vectorizer = vectorizer
        self.seq_len = seq_len
        self.raw_preprocess_func = raw_preprocess_func

    def encode(self, texts, *, pad_to_max=True):
        """Post-pad token IDs and keep the tail of longer sequences, as in DSGenerator."""
        if isinstance(texts, str):
            texts = [texts]
        if self.raw_preprocess_func is not None:
            texts = [self.raw_preprocess_func(text) for text in texts]
        sequences = self.vectorizer.transform(texts)
        width = self.seq_len
        if not pad_to_max:
            width = max(1, min(width, max(map(len, sequences), default=0)))
        encoded = torch.full((len(sequences), width), self.vectorizer.padding_index, dtype=torch.long)
        for row, sequence in enumerate(sequences):
            # seq_len 0 keeps no tokens (sequence[-0:] would keep every token)
            tail = sequence[-self.seq_len:] if self.seq_len > 0 else []
            ids = torch.as_tensor(tail, dtype=torch.long)
            encoded[row, :len(ids)] = ids
        return encoded

    @torch.inference_mode()
    def predict_scores(self, texts):
        ids = self.encode(texts, pad_to_max=False)
        return self.model(ids.to(self.model.embedding.weight.device)).cpu()

    def predict(self, texts):
        return self.predict_scores(texts).argmax(dim=1)


def load_exam_checkpoint(path, *, preprocess_func=None, raw_preprocess_func=None, device="cpu"):
    """Restore text inference. Supply the same cleaners used when saving the checkpoint."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    settings = checkpoint.get("exam")
    if settings is None:
        raise ValueError("This checkpoint has no EXAM vocabulary for raw text inference")
    for option, cleaner in (("preprocess_func", preprocess_func), ("raw_preprocess_func", raw_preprocess_func)):
        if settings[option] != _cleaner_identity(cleaner):
            raise ValueError(f"{option} must match the saved cleaner ({settings[option]!r})")

    vectorizer = DataVectorizer(preprocessing_function=preprocess_func, **settings["vectorizer_config"])
    vectorizer._build_vectorizer()
    vectorizer._set_analyzer()
    vectorizer.index2w = settings["vocabulary"]
    vectorizer.w2index = {token: index for index, token in enumerate(vectorizer.index2w)}
    vectorizer.vocab_size = len(vectorizer.index2w)

    model = EXAM(**settings["model_config"])
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()
    return EXAMTextPredictor(
        model, vectorizer, seq_len=settings["ds_max_seq"], raw_preprocess_func=raw_preprocess_func,
    )
