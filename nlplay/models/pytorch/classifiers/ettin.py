"""
Title    : Seq vs Seq: An Open Suite of Paired Encoders and Decoders - 2025
Authors  : Orion Weller, Kathryn Ricci, Marc Marone, Antoine Chaffin, Dawn Lawrie, Benjamin Van Durme
Papers   : https://arxiv.org/abs/2507.11412
Note     : The Ettin encoders are the ModernBERT recipe (see classifiers/modern_encoder.py for the
           from-scratch version) retrained on fully open data with open checkpoints, in sizes from 17M
           to 1B. This wrapper uses one of them — jhu-clsp/ettin-encoder-150m (MIT) by default, the
           smallest suite member (17M) being available as ETTIN_17M — as an externally pretrained
           condition, reported separately from the from-scratch benchmark: frozen
           under no_grad with a trained linear head by default, or fine-tuned end to end with
           train_encoder=True. The transformers dependency is imported lazily in load_pretrained_encoder,
           the optional-dependency case, so the rest of the repo imports without it; the weights and
           tokenizer are downloaded from the Hugging Face Hub on first use.
"""
import contextlib

import numpy as np
import torch
from torch import nn

from nlplay.models.pytorch.utils import masked_max, masked_mean

DEFAULT_MODEL = "jhu-clsp/ettin-encoder-150m"
ETTIN_17M = "jhu-clsp/ettin-encoder-17m"  # smallest suite member (17M, 256d), same wrapper
POOLINGS = ("mean", "cls", "mean_max")


def load_pretrained_encoder(model_name: str = DEFAULT_MODEL):
    """
    :returns: (encoder, tokenizer) of a Hugging Face encoder such as an Ettin encoder, on CPU.
        SDPA attention is requested explicitly so no flash-attn install is ever attempted, and hub
        kernels are disabled: their rotary variants only ship sm70+ builds (and need the kernels
        package), which breaks loading on CPU and older GPUs for no measurable gain here.
    :raises ImportError: transformers is not installed (the [hf] extra pins transformers >= 5.16).
    """
    try:
        from transformers import AutoModel, AutoTokenizer
    except ImportError as error:
        raise ImportError(
            'EttinClassifier needs transformers >= 5.16 to load pretrained weights: pip install "nlplay-ml[hf]"'
        ) from error
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    encoder = AutoModel.from_pretrained(model_name, attn_implementation="sdpa", use_kernels=False)
    return encoder, tokenizer


def encode_texts(tokenizer, texts) -> list[np.ndarray]:
    """
    Tokenize texts with a pretrained encoder's tokenizer, [CLS]/[SEP] included and no padding:
    the sequences SequenceDataset pads per batch.
    """
    if tokenizer is None:
        raise ValueError("encode_texts needs the tokenizer of the pretrained encoder")
    if isinstance(texts, str):
        texts = [texts]
    input_ids = tokenizer(list(texts), add_special_tokens=True)["input_ids"]
    return [np.asarray(ids, dtype=np.int32) for ids in input_ids]


class EttinClassifier(nn.Module):
    """
    A pretrained Ettin encoder pooled over its tokens into a linear classifier head.
    Texts have to be tokenized with the encoder's own tokenizer, see encode_texts.
    """

    def __init__(
        self,
        num_classes: int,
        model_name: str = DEFAULT_MODEL,
        pooling: str = "mean",
        dropout: float = 0.1,
        train_encoder: bool = False,
        encoder=None,
        tokenizer=None,
        padding_idx: int | None = None,
        hidden_size: int | None = None,
    ):
        """
        :param pooling: "mean" masked mean of the token states (the embedder default), "cls" the first
            token's state (sequences tokenized with [CLS] first and post padding, as encode_texts and
            SequenceDataset produce), or "mean_max" their masked mean and max concatenated.
        :param dropout: on the pooled vector before the head.
        :param train_encoder: fine-tune the encoder end to end instead of reading it frozen under no_grad.
        :param encoder: an already loaded encoder module, loaded from model_name when None; a test seam
            that also lets one loaded encoder serve several heads, which must all share the same
            train_encoder policy (separate encoder instances are required otherwise).
        :param tokenizer: the encoder's tokenizer, kept for its pad_token_id.
        :param padding_idx: mask padding token, the tokenizer's pad_token_id if given, else the one of the
            encoder config, else 0.
        :param hidden_size: the encoder's hidden size, read from its config when None.
        """
        super(EttinClassifier, self).__init__()
        if pooling not in POOLINGS:
            raise ValueError(f"pooling must be one of {POOLINGS}, got {pooling!r}")
        loaded_tokenizer = None
        if encoder is None:
            encoder, loaded_tokenizer = load_pretrained_encoder(model_name)
        self.tokenizer = tokenizer if tokenizer is not None else loaded_tokenizer
        self.encoder = encoder
        self.pooling = pooling
        self.train_encoder = bool(train_encoder)
        if padding_idx is None:
            padding_idx = getattr(self.tokenizer, "pad_token_id", None)
        if padding_idx is None:
            padding_idx = getattr(getattr(encoder, "config", None), "pad_token_id", None)
        self.padding_idx = 0 if padding_idx is None else padding_idx
        if hidden_size is None:
            hidden_size = getattr(getattr(encoder, "config", None), "hidden_size", None)
        if hidden_size is None:
            raise ValueError("cannot read hidden_size from the encoder config, pass hidden_size explicitly")

        self.dropout = nn.Dropout(p=dropout)
        self.linear = nn.Linear(hidden_size * (2 if pooling == "mean_max" else 1), num_classes)
        # A shared encoder keeps the training policy of its first head: another head with a different
        # policy would silently freeze (or unfreeze) the encoder of the first
        shared_policy = getattr(self.encoder, "_nlplay_train_encoder", None)
        if shared_policy is not None and bool(shared_policy) != self.train_encoder:
            raise ValueError(
                "this encoder is already shared by an EttinClassifier with "
                f"train_encoder={bool(shared_policy)}, pass a separate encoder instance for "
                f"train_encoder={self.train_encoder}"
            )
        self.encoder._nlplay_train_encoder = self.train_encoder
        for parameter in self.encoder.parameters():
            parameter.requires_grad_(self.train_encoder)
        if not self.train_encoder:
            # Frozen from construction, so the first forward does not apply encoder dropout either
            self.encoder.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        if not self.train_encoder:
            # A frozen encoder stays in eval under no_grad: no dropout noise in the pooled features
            self.encoder.eval()
        return self

    def _last_hidden_state(self, x, mask):
        # Frozen: no autograd graph through the encoder, its activations are not stored for a backward
        # that would discard them anyway
        with contextlib.nullcontext() if self.train_encoder else torch.no_grad():
            outputs = self.encoder(input_ids=x, attention_mask=mask.long())
        if hasattr(outputs, "last_hidden_state"):
            return outputs.last_hidden_state
        if isinstance(outputs, dict):
            return outputs["last_hidden_state"]
        if isinstance(outputs, (tuple, list)):
            return outputs[0]
        if torch.is_tensor(outputs):
            return outputs
        raise TypeError(f"unexpected encoder output type: {type(outputs)}")

    def forward(self, x):
        """
        :param x: token ids of shape (batch, seq_len) from the encoder's tokenizer, padded with its pad id.
        :returns: class logits of shape (batch, num_classes).
        """
        if self.padding_idx is None:
            mask = torch.ones_like(x, dtype=torch.bool)
        else:
            mask = x != self.padding_idx
        states = self._last_hidden_state(x, mask)
        if self.pooling == "cls":
            pooled = states[:, 0]
        elif self.pooling == "mean_max":
            pooled = torch.cat([masked_mean(states, mask), masked_max(states, mask)], dim=1)
        else:
            pooled = masked_mean(states, mask)
        return self.linear(self.dropout(pooled))
