"""
Titles   : NeoBERT: A Next-Generation BERT - 2025
           Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder - 2024 (ModernBERT)
Authors  : Lola Le Breton, Quentin Fournier, Mariam El Mezouar, John X. Morris, Sarath Chandar;
           Benjamin Warner, Antoine Chaffin, Benjamin Clavié, et al.
Papers   : https://arxiv.org/abs/2502.19587
           https://arxiv.org/abs/2412.13663
Note     : A from-scratch bidirectional encoder classifier in the layout both papers share with the
           minGRU/minLSTM blocks of this repo: pre-norm residual blocks, RMSNorm (NeoBERT) in place of
           ModernBERT's LayerNorm, bias-free projections, RoPE attention and a gated feed forward. Two
           configurations the papers disagree on are switches, so they can be benchmarked against each
           other: attention_pattern="global" (every layer global, NeoBERT) vs "alternating" (every
           global_every-th layer global with rope_theta, the others local within local_window with
           local_rope_theta, ModernBERT), and ffn_type "swiglu" (NeoBERT) vs "geglu" (ModernBERT).
           Trained from scratch on the task's own tokens: no masked-language-model pretraining and no
           [CLS] token (neither encoder here produces one), classification pools the masked mean and max
           of the final states, as the other classifiers of this repo do.
"""
import torch
from torch import nn

from nlplay.models.pytorch.layers.layers import GeGLU, ModernMultiHeadAttention, SwiGLU
from nlplay.models.pytorch.utils import copy_pretrained_vectors, masked_max, masked_mean, padding_mask, reset_padding_embedding

FEED_FORWARD = {"swiglu": SwiGLU, "geglu": GeGLU}
ATTENTION_PATTERNS = ("global", "alternating")


class ModernEncoderBlock(nn.Module):
    """
    Pre-norm residual block: x + Attention(RMSNorm(x)), then x + FeedForward(RMSNorm(x)), no biases except
    where ModernMultiHeadAttention is given them.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        ffn_type: str = "swiglu",
        ffn_size: int | None = None,
        dropout: float = 0.1,
        attention_type: str = "global",
        local_window: int | None = None,
        rope_theta: float = 10000.0,
    ):
        """
        :param ffn_type: "swiglu" or "geglu", see FEED_FORWARD.
        :param ffn_size: gated feed-forward width, see SwiGLU if None.
        :param attention_type: "global" (every real token attends to every other) or "local" (within
            local_window on either side).
        :param local_window: sliding window radius of a local layer, ignored by a global one.
        :param rope_theta: RoPE base of this layer's attention.
        """
        super(ModernEncoderBlock, self).__init__()
        if ffn_type not in FEED_FORWARD:
            raise ValueError(f"ffn_type must be one of {tuple(FEED_FORWARD)}, got {ffn_type!r}")
        if attention_type not in ("global", "local"):
            raise ValueError(f"attention_type must be 'global' or 'local', got {attention_type!r}")
        if attention_type == "local" and local_window is None:
            raise ValueError("a local block needs a local_window radius (0 attends to the token itself only)")
        self.attention_type = attention_type
        self.norm_attn = nn.RMSNorm(d_model)
        self.attn = ModernMultiHeadAttention(
            d_model, num_heads, dropout=dropout,
            local_window=local_window if attention_type == "local" else None,
            rope_theta=rope_theta,
        )
        self.norm_ffn = nn.RMSNorm(d_model)
        self.ffn = FEED_FORWARD[ffn_type](d_model, ffn_size)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x, mask=None):
        """
        :param x: inputs of shape (batch, seq_len, d_model).
        :param mask: boolean mask of shape (batch, seq_len), True for real tokens.
        :returns: outputs of shape (batch, seq_len, d_model). Padding positions get values, but they are
            masked out as keys and pooled out later, so real tokens never depend on them.
        """
        x = x + self.dropout(self.attn(self.norm_attn(x), mask))
        return x + self.dropout(self.ffn(self.norm_ffn(x)))


class ModernEncoderClassifier(nn.Module):
    """
    Stacked ModernEncoderBlocks over token embeddings, a final RMSNorm, then the masked mean and max over
    real tokens pooled into a linear head.
    """

    def __init__(
        self,
        num_classes: int,
        vocabulary_size: int,
        embedding_size: int,
        d_model: int = 256,
        num_layers: int = 6,
        num_heads: int = 8,
        ffn_type: str = "swiglu",
        ffn_size: int | None = None,
        attention_pattern: str = "global",
        global_every: int = 3,
        local_window: int = 128,
        rope_theta: float = 10000.0,
        local_rope_theta: float = 10000.0,
        dropout: float = 0.1,
        embedding_dropout: float = 0.1,
        padding_idx: int = 0,
        pretrained_vec=None,
    ):
        """
        :param embedding_size: projected to d_model when they differ, e.g. for 100d GloVe vectors.
        :param ffn_type: "swiglu" (NeoBERT) or "geglu" (ModernBERT).
        :param ffn_size: gated feed-forward width, see SwiGLU if None.
        :param attention_pattern: "global" for every layer global, "alternating" for every global_every-th
            layer global and the rest local, ModernBERT's pattern with global_every 3.
        :param local_window: sliding window radius of the local layers.
        :param rope_theta: RoPE base of the global layers, ModernBERT's 160000 for its extended context.
        :param local_rope_theta: RoPE base of the local layers, ModernBERT's 10000.
        :param dropout: on each residual branch (and in the attention), not on the pooled vector.
        :param embedding_dropout: on the embeddings.
        """
        super(ModernEncoderClassifier, self).__init__()
        if attention_pattern not in ATTENTION_PATTERNS:
            raise ValueError(f"attention_pattern must be one of {ATTENTION_PATTERNS}, got {attention_pattern!r}")
        if global_every < 1:
            raise ValueError(f"global_every must be >= 1, got {global_every}")

        self.embedding = nn.Embedding(vocabulary_size, embedding_size, padding_idx=padding_idx)
        if pretrained_vec is not None:
            copy_pretrained_vectors(self.embedding.weight, pretrained_vec)
        reset_padding_embedding(self.embedding)
        self.embedding_dropout = nn.Dropout(p=embedding_dropout)
        self.input_projection = (
            nn.Identity() if embedding_size == d_model else nn.Linear(embedding_size, d_model, bias=False)
        )
        blocks = []
        for layer in range(num_layers):
            is_global = attention_pattern == "global" or (layer + 1) % global_every == 0
            blocks.append(ModernEncoderBlock(
                d_model, num_heads, ffn_type=ffn_type, ffn_size=ffn_size, dropout=dropout,
                attention_type="global" if is_global else "local",
                local_window=local_window,
                rope_theta=rope_theta if is_global else local_rope_theta,
            ))
        self.blocks = nn.ModuleList(blocks)
        self.norm = nn.RMSNorm(d_model)
        # masked mean and max of the last block outputs
        self.linear = nn.Linear(2 * d_model, num_classes)

    def encode(self, x):
        """Return concatenated masked mean and max features for each sequence."""
        mask = padding_mask(x, self.embedding.padding_idx)
        x = self.input_projection(self.embedding_dropout(self.embedding(x)))
        for block in self.blocks:
            x = block(x, mask)
        x = self.norm(x)
        return torch.cat([masked_mean(x, mask), masked_max(x, mask)], dim=1)

    def forward(self, x):
        return self.linear(self.encode(x))
