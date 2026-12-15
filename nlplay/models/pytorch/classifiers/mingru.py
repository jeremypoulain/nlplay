"""
Title    : Were RNNs All We Needed? - 2024
Authors  : Leo Feng, Frederick Tung, Mohamed Osama Ahmed, Yoshua Bengio, Hossein Hajimirsadeghi
Papers   : https://arxiv.org/abs/2410.01201
"""
import torch
from torch import nn

from nlplay.models.pytorch.layers.layers import SwiGLU
from nlplay.models.pytorch.layers.scan import SCAN_METHODS, masked_affine_scan
from nlplay.models.pytorch.utils import copy_pretrained_vectors, masked_max, masked_mean, padding_mask, reset_padding_embedding


def g(x: torch.Tensor) -> torch.Tensor:
    """Positive activation of the candidate state, x + 0.5 above 0 and sigmoid below, continuous at 0."""
    return torch.where(x >= 0, x + 0.5, torch.sigmoid(x))


def _recurrence_coefficients(projection):
    # Promote before forming the update so small sigmoid(k) * g(h_tilde) products do not round to
    # zero in float16/bfloat16 before they can accumulate (as in MinLSTMLayer)
    if projection.dtype in (torch.float16, torch.bfloat16):
        projection = projection.float()
    k, h_tilde = projection.chunk(2, dim=-1)
    # 1 - z as sigmoid(-k): 1 - sigmoid(k) cancels to 0 in float32 from k of about 17, which loses
    # the decay and its gradient
    return torch.sigmoid(-k), torch.sigmoid(k) * g(h_tilde)


class MinGRULayer(nn.Module):
    """
    h_t = (1 - z_t) * h_{t-1} + z_t * g(W_h x_t), with z_t = sigmoid(W_z x_t). The gates do not depend on
    h_{t-1}, so every step is computed at once by the masked scan, and step runs one step at a time.
    """

    def __init__(self, input_size, hidden_size, bidirectional=False, scan="log"):
        super(MinGRULayer, self).__init__()
        if scan not in SCAN_METHODS:
            raise ValueError(f"scan must be one of {SCAN_METHODS}, got {scan!r}")
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.bidirectional = bidirectional
        self.scan = scan
        # z and the candidate state of each direction from one projection
        self.linear = nn.Linear(input_size, hidden_size * 2 * (2 if bidirectional else 1))

    @property
    def output_size(self):
        return self.hidden_size * (2 if self.bidirectional else 1)

    def forward(self, x, mask=None):
        """
        :param x: inputs of shape (batch, seq_len, input_size).
        :param mask: boolean mask of shape (batch, seq_len), True for real tokens. The state passes through
            the padding unchanged, whatever its side.
        :returns: states of shape (batch, seq_len, output_size), the backward direction last.
        """
        directions = self.linear(x).chunk(2 if self.bidirectional else 1, dim=2)
        out = []
        # strict=False: chunk yields one direction when not bidirectional
        for reverse, projection in zip((False, True), directions, strict=False):
            decay, update = _recurrence_coefficients(projection)
            # update > 0, so the scan runs its single stream path over the promoted coefficients
            states = masked_affine_scan(decay, update, mask, reverse=reverse,
                                        method=self.scan, nonnegative=True) if x.size(1) else update
            out.append(states.to(projection.dtype))
        return torch.cat(out, dim=2)

    def step(self, x_t, h_prev=None):
        """
        One step of the forward direction, for streaming inference.
        :param x_t: input of shape (batch, input_size).
        :param h_prev: previous state of shape (batch, hidden_size), zeros if None.
        :returns: state of shape (batch, hidden_size), kept in float32 for float16 or bfloat16
            projections so small updates can accumulate across calls.
        """
        if self.bidirectional:
            raise RuntimeError("step runs the forward direction only, the layer is bidirectional")
        decay, h_t = _recurrence_coefficients(self.linear(x_t))
        if h_prev is None:
            return h_t
        return decay * h_prev + h_t


class MinGRUClassifier(nn.Module):
    """
    minGRU layers stacked with dropout, then the masked mean and max of the last layer. An adaptation to
    classification, not the paper architecture, whose blocks add normalization, residual connections and a
    feed forward layer, as MinGRUBlockClassifier does.
    """

    def __init__(
        self,
        num_classes: int,
        vocabulary_size: int,
        embedding_size: int,
        hidden_size: int = 128,
        num_layers: int = 2,
        bidirectional: bool = True,
        dropout: float = 0.2,
        padding_idx: int = 0,
        pretrained_vec=None,
        scan: str = "log",
    ):
        super(MinGRUClassifier, self).__init__()

        self.embedding = nn.Embedding(vocabulary_size, embedding_size, padding_idx=padding_idx)
        if pretrained_vec is not None:
            copy_pretrained_vectors(self.embedding.weight, pretrained_vec)
        reset_padding_embedding(self.embedding)
        self.dropout = nn.Dropout(p=dropout)

        layers = []
        input_size = embedding_size
        for _ in range(num_layers):
            layers.append(MinGRULayer(input_size, hidden_size, bidirectional, scan))
            input_size = layers[-1].output_size
        self.layers = nn.ModuleList(layers)
        # masked mean and max of the last layer states
        self.linear = nn.Linear(2 * input_size, num_classes)

    def forward(self, x):
        mask = padding_mask(x, self.embedding.padding_idx)
        x = self.dropout(self.embedding(x))
        for layer in self.layers:
            x = self.dropout(layer(x, mask))
        # A bidirectional state is not complete at the last token, so every real token is pooled
        pooled = torch.cat([masked_mean(x, mask), masked_max(x, mask)], dim=1)
        return self.linear(pooled)


class MinGRUBlock(nn.Module):
    """
    Pre-norm residual block: x + MinGRU(RMSNorm(x)), then x + SwiGLU(RMSNorm(x)). The minGRU output is
    projected back to d_model, which also mixes the two directions.
    """

    def __init__(self, d_model, hidden_size=None, ffn_size=None, bidirectional=True, dropout=0.1, scan="log"):
        """
        :param hidden_size: minGRU state size per direction, d_model if None.
        :param ffn_size: SwiGLU width, see SwiGLU if None.
        :param dropout: applied to each branch before it is added to the residual stream.
        """
        super(MinGRUBlock, self).__init__()
        self.norm_mingru = nn.RMSNorm(d_model)
        self.mingru = MinGRULayer(d_model, hidden_size or d_model, bidirectional, scan)
        self.mingru_out = nn.Linear(self.mingru.output_size, d_model, bias=False)
        self.norm_ffn = nn.RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, ffn_size)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x, mask=None):
        """
        :param x: inputs of shape (batch, seq_len, d_model).
        :param mask: boolean mask of shape (batch, seq_len), True for real tokens. Padding positions get
            values, but they never reach a real token, as the minGRU skips them and the rest is per token.
        :returns: outputs of shape (batch, seq_len, d_model).
        """
        x = x + self.dropout(self.mingru_out(self.mingru(self.norm_mingru(x), mask)))
        return x + self.dropout(self.ffn(self.norm_ffn(x)))


class MinGRUBlockClassifier(nn.Module):
    """
    Stacked MinGRUBlock layers, a final RMSNorm, then the masked mean and max over real tokens. The block
    follows the modern recurrent layouts (pre-norm, residual, gated feed forward), with a bidirectional
    minGRU as the token mixer since classification sees the whole text.
    """

    def __init__(
        self,
        num_classes: int,
        vocabulary_size: int,
        embedding_size: int,
        d_model: int = 256,
        num_layers: int = 4,
        hidden_size: int | None = None,
        ffn_size: int | None = None,
        bidirectional: bool = True,
        dropout: float = 0.1,
        embedding_dropout: float = 0.1,
        padding_idx: int = 0,
        pretrained_vec=None,
        scan: str = "log",
    ):
        """
        :param embedding_size: projected to d_model when they differ, e.g. for 100d GloVe vectors.
        :param hidden_size: minGRU state size per direction, d_model if None.
        :param dropout: on each residual branch.
        :param embedding_dropout: on the embeddings.
        """
        super(MinGRUBlockClassifier, self).__init__()
        if scan not in SCAN_METHODS:
            raise ValueError(f"scan must be one of {SCAN_METHODS}, got {scan!r}")

        self.embedding = nn.Embedding(vocabulary_size, embedding_size, padding_idx=padding_idx)
        if pretrained_vec is not None:
            copy_pretrained_vectors(self.embedding.weight, pretrained_vec)
        reset_padding_embedding(self.embedding)
        self.embedding_dropout = nn.Dropout(p=embedding_dropout)
        self.input_projection = (
            nn.Identity() if embedding_size == d_model else nn.Linear(embedding_size, d_model, bias=False)
        )
        self.blocks = nn.ModuleList(
            MinGRUBlock(d_model, hidden_size, ffn_size, bidirectional, dropout, scan) for _ in range(num_layers)
        )
        self.norm = nn.RMSNorm(d_model)
        # masked mean and max of the last block outputs
        self.linear = nn.Linear(2 * d_model, num_classes)

    def forward(self, x):
        mask = padding_mask(x, self.embedding.padding_idx)
        x = self.input_projection(self.embedding_dropout(self.embedding(x)))
        for block in self.blocks:
            x = block(x, mask)
        x = self.norm(x)
        pooled = torch.cat([masked_mean(x, mask), masked_max(x, mask)], dim=1)
        return self.linear(pooled)
