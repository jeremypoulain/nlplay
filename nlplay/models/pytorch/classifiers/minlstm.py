"""
Title    : Were RNNs All We Needed? - 2024
Authors  : Leo Feng, Frederick Tung, Mohamed Osama Ahmed, Yoshua Bengio, Hossein Hajimirsadeghi
Papers   : https://arxiv.org/abs/2410.01201
Note     : The LSTM half of the minGRU paper. The forget and input gates keep separate projections, but their
           normalized forms f' = f / (f + i) and i' = i / (f + i) sum to 1, so the state scale does not drift
           with the sequence length, and the candidate uses the same positive activation g as minGRU, which
           keeps b >= 0 for the one-stream log scan. The normalized form the paper's appendix lists for its
           log-space implementation is used: with a and b the forget and input logits,
           f' = sigmoid(softplus(-b) - softplus(-a)), which stays finite when both sigmoids underflow to 0,
           where f / (f + i) is 0 / 0.
"""
import torch
import torch.nn.functional as F
from torch import nn

from nlplay.models.pytorch.classifiers.mingru import g
from nlplay.models.pytorch.layers.layers import SwiGLU
from nlplay.models.pytorch.layers.scan import SCAN_METHODS, masked_affine_scan
from nlplay.models.pytorch.utils import copy_pretrained_vectors, masked_max, masked_mean, padding_mask, reset_padding_embedding


def _normalized_gates(forget_logit: torch.Tensor, input_logit: torch.Tensor):
    """
    :returns: (f', i'), the forget and input gates normalized to sum to 1, computed as sigmoids of the
        log-sigmoid difference so that saturated logits of either sign neither cancel nor divide by zero.
    """
    diff = F.softplus(-forget_logit) - F.softplus(-input_logit)
    return torch.sigmoid(-diff), torch.sigmoid(diff)


def _recurrence_coefficients(projection):
    # Promote before forming the product so small updates can accumulate in the scan.
    if projection.dtype in (torch.float16, torch.bfloat16):
        projection = projection.float()
    forget_logit, input_logit, candidate = projection.chunk(3, dim=-1)
    decay, input_gate = _normalized_gates(forget_logit, input_logit)
    return decay, input_gate * g(candidate)


def _pool_states(x, mask):
    mean = masked_mean(x, mask)
    maximum = masked_max(x, mask) if x.size(1) else mean
    return torch.cat((mean, maximum), dim=1)


class MinLSTMLayer(nn.Module):
    """
    h_t = f'_t * h_{t-1} + i'_t * g(W_h x_t), with f_t = sigmoid(W_f x_t) and i_t = sigmoid(W_i x_t) normalized
    to f'_t = f_t / (f_t + i_t) and i'_t = i_t / (f_t + i_t). The gates do not depend on h_{t-1}, so every step
    is computed at once by the masked scan, and step runs one step at a time.
    """

    def __init__(self, input_size, hidden_size, bidirectional=False, scan="log"):
        super(MinLSTMLayer, self).__init__()
        if scan not in SCAN_METHODS:
            raise ValueError(f"scan must be one of {SCAN_METHODS}, got {scan!r}")
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.bidirectional = bidirectional
        self.scan = scan
        # forget gate, input gate and candidate state of each direction from one projection
        self.linear = nn.Linear(input_size, hidden_size * 3 * (2 if bidirectional else 1))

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
            if x.size(1):
                update = masked_affine_scan(decay, update, mask, reverse=reverse,
                                            method=self.scan, nonnegative=True)
            out.append(update.to(projection.dtype))
        return torch.cat(out, dim=2)

    def step(self, x_t, h_prev=None):
        """
        One step of the forward direction, for streaming inference.
        :param x_t: input of shape (batch, input_size).
        :param h_prev: previous state of shape (batch, hidden_size), zeros if None.
        :returns: state of shape (batch, hidden_size), kept in float32 for float16 or bfloat16 projections
            so small updates can accumulate across calls.
        """
        if self.bidirectional:
            raise RuntimeError("step runs the forward direction only, the layer is bidirectional")
        decay, h_t = _recurrence_coefficients(self.linear(x_t))
        if h_prev is None:
            return h_t
        return decay * h_prev + h_t


class MinLSTMClassifier(nn.Module):
    """
    minLSTM layers stacked with dropout, then the masked mean and max of the last layer. An adaptation to
    classification, not the paper architecture, whose blocks add normalization, residual connections and a
    feed forward layer, as MinLSTMBlockClassifier does.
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
        super(MinLSTMClassifier, self).__init__()

        self.embedding = nn.Embedding(vocabulary_size, embedding_size, padding_idx=padding_idx)
        if pretrained_vec is not None:
            copy_pretrained_vectors(self.embedding.weight, pretrained_vec)
        reset_padding_embedding(self.embedding)
        self.dropout = nn.Dropout(p=dropout)

        layers = []
        input_size = embedding_size
        for _ in range(num_layers):
            layers.append(MinLSTMLayer(input_size, hidden_size, bidirectional, scan))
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
        return self.linear(_pool_states(x, mask))


class MinLSTMBlock(nn.Module):
    """
    Pre-norm residual block: x + MinLSTM(RMSNorm(x)), then x + SwiGLU(RMSNorm(x)). The minLSTM output is
    projected back to d_model, which also mixes the two directions.
    """

    def __init__(self, d_model, hidden_size=None, ffn_size=None, bidirectional=True, dropout=0.1, scan="log"):
        """
        :param hidden_size: minLSTM state size per direction, d_model if None.
        :param ffn_size: SwiGLU width, see SwiGLU if None.
        :param dropout: applied to each branch before it is added to the residual stream.
        """
        super(MinLSTMBlock, self).__init__()
        self.norm_minlstm = nn.RMSNorm(d_model)
        self.minlstm = MinLSTMLayer(d_model, hidden_size or d_model, bidirectional, scan)
        self.minlstm_out = nn.Linear(self.minlstm.output_size, d_model, bias=False)
        self.norm_ffn = nn.RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, ffn_size)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x, mask=None):
        """
        :param x: inputs of shape (batch, seq_len, d_model).
        :param mask: boolean mask of shape (batch, seq_len), True for real tokens. Padding positions get
            values, but they never reach a real token, as the minLSTM skips them and the rest is per token.
        :returns: outputs of shape (batch, seq_len, d_model).
        """
        x = x + self.dropout(self.minlstm_out(self.minlstm(self.norm_minlstm(x), mask)))
        return x + self.dropout(self.ffn(self.norm_ffn(x)))


class MinLSTMBlockClassifier(nn.Module):
    """
    Stacked MinLSTMBlock layers, a final RMSNorm, then the masked mean and max over real tokens. The block
    follows the modern recurrent layouts (pre-norm, residual, gated feed forward), with a bidirectional
    minLSTM as the token mixer since classification sees the whole text.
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
        :param hidden_size: minLSTM state size per direction, d_model if None.
        :param ffn_size: SwiGLU width, see SwiGLU if None.
        :param dropout: on each residual branch.
        :param embedding_dropout: on the embeddings.
        """
        super(MinLSTMBlockClassifier, self).__init__()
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
            MinLSTMBlock(d_model, hidden_size, ffn_size, bidirectional, dropout, scan) for _ in range(num_layers)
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
        return self.linear(_pool_states(x, mask))
