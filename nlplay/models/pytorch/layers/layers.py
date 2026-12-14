import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from nlplay.models.pytorch.utils import init_tensor

try:
    from torch.nn.utils.parametrizations import weight_norm
except ImportError:  # PyTorch < 2.1
    from torch.nn.utils import weight_norm


class Highway(torch.nn.Module):
    """
    Title    : Highway Networks - 2015
               Training Very Deep Networks - 2015
    Authors  : Rupesh Kumar Srivastava, Klaus Greff, Jürgen Schmidhuber
    Papers   : https://arxiv.org/pdf/1505.00387.pdf
               https://arxiv.org/pdf/1507.06228.pdf
    Source   : https://github.com/Tencent/NeuralNLP-NeuralClassifier/blob/06a8ed74215cf0e8bf0ee0e2d875f91ed93da06b/model/layers.py#L150
    Notes    : For now we don't limit the type of the gate and forward.
               Caller should init Highway with transformer and carry and guarantee the embedding_dim
               to be matching.
    """

    def __init__(self, transformer_gate, transformer_forward):
        super(Highway, self).__init__()
        self.transformer_forward = transformer_forward
        self.transformer_gate = transformer_gate

    def forward(self, x, gate_input=None, forward_input=None):
        if gate_input is None:
            gate_input = x
        if forward_input is None:
            forward_input = x
        gate = self.transformer_gate(gate_input)
        forward = self.transformer_forward(forward_input)
        return gate * forward + (1 - gate) * x


class Chomp1d(nn.Module):
    """
    Title    : An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling - 2018
    Authors  : Shaojie Bai, J. Zico Kolter, Vladlen Koltun
    Papers   : https://arxiv.org/pdf/1803.01271
    Source   : https://github.com/locuslab/TCN
    """

    def __init__(self, chomp_size):
        super(Chomp1d, self).__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        if self.chomp_size == 0:
            return x
        return x[:, :, : -self.chomp_size].contiguous()


class TemporalBlock(nn.Module):
    """
    Title    : An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling - 2018
    Authors  : Shaojie Bai, J. Zico Kolter, Vladlen Koltun
    Papers   : https://arxiv.org/pdf/1803.01271
    Source   : https://github.com/locuslab/TCN
    """

    def __init__(
        self, n_inputs, n_outputs, kernel_size, stride, dilation, padding, dropout=0.2
    ):
        super(TemporalBlock, self).__init__()
        conv1 = nn.Conv1d(
            n_inputs,
            n_outputs,
            kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
        )
        conv2 = nn.Conv1d(
            n_outputs,
            n_outputs,
            kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
        )
        # Init before weight_norm: it recomputes weight from its magnitude and
        # direction at every forward, so writing weight afterwards is lost
        conv1.weight.data.normal_(0, 0.01)
        conv2.weight.data.normal_(0, 0.01)

        self.conv1 = weight_norm(conv1)
        self.chomp1 = Chomp1d(padding)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)

        self.conv2 = weight_norm(conv2)
        self.chomp2 = Chomp1d(padding)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)

        self.net = nn.Sequential(
            self.conv1,
            self.chomp1,
            self.relu1,
            self.dropout1,
            self.conv2,
            self.chomp2,
            self.relu2,
            self.dropout2,
        )
        self.downsample = (
            nn.Conv1d(n_inputs, n_outputs, 1) if n_inputs != n_outputs else None
        )
        self.relu = nn.ReLU()
        self.init_weights()

    def init_weights(self):
        # conv1 and conv2 are initialized in __init__, before weight_norm
        if self.downsample is not None:
            self.downsample.weight.data.normal_(0, 0.01)

    def forward(self, x):
        out = self.net(x)
        res = x if self.downsample is None else self.downsample(x)
        return self.relu(out + res)


class TemporalConvNet(nn.Module):
    """
    Title    : An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling - 2018
    Authors  : Shaojie Bai, J. Zico Kolter, Vladlen Koltun
    Papers   : https://arxiv.org/pdf/1803.01271
    Source   : https://github.com/locuslab/TCN
    """

    def __init__(self, num_inputs, num_channels, kernel_size=2, dropout=0.2):
        super(TemporalConvNet, self).__init__()
        layers = []
        num_levels = len(num_channels)
        for i in range(num_levels):
            dilation_size = 2 ** i
            in_channels = num_inputs if i == 0 else num_channels[i - 1]
            out_channels = num_channels[i]
            layers += [
                TemporalBlock(
                    in_channels,
                    out_channels,
                    kernel_size,
                    stride=1,
                    dilation=dilation_size,
                    padding=(kernel_size - 1) * dilation_size,
                    dropout=dropout,
                )
            ]

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


class SumAttention(torch.nn.Module):
    """
    Reference: Hierarchical Attention Networks for Document Classification
    """

    def __init__(self, input_dimension, attention_dimension, device=None, dropout=0):
        """
        :param device: optional initial device, kept for backward compatibility. The weights follow the module
            device, e.g. model.to("cuda").
        """
        super(SumAttention, self).__init__()
        self.attention_matrix = torch.nn.Linear(input_dimension, attention_dimension, device=device)
        self.attention_vector = torch.nn.Linear(attention_dimension, 1, bias=False, device=device)
        init_tensor(self.attention_matrix.weight)
        init_tensor(self.attention_vector.weight)
        self.dropout = torch.nn.Dropout(p=dropout)

    def forward(self, inputs, key_mask=None):
        """
        :param inputs: (batch, seq_len, input_dimension).
        :param key_mask: optional boolean mask (batch, seq_len), True for real tokens. Fully masked rows give zeros.
        """
        if inputs.size(1) == 1 and key_mask is None:
            return self.dropout(inputs.squeeze(1))
        u = torch.tanh(self.attention_matrix(inputs))
        scores = self.attention_vector(u).transpose(1, 2)
        alpha = _attention_weights(scores, key_mask)
        return self.dropout(torch.matmul(alpha, inputs).squeeze(1))


class AdditiveAttention(torch.nn.Module):
    """
    Title    : Neural machine translation by jointly learning to align and translate
    Authors  : Dzmitry Bahdanau, Kyunghyun Cho, Yoshua Bengio
    Papers   : https://arxiv.org/abs/1409.0473
    Source   : https://github.com/Tencent/NeuralNLP-NeuralClassifier/blob/06a8ed74215cf0e8bf0ee0e2d875f91ed93da06b/model/layers.py#L45
    Notes    : Also known as Soft Attention or Bahdanau Attention
    """

    def __init__(self, dim, dropout=0):
        super(AdditiveAttention, self).__init__()
        self.w_attention_matrix = nn.Parameter(init_tensor(torch.empty(dim, dim)))
        self.u_attention_matrix = nn.Parameter(init_tensor(torch.empty(dim, dim)))
        self.v_attention_vector = nn.Parameter(init_tensor(torch.empty(dim, 1)))

        self.dropout = torch.nn.Dropout(p=dropout)

    def forward(self, s, h):
        raise NotImplementedError


class AdditiveAttention1D(AdditiveAttention):
    """
    Title    : Neural machine translation by jointly learning to align and translate
    Authors  : Dzmitry Bahdanau, Kyunghyun Cho, Yoshua Bengio
    Papers   : https://arxiv.org/abs/1409.0473
    Source   : https://github.com/Tencent/NeuralNLP-NeuralClassifier/blob/06a8ed74215cf0e8bf0ee0e2d875f91ed93da06b/model/layers.py#L63
    Notes    : Input shape is: [batch, embedding_dim] and [batch, seq_len, embedding_dim]
               Output is same with the first input
    """

    def forward(self, s, h):
        s_attention = s.matmul(self.w_attention_matrix).unsqueeze(1)
        h_attention = h.matmul(self.u_attention_matrix)
        attention = torch.tanh(s_attention + h_attention)
        attention = attention.matmul(self.v_attention_vector).squeeze(-1)
        attention_weight = torch.nn.functional.softmax(attention, -1)
        return self.dropout(attention_weight.unsqueeze(1).matmul(h).squeeze(1))


def _attention_weights(scores, key_mask):
    if key_mask is None:
        return torch.softmax(scores, dim=-1)
    key_mask = key_mask.unsqueeze(1)
    scores = scores.masked_fill(~key_mask, float("-inf"))
    scores = scores.masked_fill(~key_mask.any(dim=-1, keepdim=True), 0)
    return torch.softmax(scores, dim=-1).masked_fill(~key_mask, 0)


class AdditiveAttention2D(AdditiveAttention):
    """
    Title    : Neural machine translation by jointly learning to align and translate
    Authors  : Dzmitry Bahdanau, Kyunghyun Cho, Yoshua Bengio
    Papers   : https://arxiv.org/abs/1409.0473
    Source   : https://github.com/Tencent/NeuralNLP-NeuralClassifier/blob/06a8ed74215cf0e8bf0ee0e2d875f91ed93da06b/model/layers.py#L78
    Notes    : Input shape is: [batch, seq_len, embedding_dim] and [batch, seq_len, embedding_dim]
               Output is same with the first input
    """

    def forward(self, s, h, key_mask=None):
        # [batch, s_len, 1, dim] + [batch, 1, h_len, dim] -> [batch, s_len, h_len, dim]
        s_attention = s.matmul(self.w_attention_matrix).unsqueeze(2)
        h_attention = h.matmul(self.u_attention_matrix).unsqueeze(1)
        attention = torch.tanh(s_attention + h_attention)
        attention = attention.matmul(self.v_attention_vector).squeeze(-1)
        attention_weight = _attention_weights(attention, key_mask)
        return self.dropout(attention_weight.matmul(h))


class DotProductAttention(torch.nn.Module):
    """
    Title    : Attention Is All You Need - 2017
    Authors  : Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones,
               Aidan N. Gomez, Lukasz Kaiser, Illia Polosukhin
    Papers   : https://arxiv.org/abs/1706.03762
    Source   : https://github.com/Tencent/NeuralNLP-NeuralClassifier/blob/06a8ed74215cf0e8bf0ee0e2d875f91ed93da06b/model/layers.py#L95
    Notes    : Input shape is: [batch, seq_len, dim_k] and [batch, seq_len, dim_k]
               [batch, seq_len, dim_v]
               Output is same with the third input
    """

    def __init__(self, scaling_factor=None, dropout=0):
        super(DotProductAttention, self).__init__()
        self.scaling_factor = scaling_factor
        self.dropout = torch.nn.Dropout(p=dropout)

    def forward(self, q, k, v, key_mask=None):
        # Scores are divided by scaling_factor, sqrt(dim_k) by default
        scaling_factor = self.scaling_factor
        if scaling_factor is None:
            scaling_factor = math.sqrt(q.size(2))
        e = q.matmul(k.permute(0, 2, 1)) / scaling_factor
        attention_weight = _attention_weights(e, key_mask)
        return self.dropout(attention_weight.matmul(v))


class MultiHeadAttention(torch.nn.Module):
    """
    Title    : Attention Is All You Need - 2017
    Authors  : Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones,
               Aidan N. Gomez, Lukasz Kaiser, Illia Polosukhin
    Papers   : https://arxiv.org/abs/1706.03762
    Source   : https://github.com/Tencent/NeuralNLP-NeuralClassifier/blob/06a8ed74215cf0e8bf0ee0e2d875f91ed93da06b/model/layers.py#L116
    """

    def __init__(self, dimension, dk, dv, head_number, scaling_factor=None, dropout=0):
        super(MultiHeadAttention, self).__init__()
        self.dk = dk
        self.dv = dv
        self.head_number = head_number
        self.q_linear = torch.nn.Linear(dimension, head_number * dk)
        self.k_linear = torch.nn.Linear(dimension, head_number * dk)
        self.v_linear = torch.nn.Linear(dimension, head_number * dv)
        # Scores are divided by scaling_factor, sqrt(dk) by default
        self.scaling_factor = math.sqrt(dk) if scaling_factor is None else scaling_factor
        self.dropout = torch.nn.Dropout(p=dropout)

    def forward(self, q, k, v, key_mask=None):
        """:param key_mask: optional boolean mask (batch, key_len), True for real tokens."""
        def _reshape_permute(x, d, head_number):
            x = x.view(x.size(0), x.size(1), head_number, d)
            return x.permute(0, 2, 1, 3)

        q_trans = _reshape_permute(self.q_linear(q), self.dk, self.head_number)
        k_trans = _reshape_permute(self.k_linear(k), self.dk, self.head_number)
        v_trans = _reshape_permute(self.v_linear(v), self.dv, self.head_number)

        e = q_trans.matmul(k_trans.permute(0, 1, 3, 2)) / self.scaling_factor
        attention_weight = _attention_weights(e, None if key_mask is None else key_mask.unsqueeze(1))
        output = attention_weight.matmul(v_trans).permute(0, 2, 1, 3)
        output = output.reshape(
            output.size(0), output.size(1), output.size(2) * output.size(3)
        )
        return self.dropout(output)


class RotaryEmbedding(nn.Module):
    """
    Title    : RoFormer: Enhanced Transformer with Rotary Position Embedding - 2021
    Authors  : Jianlin Su, Yu Lu, Shengfeng Pan, Ahmed Murtadha, Bo Wen, Yunfeng Liu
    Papers   : https://arxiv.org/abs/2104.09864
    Note     : Half-split (NeoX/HuggingFace) pairing: dimension i is rotated with dimension i + dim / 2, the
               convention of the ModernBERT and NeoBERT implementations. The full head dimension is rotated.
    """

    def __init__(self, dim: int, theta: float = 10000.0):
        """
        :param dim: head dimension to rotate, must be even.
        :param theta: base of the geometric frequency progression; ModernBERT uses 10000 for its local
            attention layers and 160000 for the global ones.
        """
        super(RotaryEmbedding, self).__init__()
        if dim % 2:
            raise ValueError(f"RoPE dimension must be even, got {dim}")
        self.dim = dim
        self.theta = theta
        inv_freq = 1.0 / theta ** (torch.arange(0, dim, 2).float() / dim)
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    @staticmethod
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        half = x.shape[-1] // 2
        return torch.cat([-x[..., half:], x[..., :half]], dim=-1)

    def forward(self, q: torch.Tensor, k: torch.Tensor, position_ids: torch.Tensor | None = None):
        """
        :param q, k: tensors of shape (..., seq_len, dim) sharing their leading dimensions.
        :param position_ids: positions of shape (batch, seq_len) or (seq_len,), counting real tokens only
            when padding is present; arange(seq_len) if None.
        :returns: (q, k) rotated by their positions, norms preserved, position 0 unchanged.
        """
        if position_ids is None:
            position_ids = torch.arange(q.size(-2), device=q.device)
        freqs = position_ids.to(self.inv_freq.dtype).unsqueeze(-1) * self.inv_freq
        emb = torch.cat([freqs, freqs], dim=-1)
        cos, sin = emb.cos().to(q.dtype), emb.sin().to(q.dtype)
        # (seq_len, dim) broadcasts over the leading dimensions, (batch, seq_len, dim) needs a head axis
        if cos.dim() == q.dim() - 1:
            cos, sin = cos.unsqueeze(-3), sin.unsqueeze(-3)
        return q * cos + self._rotate_half(q) * sin, k * cos + self._rotate_half(k) * sin


class ModernMultiHeadAttention(nn.Module):
    """
    Titles   : Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder - 2024 (ModernBERT)
               NeoBERT: A Next-Generation BERT - 2025
    Papers   : https://arxiv.org/abs/2412.13663
               https://arxiv.org/abs/2502.19587
    Note     : The modern encoder attention both papers share: bias-free projections by default, RoPE on the
               queries and keys, and scaled dot-product attention. With local_window set, a token attends to
               the tokens within that distance on either side (ModernBERT's sliding window), otherwise to
               every real token. Separate from MultiHeadAttention above, whose interface is kept for its
               existing tests and callers.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        dropout: float = 0.0,
        bias: bool = False,
        local_window: int | None = None,
        rope_theta: float = 10000.0,
    ):
        """
        :param local_window: max distance attended on either side, None for global attention.
        :param rope_theta: RoPE base of this layer, see RotaryEmbedding.
        """
        super(ModernMultiHeadAttention, self).__init__()
        if d_model % num_heads:
            raise ValueError(f"d_model {d_model} must be divisible by num_heads {num_heads}")
        if local_window is not None and local_window < 0:
            raise ValueError(f"local_window must be >= 0, got {local_window}")
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.local_window = local_window
        self.q_proj = nn.Linear(d_model, d_model, bias=bias)
        self.k_proj = nn.Linear(d_model, d_model, bias=bias)
        self.v_proj = nn.Linear(d_model, d_model, bias=bias)
        self.out_proj = nn.Linear(d_model, d_model, bias=bias)
        self.rotary = RotaryEmbedding(self.head_dim, rope_theta)
        self.dropout = nn.Dropout(p=dropout)

    def _attention_mask(self, mask: torch.Tensor | None, seq_len: int, device, dtype):
        """
        Additive SDPA mask of 0 where attention is allowed and the smallest finite value where it is not:
        padding keys always excluded, and with a local window only keys within local_window of the query.
        None when every key is allowed. Broadcastable over heads.
        """
        if mask is None and self.local_window is None:
            return None
        allowed = None
        if self.local_window is not None:
            position = torch.arange(seq_len, device=device)
            allowed = (position.unsqueeze(1) - position.unsqueeze(0)).abs() <= self.local_window
            allowed = allowed.view(1, 1, seq_len, seq_len)
        if mask is not None:
            key_allowed = mask.view(mask.size(0), 1, 1, mask.size(1))
            allowed = key_allowed if allowed is None else allowed & key_allowed
        return torch.zeros((), device=device, dtype=dtype).masked_fill(~allowed, torch.finfo(dtype).min)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None):
        """
        :param x: inputs of shape (batch, seq_len, d_model), self-attention only.
        :param mask: boolean mask of shape (batch, seq_len), True for real tokens. Padding positions are
            excluded as keys and get real-token RoPE positions from the mask cumsum, so pre and post
            padding give the same outputs at the real tokens.
        :returns: outputs of shape (batch, seq_len, d_model).
        """
        batch, seq_len, _ = x.shape

        def split_heads(t):
            return t.view(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        q, k, v = split_heads(self.q_proj(x)), split_heads(self.k_proj(x)), split_heads(self.v_proj(x))
        # Real tokens are numbered from 0 whatever the padding side, padding positions get position 0
        position_ids = (mask.cumsum(dim=1) - 1).clamp(min=0) if mask is not None else None
        q, k = self.rotary(q, k, position_ids)
        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=self._attention_mask(mask, seq_len, x.device, q.dtype),
            dropout_p=self.dropout.p if self.training else 0.0,
        )
        return self.out_proj(out.transpose(1, 2).contiguous().view(batch, seq_len, self.d_model))


class GatedFFN(nn.Module):
    """
    Gated feed forward layer, W_2 (act(W_1 x) * W_3 x) without biases, base of SwiGLU and GeGLU.
    """

    def __init__(self, d_model: int, hidden_size: int | None = None, activation=F.silu):
        """
        :param hidden_size: width of the gated layer, 8 / 3 of d_model rounded up to a multiple of 8 if None,
            which keeps the parameter count of a 4 * d_model two layer feed forward.
        :param activation: gate activation function.
        """
        super(GatedFFN, self).__init__()
        if hidden_size is None:
            hidden_size = 8 * math.ceil(8 * d_model / 3 / 8)
        self.hidden_size = hidden_size
        self.activation = activation
        # W_1 and W_3 in one projection
        self.linear_in = nn.Linear(d_model, 2 * hidden_size, bias=False)
        self.linear_out = nn.Linear(hidden_size, d_model, bias=False)

    def forward(self, x):
        gate, value = self.linear_in(x).chunk(2, dim=-1)
        return self.linear_out(self.activation(gate) * value)


class SwiGLU(GatedFFN):
    """
    Title    : GLU Variants Improve Transformer - 2020
    Authors  : Noam Shazeer
    Papers   : https://arxiv.org/abs/2002.05202

    Gated feed forward layer, W_2 (silu(W_1 x) * W_3 x), without biases.
    """

    def __init__(self, d_model: int, hidden_size: int | None = None):
        super(SwiGLU, self).__init__(d_model, hidden_size, F.silu)


class GeGLU(GatedFFN):
    """
    Titles   : GLU Variants Improve Transformer - 2020
               Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder - 2024 (ModernBERT)
    Authors  : Noam Shazeer
    Papers   : https://arxiv.org/abs/2002.05202
               https://arxiv.org/abs/2412.13663
    Note     : The ModernBERT feed-forward flavour of SwiGLU above, with a GELU gate instead of SiLU.
    """

    def __init__(self, d_model: int, hidden_size: int | None = None):
        super(GeGLU, self).__init__(d_model, hidden_size, F.gelu)
