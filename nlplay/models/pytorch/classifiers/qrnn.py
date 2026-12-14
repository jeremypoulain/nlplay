"""
Title    : Quasi-Recurrent Neural Networks - 2016
Authors  : James Bradbury, Stephen Merity, Caiming Xiong, Richard Socher
Papers   : https://arxiv.org/pdf/1611.01576
Source   : https://github.com/dreamgonfly/deep-text-classification-pytorch
"""
import torch
from torch import nn
from torch.nn import functional as F
from nlplay.models.pytorch.layers.scan import SCAN_METHODS, masked_affine_scan
from nlplay.models.pytorch.utils import compact_padding, copy_pretrained_vectors, last_token_state, reset_padding_embedding


class QRNNLayer(nn.Module):
    # Gates computed by the convolution for each pooling mode, z is the candidate
    POOLING_GATES = {"f": 2, "fo": 3, "ifo": 4}

    def __init__(
        self, input_size, hidden_size, kernel_size=2, pooling="fo", zoneout=0.5, scan="log"
    ):
        super(QRNNLayer, self).__init__()
        if pooling not in self.POOLING_GATES:
            raise ValueError(f"pooling must be 'f', 'fo' or 'ifo', got {pooling!r}")
        if scan not in SCAN_METHODS:
            raise ValueError(f"scan must be one of {SCAN_METHODS}, got {scan!r}")

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.kernel_size = kernel_size
        self.pooling = pooling
        self.zoneout = zoneout
        self.scan = scan

        # One convolution for all the gates the pooling uses, same init as separate convolutions
        self.conv = nn.Conv1d(
            in_channels=input_size,
            out_channels=hidden_size * self.POOLING_GATES[pooling],
            kernel_size=kernel_size,
        )
        self.tanh = nn.Tanh()
        self.sigmoid = nn.Sigmoid()

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # Checkpoints saved before the fusion hold one convolution per gate in z, f, o, i order
        if prefix + "conv_z.weight" in state_dict:
            gates = ["z", "f", "o", "i"][: self.POOLING_GATES[self.pooling]]
            for name in ("weight", "bias"):
                state_dict[prefix + "conv." + name] = torch.cat(
                    [state_dict[f"{prefix}conv_{g}.{name}"] for g in gates]
                )
            for g in "zfoi":
                for name in ("weight", "bias"):
                    state_dict.pop(f"{prefix}conv_{g}.{name}", None)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def forward(self, x, mask=None):
        """
        :param x: inputs of shape (batch, input_size, seq_len).
        :param mask: boolean mask of shape (batch, seq_len), True for real tokens. Masked positions are
            excluded from the convolution (compacted to the end) and the returned states are put back at
            their original positions; a padding position carries the state of the previous real token (zero
            before the first one).
        :returns: (h, c) of shape (batch, hidden_size, seq_len), c is None for f pooling.
        """
        if mask is not None and x.size(2) > 0:
            # Exclude padding from the convolution: a real token must see the previous real token, not
            # padding, whatever the padding side. States are put back at their original positions below.
            order = torch.argsort((~mask).long(), dim=1, stable=True)
            x = x.gather(2, order.unsqueeze(1).expand(-1, x.size(1), -1))
            # The k-th real token lands at compacted position k, so each original position reads the
            # state of the last real token at or before it (-1: none yet, a zero state)
            source = mask.long().cumsum(1) - 1
            mask = mask.gather(1, order)
        else:
            source = None
        # Causal padding so that the convolution at step t only sees steps <= t
        x_padded = F.pad(x, (self.kernel_size - 1, 0))

        gates = self.conv(x_padded).chunk(self.POOLING_GATES[self.pooling], dim=1)
        z = self.tanh(gates[0])
        f = self.sigmoid(gates[1])
        if self.zoneout > 0:
            # Zoneout F = 1 - dropout(1 - F) with an unscaled mask so that F stays in [0, 1],
            # the expected update is used at inference
            update = 1 - f
            if self.training:
                update = update * torch.bernoulli(torch.full_like(update, 1 - self.zoneout))
            else:
                update = update * (1 - self.zoneout)
            f = 1 - update

        # Every pooling is the scan c_t = f_t * c_{t-1} + b_t, followed by the output gate for fo and ifo
        z, f = z.transpose(1, 2), f.transpose(1, 2)
        if self.pooling == "ifo":
            b = self.sigmoid(gates[3]).transpose(1, 2) * z
        else:
            b = (1 - f) * z
        c = masked_affine_scan(f, b, mask, method=self.scan)
        if self.pooling == "f":
            return self._restore(c.transpose(1, 2), source), None
        h = self.sigmoid(gates[2]).transpose(1, 2) * c
        return self._restore(h.transpose(1, 2), source), self._restore(c.transpose(1, 2), source)

    @staticmethod
    def _restore(states, source):
        # (batch, hidden, seq_len) compacted states back at their original positions, see forward
        if source is None:
            return states
        index = source.clamp(min=0).unsqueeze(1).expand_as(states)
        return states.gather(2, index).masked_fill((source < 0).unsqueeze(1), 0.0)


class QRNN(nn.Module):
    """
    Stacked QRNN layers over token embeddings, dense connections between layers when dense, then the
    last real token into a linear head.

    Checkpoint migration: checkpoints saved before the fused gate convolutions hold one convolution
    per gate (the layer converter above folds them back), and their num_layers counted one extra
    layer that was never built (the old loop ran num_layers - 1 times, so QRNN(num_layers=3) holds
    two recurrent layers). Build the model with the old depth minus one, e.g.
    QRNN(..., num_layers=old_num_layers - 1) with the other saved settings, to load such a checkpoint
    strictly.
    """

    def __init__(
        self,
        num_classes: int,
        vocabulary_size: int,
        embedding_size: int,
        padding_idx: int = 0,
        drop_out: float = 0.3,
        pretrained_vec=None,
        dense=True,
        zoneout=0.5,
        pooling="fo",
        kernel_size=3,
        num_layers=3,
        hidden_size=300,
        scan="log",
    ):

        super(QRNN, self).__init__()

        self.embedding = nn.Embedding(
            vocabulary_size, embedding_size, padding_idx=padding_idx
        )
        if pretrained_vec is not None:
            copy_pretrained_vectors(self.embedding.weight, pretrained_vec)
        reset_padding_embedding(self.embedding)
        self.dropout = nn.Dropout(p=drop_out)
        self.dense = dense

        qrnn_layers = []
        input_size = embedding_size
        for _ in range(num_layers):
            qrnn_layers.append(
                QRNNLayer(input_size, hidden_size, kernel_size, pooling, zoneout, scan)
            )
            if self.dense:
                input_size += hidden_size
            else:
                input_size = hidden_size

        self.qrnn_layers = nn.ModuleList(qrnn_layers)
        self.linear = nn.Linear(in_features=input_size, out_features=num_classes)

    def forward(self, x):

        # Compact interior padding before the first convolution, so a real token sees the previous
        # real token as its left neighbour (ordinary pre/post padding is unchanged by this)
        x, mask = compact_padding(x, self.embedding.padding_idx)
        x = self.embedding(x).transpose(1, 2)  # batch_size, channels, timesteps
        for qrnn_layer in self.qrnn_layers:
            residual = x
            h, c = qrnn_layer(x, mask)
            x = self.dropout(h)
            if self.dense:
                x = torch.cat([x, residual], dim=1)

        # The convolution is causal and the scan skips the (now trailing) padding, so the last real
        # token never sees padding.
        last_timestep = last_token_state(x.transpose(1, 2), mask)
        out = self.linear(last_timestep)

        return out
