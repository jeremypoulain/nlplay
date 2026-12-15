"""
Title    : Convolutional Neural Networks for Sentence Classification - 2014
Authors  : Yoon Kim
Papers   : https://arxiv.org/abs/1408.5882
Source   : https://github.com/galsang/CNN-sentence-classification-pytorch
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import init
from nlplay.models.pytorch.utils import compact_padding, masked_max, reset_padding_embedding


class TextCNN(nn.Module):
    def __init__(
        self,
        vocabulary_size,
        num_classes,
        model_type="rand",
        max_sent_len=400,
        embedding_dim=300,
        filters=None,
        kernel_sizes=None,
        dropout_prob=0.5,
        pretrained_vec=None,
        pad_index=0,
    ):

        super(TextCNN, self).__init__()
        if filters is None:
            filters = [2, 3, 4]
        if kernel_sizes is None:
            kernel_sizes = [50, 50, 50]

        if model_type not in {"rand", "static", "non-static", "multichannel"}:
            raise ValueError(f"Unknown model_type: {model_type}")
        if model_type != "rand" and pretrained_vec is None:
            raise ValueError(f"pretrained_vec is required for model_type={model_type!r}")
        self.model_type = model_type
        self.max_sent_len = max_sent_len
        self.embedding_dim = embedding_dim
        self.vocabulary_size = vocabulary_size
        self.num_classes = num_classes
        self.filters = filters
        self.kernel_sizes = kernel_sizes
        self.dropout_prob = dropout_prob
        self.in_channel = 1

        if len(self.filters) != len(self.kernel_sizes):
            raise ValueError("filters and kernel_sizes must have the same length")

        self.embedding = nn.Embedding(
            self.vocabulary_size, self.embedding_dim, padding_idx=pad_index
        )

        if self.model_type == "rand":
            init.xavier_uniform_(self.embedding.weight)
        if (
            self.model_type == "static"
            or self.model_type == "non-static"
            or self.model_type == "multichannel"
        ):
            weights = torch.as_tensor(pretrained_vec, dtype=self.embedding.weight.dtype)
            if weights.shape != self.embedding.weight.shape:
                raise ValueError("pretrained_vec has an incompatible shape")
            self.embedding.weight.data.copy_(weights)
            if self.model_type == "static":
                self.embedding.weight.requires_grad = False
            elif self.model_type == "multichannel":
                self.embedding2 = nn.Embedding(
                    self.vocabulary_size, self.embedding_dim, padding_idx=pad_index
                )
                self.embedding2.weight.data.copy_(weights)
                self.embedding2.weight.requires_grad = False
                self.in_channel = 2

        reset_padding_embedding(self.embedding)
        if self.model_type == "multichannel":
            reset_padding_embedding(self.embedding2)

        for i in range(len(self.filters)):
            conv = nn.Conv1d(
                self.in_channel,
                self.kernel_sizes[i],
                self.embedding_dim * self.filters[i],
                stride=self.embedding_dim,
            )
            setattr(self, f"conv_{i}", conv)

        self.fc = nn.Linear(sum(self.kernel_sizes), self.num_classes)

    def get_conv(self, i):
        return getattr(self, f"conv_{i}")

    def forward(self, x):
        if x.ndim != 2:
            raise ValueError("expected token ids of shape [batch, length]")
        x, mask = compact_padding(x, self.embedding.padding_idx)
        width = max(x.size(1), max(self.filters))
        emb = F.pad(self.embedding(x), (0, 0, 0, width - x.size(1)))
        mask = F.pad(mask, (0, width - x.size(1)), value=False)
        emb = emb.masked_fill(~mask.unsqueeze(2), 0).flatten(1).unsqueeze(1)
        if self.model_type == "multichannel":
            emb2 = F.pad(self.embedding2(x), (0, 0, 0, width - x.size(1)))
            emb2 = emb2.masked_fill(~mask.unsqueeze(2), 0).flatten(1).unsqueeze(1)
            emb = torch.cat((emb, emb2), 1)

        lengths = mask.sum(dim=1, keepdim=True)
        conv_results = []
        for i, size in enumerate(self.filters):
            features = F.relu(self.get_conv(i)(emb)).transpose(1, 2)
            positions = torch.arange(features.size(1), device=x.device)
            # Short rows use one right-padded window per filter.
            valid = (lengths > 0) & (positions < (lengths - size + 1).clamp(min=1))
            conv_results.append(masked_max(features, valid))

        x = torch.cat(conv_results, 1)
        x = F.dropout(x, p=self.dropout_prob, training=self.training)

        out = self.fc(x)


        return out
