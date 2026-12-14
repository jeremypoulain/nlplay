"""
Title    : Deep Pyramid Convolutional Neural Networks for Text Categorization - 2017
Authors  : Rie Johnson, Tong Zhang
Papers   : https://ai.tencent.com/ailab/media/publications/ACL3-Brady.pdf
Source   : https://github.com/Tencent/NeuralNLP-NeuralClassifier/blob/master/model/classification/dpcnn.py
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from nlplay.models.pytorch.utils import copy_pretrained_vectors, compact_padding, masked_max, reset_padding_embedding


class DPCNN(nn.Module):
    def __init__(
        self,
        vocabulary_size: int,
        num_classes: int,
        embedding_size: int = 300,
        num_blocks: int = 2,
        pooling_stride: int = 2,
        num_kernels: int = 16,
        kernel_size: int = 3,
        dropout: float = 0.2,
        pretrained_vec=None,
        update_embedding: bool = True,
        pad_index: int = 0,
    ):
        super(DPCNN, self).__init__()

        self.num_classes = num_classes
        self.vocabulary_size = vocabulary_size
        self.embedding_size = embedding_size
        self.pretrained_vec = pretrained_vec
        self.update_embedding = update_embedding

        self.embedding = nn.Embedding(
            self.vocabulary_size, self.embedding_size, padding_idx=pad_index
        )
        if pretrained_vec is not None:
            copy_pretrained_vectors(self.embedding.weight, self.pretrained_vec)
        reset_padding_embedding(self.embedding)
        self.embedding.weight.requires_grad = self.update_embedding

        self.num_kernels = num_kernels
        self.pooling_stride = pooling_stride
        self.kernel_size = kernel_size

        self.radius = int(self.kernel_size / 2)
        if self.kernel_size % 2 != 1:
            raise ValueError("DPCNN kernel size should be odd")

        self.convert_conv = torch.nn.Sequential(
            torch.nn.Conv1d(
                self.embedding_size,
                self.num_kernels,
                self.kernel_size,
                padding=self.radius,
            )
        )

        self.convs = torch.nn.ModuleList(
            [
                torch.nn.Sequential(
                    torch.nn.ReLU(),
                    torch.nn.Conv1d(
                        self.num_kernels,
                        self.num_kernels,
                        self.kernel_size,
                        padding=self.radius,
                    ),
                    torch.nn.ReLU(),
                    torch.nn.Conv1d(
                        self.num_kernels,
                        self.num_kernels,
                        self.kernel_size,
                        padding=self.radius,
                    ),
                )
                for i in range(num_blocks + 1)
            ]
        )
        self.dropout = nn.Dropout(p=dropout)
        self.fc1 = torch.nn.Linear(self.num_kernels, self.num_classes)

    def forward(self, x):
        x, mask = compact_padding(x, self.embedding.padding_idx)
        embedding = self.embedding(x).transpose(1, 2)
        mask = mask.unsqueeze(1)
        if x.size(1) == 0:
            embedding = F.pad(embedding, (0, 1))
            mask = F.pad(mask, (0, 1), value=False)
        embedding = embedding.masked_fill(~mask, 0)

        conv_features = self.convert_conv(embedding).masked_fill(~mask, 0)
        for i, block in enumerate(self.convs):
            if i:
                # Anchor windows at the first token and include the final
                # partial window regardless of the batch's padded width.
                right = (0, self.kernel_size - 1)
                conv_features = F.max_pool1d(
                    F.pad(conv_features.masked_fill(~mask, float("-inf")), right, value=float("-inf")),
                    self.kernel_size, self.pooling_stride,
                )
                mask = mask[:, :, ::self.pooling_stride]
                conv_features = conv_features.masked_fill(~mask, 0)
            residual = conv_features
            for layer in block:
                conv_features = layer(conv_features).masked_fill(~mask, 0)
            conv_features = residual + conv_features

        doc_embedding = masked_max(conv_features.transpose(1, 2), mask.squeeze(1))

        out = self.fc1(self.dropout(doc_embedding))

        return out
