"""
Title    : Simple Recurrent Units for Highly Parallelizable Recurrence - 2017
Authors  : Tao Lei, Yu Zhang, Sida I. Wang, Hui Dai, Yoav Artzi
Papers   : https://arxiv.org/pdf/1709.02755.pdf
Source   : https://github.com/asappresearch/sru
Devices  : CUDA runs a compiled kernel (built on first use, needs nvcc and ninja, see README.md here; without them
           a much slower pure-PyTorch loop runs on the GPU, with a warning logged once). On CPU,
           inference without gradients uses a compiled C++ kernel, but training (grad enabled) always runs the
           pure-Python loop over the time steps, far slower: train SRU models on a GPU.
"""
import torch.nn as nn
from torch.nn import init
from nlplay.models.pytorch.utils import copy_pretrained_vectors, last_token_state, padding_mask, reset_padding_embedding
from nlplay.models.pytorch.classifiers.sru.sru_functional import SRU


class SRUClassifier(nn.Module):
    def __init__(
            self,
            num_classes: int,
            vocabulary_size: int,
            embedding_size: int,
            hidden_size: int = 128,
            num_layers: int = 2,
            padding_idx: int = 0,
            dropout: float = 0.2,
            pretrained_vec=None,
            update_embedding: bool = True,):

        super(SRUClassifier, self).__init__()
        self.drop = nn.Dropout(dropout)

        self.pretrained_vec = pretrained_vec
        self.embedding = nn.Embedding(
            num_embeddings=vocabulary_size,
            embedding_dim=embedding_size,
            padding_idx=padding_idx,
        )
        if self.pretrained_vec is not None:
            copy_pretrained_vectors(self.embedding.weight, self.pretrained_vec)
        else:
            init.xavier_uniform_(self.embedding.weight)
        reset_padding_embedding(self.embedding)
        self.embedding.weight.requires_grad = update_embedding

        self.encoder = SRU(
                embedding_size,
                hidden_size,
                num_layers,
                dropout=dropout,
            )
        self.fc1 = nn.Linear(hidden_size, num_classes)

    def forward(self, input):
        mask = padding_mask(input, self.embedding.padding_idx)
        emb = self.embedding(input)
        emb = self.drop(emb)

        # Apply SRU, which expects (seq_len, batch, embedding_size) inputs and True on padding positions,
        # where the state passes through unchanged
        output, hidden = self.encoder(emb.transpose(0, 1), mask_pad=(~mask).t().contiguous())
        # Take the output of the last real token, so that pre and post padding give the same result
        output = last_token_state(output.transpose(0, 1), mask)

        output = self.drop(output)
        output = self.fc1(output)
        return output
