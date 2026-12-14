"""
Title    : Recurrent Convolutional Neural Networks for Text Classification - 2015
Authors  : Siwei Lai, Liheng Xu, Kang Liu, Jun Zhao
Papers   : http://www.nlpr.ia.ac.cn/cip/~liukang/liukangPageFile/Recurrent%20Convolutional%20Neural%20Networks%20for%20Text%20Classification.pdf
Source   : https://github.com/jungwhank/rcnn-text-classification-pytorch (PyTorch implementation followed here)
Note     : like jungwhank's implementation, the bidirectional RNN outputs are concatenated with the
           embeddings unshifted (the paper shifts the left/right contexts by one step so each word is
           excluded from its own context, as roomylee's TensorFlow implementation does); padding is
           additionally excluded from the recurrence and the max-pooling via packed sequences.
"""

import torch
import torch.nn as nn
from torch.nn import init
from nlplay.models.pytorch.utils import (
    copy_pretrained_vectors,
    get_activation_module,
    masked_max,
    padding_mask,
    reset_padding_embedding,
    run_packed_rnn,
)


class TextRCNN(nn.Module):
    def __init__(
        self,
        num_classes: int,
        vocabulary_size: int,
        embedding_size: int = 300,
        hidden_size: int = 100,
        rnn_type: str = "lstm",
        rnn_num_layers: int = 2,
        rnn_bidirectional: bool = True,
        rnn_dropout: float = 0.2,
        activation_function: str = "tanh",
        drop_out: float = 0.4,
        padding_idx: int = 0,
        pretrained_vec=None,
        update_embedding: bool = True,
    ):
        super(TextRCNN, self).__init__()

        self.rnn_type = rnn_type.lower()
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

        if rnn_bidirectional:
            h_size = hidden_size * 2
        else:
            h_size = hidden_size

        if self.rnn_type == "lstm":
            self.rnn_encoder = nn.LSTM(
                input_size=embedding_size,
                hidden_size=hidden_size,
                num_layers=rnn_num_layers,
                batch_first=True,
                bidirectional=rnn_bidirectional,
                dropout=rnn_dropout,
            )

        elif self.rnn_type == "gru":
            self.rnn_encoder = nn.GRU(
                input_size=embedding_size,
                hidden_size=hidden_size,
                num_layers=rnn_num_layers,
                batch_first=True,
                bidirectional=rnn_bidirectional,
                dropout=rnn_dropout,
            )
        else:
            raise NotImplementedError

        self.fc1 = nn.Linear(h_size + embedding_size, h_size)
        self.activation = get_activation_module(activation_function.lower())
        self.fc2 = nn.Linear(h_size, num_classes)
        self.dropout = nn.Dropout(p=drop_out)

    def forward(self, x):

        embeddings = self.embedding(x)
        mask = padding_mask(x, self.embedding.padding_idx)

        # Packed sequences, padding never enters the recurrence, outputs are aligned to the front
        rnn_output, _, aligned_mask = run_packed_rnn(self.rnn_encoder, embeddings, mask)
        order = torch.argsort((~mask).to(torch.int8), dim=1, stable=True)
        embeddings = embeddings.gather(1, order.unsqueeze(2).expand_as(embeddings))

        output = torch.cat([rnn_output, embeddings], dim=2)
        output = self.activation(self.fc1(output))

        # max pooling over time, padding positions excluded
        output = masked_max(output, aligned_mask)
        output = self.dropout(output)
        output = self.fc2(output)


        return output
