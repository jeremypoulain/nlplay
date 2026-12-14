"""
Title    : Long Short Term Memory - 1997 (LSTM)
Authors  : Sepp Hochreiter, Jurgen Schmidhuber
Papers   : https://www.bioinf.jku.at/publications/older/2604.pdf

Title    : Neural architectures for named entity recognition - 2016 (BiLSTM)
Authors  : Guillaume Lample, Miguel Ballesteros, Sandeep Subramanian, Kazuya Kawakami, Chris Dyer
Papers   : https://arxiv.org/abs/1603.01360

Title    : Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation - 2014 (GRU)
Authors  : Kyunghyun Cho, Bart van Merrienboer, Caglar Gulcehre, Dzmitry Bahdanau, Fethi Bougares, Holger Schwenk,
           Yoshua Bengio
Papers   : https://arxiv.org/abs/1406.1078
"""
import torch
import torch.nn.functional as F
import torch.nn as nn
from torch.nn import init
from nlplay.models.pytorch.utils import copy_pretrained_vectors, padding_mask, reset_padding_embedding, run_packed_rnn


class RNN(nn.Module):
    def __init__(
        self,
        num_classes: int,
        vocabulary_size: int,
        rnn_type: str = "lstm",
        embedding_size: int = 128,
        hidden_size: int = 128,
        num_layers: int = 2,
        bidirectional: bool = False,
        dropout: float = 0.2,
        pretrained_vec=None,
        update_embedding: bool = True,
        padding_idx: int = 0,
    ):
        """
        Args:
            num_classes (int) : number of classes
            vocabulary_size (int): number of items in the vocabulary
            embedding_size (int): size of the embeddings
            hidden_size: (int) :
            num_layers: (int) :
            bidirectional: (bool) :
            dropout (float) : default 0.2; dropout rate applied between recurrent layers and to the final state
            pretrained_vec (nd.array): default None : numpy matrix containing pretrained word vectors
            update_embedding (boolean) : default True : train (True) or freeze (False) the embedding layer
            padding_idx (int): default 0; Embedding will not use this index
        """
        super().__init__()

        self.rnn_type = rnn_type.lower()
        self.rnn_encoder = None
        self.bidirectional = bidirectional
        self.dropout = dropout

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

        if bidirectional:
            h_size = hidden_size * 2
        else:
            h_size = hidden_size

        if self.rnn_type == "lstm":
            self.rnn_encoder = nn.LSTM(
                input_size=embedding_size,
                hidden_size=hidden_size,
                num_layers=num_layers,
                dropout=dropout if num_layers > 1 else 0.0,
                batch_first=True,
                bidirectional=bidirectional,
            )

        elif self.rnn_type == "gru":
            self.rnn_encoder = nn.GRU(
                input_size=embedding_size,
                hidden_size=hidden_size,
                num_layers=num_layers,
                dropout=dropout if num_layers > 1 else 0.0,
                batch_first=True,
                bidirectional=bidirectional,
            )
        else:
            raise ValueError(f"Unknown rnn_type: {self.rnn_type}")

        self.fc1 = nn.Linear(h_size, num_classes)

    def forward(self, x):
        embeddings = self.embedding(x)

        # Packed sequences, so that the final states are the ones of the last real tokens
        # If (h_0, c_0) is not provided, both h_0 and c_0 default to zero
        _, h_n, _ = run_packed_rnn(self.rnn_encoder, embeddings, padding_mask(x, self.embedding.padding_idx))

        # Take the output of last RNN hidden layer(s)
        if self.bidirectional:
            out = torch.cat((h_n[-2, :, :], h_n[-1, :, :]), dim=1)
        else:
            out = h_n[-1]

        # Apply dropout regularization
        if self.dropout > 0.0:
            out = F.dropout(out, p=self.dropout, training=self.training)

        out = self.fc1(out)

        return out
