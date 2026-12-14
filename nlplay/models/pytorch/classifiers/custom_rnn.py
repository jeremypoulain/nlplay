import torch
import torch.nn.functional as F
import torch.nn as nn
from torch.nn import init
from nlplay.models.pytorch.utils import copy_pretrained_vectors, masked_max, masked_mean, padding_mask, reset_padding_embedding, run_packed_rnn


class CustomRNN(nn.Module):
    def __init__(
        self,
        num_classes: int,
        vocabulary_size: int,
        embedding_size: int = 300,
        spatial_dropout: float = 0.1,
        rnn_type: str = "lstm",
        rnn_hidden_size: int = 128,
        rnn_num_layers: int = 2,
        rnn_bidirectional: bool = False,
        dropout:float = 0.15,
        pretrained_vec=None,
        update_embedding: bool = True,
        padding_idx: int = 0,
    ):

        super().__init__()

        self.rnn_type = rnn_type.lower()
        self.rnn_encoder = None
        self.spatial_dropout = spatial_dropout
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

        if self.rnn_type == "lstm":
            self.rnn_encoder = nn.LSTM(
                input_size=embedding_size,
                hidden_size=rnn_hidden_size,
                num_layers=rnn_num_layers,
                batch_first=True,
                bidirectional=rnn_bidirectional,
            )

        elif self.rnn_type == "gru":
            self.rnn_encoder = nn.GRU(
                input_size=embedding_size,
                hidden_size=rnn_hidden_size,
                num_layers=rnn_num_layers,
                batch_first=True,
                bidirectional=rnn_bidirectional,
            )
        else:
            raise NotImplementedError

        if rnn_bidirectional:
            h_size = rnn_hidden_size * 4
        else:
            h_size = rnn_hidden_size * 2

        self.fc1 = nn.Linear(h_size, num_classes)

    def forward(self, x):

        mask = padding_mask(x, self.embedding.padding_idx)
        x = self.embedding(x)

        # Apply SpatialDropout
        x = x.permute(0, 2, 1)  # reshape to [batch, channels, time]
        x = F.dropout2d(
            x, self.spatial_dropout, training=self.training
        )
        x = x.permute(0, 2, 1)  # back to [batch, time, channels]

        # Packed sequences, padding never enters the recurrence, outputs are aligned to the front
        x, _, mask = run_packed_rnn(self.rnn_encoder, x, mask)

        # apply average and max pooling on rnn output, padding positions excluded
        avg_pool = masked_mean(x, mask)
        max_pool = masked_max(x, mask)

        # concatenate average and max pooling
        feats = torch.cat((avg_pool, max_pool), 1)
        feats = F.dropout(feats, self.dropout, training=self.training)

        # pass through the output layer and return the output
        out = self.fc1(feats)


        return out
