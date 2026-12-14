"""
Title    : Enhanced LSTM for Natural Language Inference - 2016
Authors  : Qian Chen, Xiaodan Zhu, Zhenhua Ling, Si Wei, Hui Jiang, Diana Inkpen
Papers   : https://arxiv.org/abs/1609.06038
Note     : ESIM, the sequential half of the paper (the syntactic tree-LSTM half, HIM, is not implemented).
           One embedding table and one encoding BiLSTM are shared by the premise and the hypothesis, the
           alignment is the paper's plain dot product (eq. 11) with the padding of the other sentence masked
           out, and the local inference enhancement [a; ã; a - ã; a ⊙ ã] is mapped by the paper's one layer
           feed-forward F (width composition_hidden_size, ReLU) before the shared composition BiLSTM. The
           final MLP has one tanh hidden layer, as in the paper; its width defaults to the composition
           hidden size. The packed BiLSTMs never see padding, so pre/post padding of either sentence and
           completely empty sentences are handled.
"""
import torch
import torch.nn.functional as F
from torch import nn

from nlplay.models.pytorch.utils import (
    copy_pretrained_vectors,
    masked_max, masked_mean, padding_mask, reset_padding_embedding, run_packed_rnn,
)


def _masked_softmax(scores: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """
    Softmax over the last dimension with the positions outside mask (batch, seq_len) excluded.
    A fully masked row gives zeros instead of the uniform weights softmax of equal minima would.
    """
    mask = mask.unsqueeze(1)
    scores = scores.masked_fill(~mask, float("-inf"))
    scores = scores.masked_fill(~mask.any(dim=-1, keepdim=True), 0.0)
    return F.softmax(scores, dim=-1).masked_fill(~mask, 0.0)


class ESIM(nn.Module):
    """
    Enhanced Sequential Inference Model for sentence pair classification, e.g. SNLI entailment.

    forward(premise, hypothesis) takes token ids of shapes (batch, premise_len) and (batch, hypothesis_len),
    or a single tensor of shape (batch, 2, seq_len) holding the two sentences side by side when they share a
    padded width, as a batched pair dataset may produce.
    """

    def __init__(
        self,
        num_classes: int,
        vocabulary_size: int,
        embedding_size: int = 300,
        hidden_size: int = 300,
        composition_hidden_size: int | None = None,
        classifier_hidden_size: int | None = None,
        dropout: float = 0.5,
        padding_idx: int | None = 0,
        pretrained_vec=None,
        update_embedding: bool = True,
    ):
        """
        :param hidden_size: BiLSTM hidden size per direction, for both the encoding and (by default) the
            composition BiLSTM, 300 in the paper.
        :param composition_hidden_size: width of the local inference projection F and of the composition
            BiLSTM per direction, hidden_size if None.
        :param classifier_hidden_size: width of the final MLP hidden layer, composition_hidden_size if None.
        :param dropout: the paper's 0.5, applied to the embeddings, the local inference projection and the
            pooled vector.
        """
        super(ESIM, self).__init__()
        composition_hidden_size = composition_hidden_size or hidden_size
        classifier_hidden_size = classifier_hidden_size or composition_hidden_size

        self.hidden_size = hidden_size
        self.composition_hidden_size = composition_hidden_size
        self.dropout = nn.Dropout(p=dropout)

        self.embedding = nn.Embedding(vocabulary_size, embedding_size, padding_idx=padding_idx)
        if pretrained_vec is not None:
            copy_pretrained_vectors(self.embedding.weight, pretrained_vec)
        reset_padding_embedding(self.embedding)
        self.embedding.weight.requires_grad = update_embedding

        # Shared by the premise and the hypothesis
        self.encoding_lstm = nn.LSTM(embedding_size, hidden_size, num_layers=1,
                                     bidirectional=True, batch_first=True)
        # The enhancement concatenates 4 encoded states of 2 * hidden_size
        self.local_projection = nn.Linear(4 * 2 * hidden_size, composition_hidden_size)
        self.composition_lstm = nn.LSTM(composition_hidden_size, composition_hidden_size, num_layers=1,
                                        bidirectional=True, batch_first=True)

        # average and max pooled composition states of both sentences
        self.fc1 = nn.Linear(4 * 2 * composition_hidden_size, classifier_hidden_size)
        self.fc_out = nn.Linear(classifier_hidden_size, num_classes)

    def _encode(self, x):
        """
        :returns: (states aligned to the front, mask of the aligned states), padding never enters the BiLSTM.
        """
        mask = padding_mask(x, self.embedding.padding_idx)
        if x.size(1) == 0:
            # Packing needs a timestep even when the entire sentence side is empty.
            x = F.pad(x, (0, 1), value=self.embedding.padding_idx or 0)
            mask = F.pad(mask, (0, 1), value=False)
        states, _, mask = run_packed_rnn(self.encoding_lstm, self.dropout(self.embedding(x)), mask)
        return states, mask

    @staticmethod
    def _enhance(states: torch.Tensor, attended: torch.Tensor) -> torch.Tensor:
        """[a; ã; a - ã; a ⊙ ã] along the feature dimension."""
        return torch.cat([states, attended, states - attended, states * attended], dim=2)

    def _compose(self, enhanced: torch.Tensor, mask: torch.Tensor):
        projected = self.dropout(F.relu(self.local_projection(enhanced)))
        states, _, mask = run_packed_rnn(self.composition_lstm, projected, mask)
        return states, mask

    def forward(self, premise, hypothesis=None):
        """
        :param premise: token ids of shape (batch, premise_len), or (batch, 2, seq_len) with hypothesis None.
        :param hypothesis: token ids of shape (batch, hypothesis_len).
        :returns: class logits of shape (batch, num_classes).
        """
        if hypothesis is None:
            if premise.dim() != 3 or premise.size(1) != 2:
                raise ValueError("ESIM takes a premise and a hypothesis, or one tensor of shape (batch, 2, seq_len)")
            premise, hypothesis = premise[:, 0], premise[:, 1]
        if premise.dim() != 2 or hypothesis.dim() != 2:
            raise ValueError("ESIM expects premise and hypothesis tensors of shape (batch, seq_len)")
        if premise.size(0) != hypothesis.size(0):
            raise ValueError("ESIM expects premise and hypothesis to have the same batch size")

        a, a_mask = self._encode(premise)
        b, b_mask = self._encode(hypothesis)

        # Dot product alignment in both directions, the padding of the attended sentence masked out
        scores = a @ b.transpose(1, 2)
        attended_a = _masked_softmax(scores, b_mask) @ b
        attended_b = _masked_softmax(scores.transpose(1, 2), a_mask) @ a

        v_a, a_mask = self._compose(self._enhance(a, attended_a), a_mask)
        v_b, b_mask = self._compose(self._enhance(b, attended_b), b_mask)

        pooled = torch.cat([
            masked_mean(v_a, a_mask), masked_max(v_a, a_mask),
            masked_mean(v_b, b_mask), masked_max(v_b, b_mask),
        ], dim=1)
        return self.fc_out(self.dropout(torch.tanh(self.fc1(self.dropout(pooled)))))
