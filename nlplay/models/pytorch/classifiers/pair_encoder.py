"""ModernEncoder classifiers for ordered sentence pairs."""

import torch
from torch import nn

from nlplay.models.pytorch.classifiers.modern_encoder import ModernEncoderClassifier
from nlplay.models.pytorch.utils import copy_pretrained_vectors, compact_padding, reset_padding_embedding


class CrossEncoder(ModernEncoderClassifier):
    """Jointly encode premise, separator, and hypothesis in one sequence."""

    def __init__(self, num_classes, vocabulary_size, embedding_size, *, pretrained_vec=None, **encoder_kwargs):
        # Reserve one id after the tokenizer vocabulary, including its padding id.
        super().__init__(num_classes, vocabulary_size + 1, embedding_size, **encoder_kwargs)
        self.separator_idx = vocabulary_size
        if pretrained_vec is not None:
            with torch.no_grad():
                copy_pretrained_vectors(self.embedding.weight[:vocabulary_size], pretrained_vec)
                reset_padding_embedding(self.embedding)

    def forward(self, premise, hypothesis):
        separator = premise.new_full((premise.size(0), 1), self.separator_idx)
        joined = torch.cat([premise, separator, hypothesis], dim=1)
        # Keep RoPE positions contiguous regardless of the padding of either input.
        joined, _ = compact_padding(joined, self.embedding.padding_idx)
        return super().forward(joined)


class BiEncoder(ModernEncoderClassifier):
    """Encode each sentence independently with shared weights and classify their pair."""

    def __init__(self, num_classes, vocabulary_size, embedding_size, **encoder_kwargs):
        super().__init__(num_classes, vocabulary_size, embedding_size, **encoder_kwargs)
        self.linear = nn.Linear(4 * self.linear.in_features, num_classes)

    def classify_embeddings(self, premise, hypothesis):
        """Score previously encoded pairs, e.g. after caching sentence embeddings in eval mode."""
        features = torch.cat([premise, hypothesis, (premise - hypothesis).abs(), premise * hypothesis], dim=1)
        return self.linear(features)

    def forward(self, premise, hypothesis):
        return self.classify_embeddings(self.encode(premise), self.encode(hypothesis))
