import pytest
import torch

from nlplay.models.pytorch.classifiers.pair_encoder import BiEncoder, CrossEncoder
from nlplay.models.pytorch.utils import padding_mask


def test_cross_encoder_joins_sentences_with_one_separator_and_compacts_padding():
    model = CrossEncoder(3, 10, 8, d_model=8, num_layers=1, num_heads=2).eval()
    premise = torch.tensor([[2, 0, 0], [3, 4, 5]])
    hypothesis = torch.tensor([[6, 7], [0, 0]])
    joined = torch.tensor([[2, 10, 6, 7], [3, 4, 5, 10]])

    with torch.inference_mode():
        torch.testing.assert_close(model(premise, hypothesis), model.linear(model.encode(joined)))


def test_cross_encoder_resolves_a_negative_padding_idx_against_the_vocabulary():
    # padding_idx=-1 is row 4 of the 5-token vocabulary, the separator row 5 stays a real token
    model = CrossEncoder(3, 5, 8, d_model=8, num_layers=1, num_heads=2, padding_idx=-1).eval()
    assert model.embedding.padding_idx == 4
    assert model.separator_idx == 5
    premise = torch.tensor([[1, 4, 4]])
    hypothesis = torch.tensor([[2, 3]])
    joined = torch.tensor([[1, 5, 2, 3]])
    assert padding_mask(joined, model.embedding.padding_idx).all()
    with torch.inference_mode():
        torch.testing.assert_close(model(premise, hypothesis), model.linear(model.encode(joined)))
    # None and valid nonnegative indices are preserved, the separator id is rejected
    assert CrossEncoder(3, 5, 8, d_model=8, num_layers=1, num_heads=2,
                        padding_idx=None).embedding.padding_idx is None
    assert CrossEncoder(3, 5, 8, d_model=8, num_layers=1, num_heads=2,
                        padding_idx=0).embedding.padding_idx == 0
    with pytest.raises(ValueError, match="separator"):
        CrossEncoder(3, 5, 8, d_model=8, num_layers=1, num_heads=2, padding_idx=5)
    with pytest.raises(ValueError, match="separator"):
        CrossEncoder(3, 5, 8, d_model=8, num_layers=1, num_heads=2, padding_idx=-6)


def test_bi_encoder_cached_sentence_embeddings_produce_the_same_scores():
    model = BiEncoder(3, 10, 8, d_model=8, num_layers=1, num_heads=2).eval()
    premise = torch.tensor([[2, 3], [2, 3]])
    hypothesis = torch.tensor([[4, 0], [0, 0]])

    with torch.inference_mode():
        cached_premise = model.encode(premise[:1]).expand(2, -1)
        cached_hypotheses = model.encode(hypothesis)
        torch.testing.assert_close(model(premise, hypothesis),
                                   model.classify_embeddings(cached_premise, cached_hypotheses))
