import torch

from nlplay.models.pytorch.classifiers.pair_encoder import BiEncoder, CrossEncoder


def test_cross_encoder_joins_sentences_with_one_separator_and_compacts_padding():
    model = CrossEncoder(3, 10, 8, d_model=8, num_layers=1, num_heads=2).eval()
    premise = torch.tensor([[2, 0, 0], [3, 4, 5]])
    hypothesis = torch.tensor([[6, 7], [0, 0]])
    joined = torch.tensor([[2, 10, 6, 7], [3, 4, 5, 10]])

    with torch.inference_mode():
        torch.testing.assert_close(model(premise, hypothesis), model.linear(model.encode(joined)))


def test_bi_encoder_cached_sentence_embeddings_produce_the_same_scores():
    model = BiEncoder(3, 10, 8, d_model=8, num_layers=1, num_heads=2).eval()
    premise = torch.tensor([[2, 3], [2, 3]])
    hypothesis = torch.tensor([[4, 0], [0, 0]])

    with torch.inference_mode():
        cached_premise = model.encode(premise[:1]).expand(2, -1)
        cached_hypotheses = model.encode(hypothesis)
        torch.testing.assert_close(model(premise, hypothesis),
                                   model.classify_embeddings(cached_premise, cached_hypotheses))
