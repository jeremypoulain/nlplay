import numpy as np
import pytest
import torch

from nlplay.models.pytorch.sentence_embeddings import SIFEmbedding, USIFEmbedding


def test_sif_and_usif_reject_degenerate_inputs():
    vectors = np.random.randn(6, 4)
    with pytest.raises(ValueError):
        SIFEmbedding(vectors, np.zeros(6))
    with pytest.raises(ValueError):
        USIFEmbedding(vectors, np.zeros(6))
    with pytest.raises(ValueError):
        SIFEmbedding(vectors, np.arange(6) + 1.0).fit_components([])
    with pytest.raises(ValueError):
        SIFEmbedding(vectors, np.arange(6) + 1.0).fit_components(torch.zeros(3, 4, dtype=torch.long))
    # Nothing to remove, an empty corpus is fine
    assert SIFEmbedding(vectors, np.arange(6) + 1.0).fit_components([], n_components=0).components.shape == (0, 4)
