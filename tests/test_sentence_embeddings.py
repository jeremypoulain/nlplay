import numpy as np
import pytest
import torch
from torch import nn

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


def _make_sif(vectors, counts):
    return SIFEmbedding(vectors, counts)


def _make_usif(vectors, counts):
    # n=1 keeps the uSIF threshold reachable on this tiny vocabulary
    return USIFEmbedding(vectors, counts, m=1, n=1)


@pytest.mark.parametrize("make", [_make_sif, _make_usif])
def test_fitted_components_load_into_a_fresh_instance(make):
    vectors = np.arange(24, dtype=np.float64).reshape(6, 4) / 10
    counts = np.arange(6) + 1.0
    fitted = make(vectors, counts).fit_components(torch.tensor([[1, 2, 0], [3, 4, 0]]))
    state = {key: value.clone() for key, value in fitted.state_dict().items()}
    assert fitted.components.shape == (1, 4) and fitted.lambdas.shape == (1,)

    # A fresh, unfitted instance of the same class takes the fitted buffers
    fresh = make(vectors, counts)
    assert fresh.components.shape == (0, 4) and fresh.lambdas.shape == (0,)
    fresh.load_state_dict(state)
    torch.testing.assert_close(fresh.components, fitted.components)
    torch.testing.assert_close(fresh.lambdas, fitted.lambdas)
    x = torch.tensor([[1, 2, 0], [3, 3, 4]])
    torch.testing.assert_close(fresh(x), fitted(x))

    # The same resize works through a parent module's prefixed state_dict keys
    wrapped = nn.Sequential(make(vectors, counts))
    wrapped.load_state_dict({"0." + key: value.clone() for key, value in state.items()})
    assert wrapped[0].components.shape == (1, 4)
    torch.testing.assert_close(wrapped(x), fitted(x))

    # And the reverse: an unfitted checkpoint resizes a fitted instance back to no components
    unfitted = make(vectors, counts)
    fitted.load_state_dict({key: value.clone() for key, value in unfitted.state_dict().items()})
    assert fitted.components.shape == (0, 4) and fitted.lambdas.shape == (0,)


@pytest.mark.parametrize("dtype,convert", [(torch.float64, "double"), (torch.float16, "half")])
def test_fit_components_keeps_the_module_dtype(dtype, convert):
    vectors = np.random.default_rng(0).standard_normal((6, 4))
    model = SIFEmbedding(vectors, np.arange(6) + 1.0)
    getattr(model, convert)()
    model.fit_components(torch.tensor([[1, 2, 0], [3, 4, 0]]))
    assert model.components.dtype == dtype and model.lambdas.dtype == dtype
    out = model(torch.tensor([[1, 2]]))
    assert out.dtype == dtype

    # The default float32 path is unchanged
    plain = SIFEmbedding(vectors, np.arange(6) + 1.0).fit_components(torch.tensor([[1, 2, 0], [3, 4, 0]]))
    assert plain.components.dtype == torch.float32 and plain(torch.tensor([[1, 2]])).dtype == torch.float32


def test_tensor_embedding_and_counts_do_not_need_numpy():
    source = nn.Embedding(6, 4)
    with torch.no_grad():
        source.weight.copy_(torch.arange(24, dtype=torch.float32).reshape(6, 4) / 10)
    counts = torch.tensor([1.0, 2, 3, 4, 5, 6], requires_grad=True)
    model = SIFEmbedding(source.weight, counts, update_embedding=True)
    torch.testing.assert_close(model.embedding.weight.detach(), source.weight.detach())
    assert model.embedding.weight.requires_grad

    # The new embedding owns its parameter: mutating the source afterwards does not move it
    expected = model.embedding.weight.detach().clone()
    with torch.no_grad():
        source.weight.fill_(99.0)
    torch.testing.assert_close(model.embedding.weight.detach(), expected)

    # Tensor counts give the same weights as the equivalent numpy counts
    from_numpy = SIFEmbedding(source.weight.detach().numpy(), np.arange(6) + 1.0)
    torch.testing.assert_close(model.word_weights, from_numpy.word_weights)
    # bfloat16 counts have no NumPy view: they convert through float64 on the host
    bf16_counts = SIFEmbedding(np.eye(6, 4), torch.tensor(np.arange(6) + 1.0, dtype=torch.bfloat16))
    torch.testing.assert_close(bf16_counts.word_weights, from_numpy.word_weights)
    # A frozen tensor embedding stays usable, and the numpy path still works
    frozen = USIFEmbedding(torch.randn(6, 4, requires_grad=True), np.arange(6) + 1.0, m=1, n=1)
    assert not frozen.embedding.weight.requires_grad
    assert torch.isfinite(frozen(torch.tensor([[1, 2]]))).all()
    np.testing.assert_allclose(
        SIFEmbedding(np.eye(6, 4), np.arange(6) + 1.0).embedding.weight.detach().numpy(), np.eye(6, 4)
    )


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_tensor_embedding_keeps_buffers_on_the_same_device():
    source = nn.Embedding(6, 4).cuda()
    model = SIFEmbedding(source.weight, torch.arange(6, dtype=torch.float32).cuda() + 1, update_embedding=True)
    assert model.embedding.weight.device.type == "cuda"
    assert model.word_weights.device == model.embedding.weight.device
    assert model.components.device == model.embedding.weight.device
    assert model.lambdas.device == model.embedding.weight.device
    model.fit_components(torch.tensor([[1, 2, 0], [3, 4, 0]], device="cuda"))
    assert model.components.shape == (1, 4)
    assert torch.isfinite(model(torch.tensor([[1, 2]], device="cuda"))).all()
