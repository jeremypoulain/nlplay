import warnings

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from nlplay.models.pytorch.classifiers.att_conv_net import AttentiveConvNet
from nlplay.models.pytorch.classifiers.charcnn import CharCNN_Zhang
from nlplay.models.pytorch.classifiers.dpcnn import DPCNN
from nlplay.models.pytorch.classifiers.exam import EXAM
from nlplay.models.pytorch.classifiers.leam import LEAM
from nlplay.models.pytorch.classifiers.rcnn import TextRCNN
from nlplay.models.pytorch.classifiers.rnn import RNN
from nlplay.models.pytorch.classifiers.swem import SWEM
from nlplay.models.pytorch.classifiers.textcnn import TextCNN
from nlplay.models.pytorch.utils import char_token_ids, char_vectorizer

TOKENS = torch.randint(1, 20, (2, 9))


def test_textcnn_variable_length_and_validation():
    model = TextCNN(12, 2, embedding_dim=4, max_sent_len=8, filters=[2, 3], kernel_sizes=[2, 2])
    assert model(torch.ones(2, 4, dtype=torch.long)).shape == (2, 2)
    assert model(torch.ones(2, 2, dtype=torch.long)).shape == (2, 2)
    with pytest.raises(ValueError):
        TextCNN(12, 2, model_type="static")
    with pytest.raises(ValueError):
        TextCNN(12, 2, model_type="invalid")
    # A ValueError, not an assert that python -O would remove
    with pytest.raises(ValueError):
        TextCNN(12, 2, filters=[2, 3], kernel_sizes=[4])


@pytest.mark.parametrize("build", [
    lambda: TextCNN(12, 2, embedding_dim=4, kernel_sizes=[2, 2, 2]),
    lambda: DPCNN(12, 2, embedding_size=4, num_kernels=4),
    lambda: AttentiveConvNet(12, 2, embedding_dim=4, hidden_size=4, attention_type="dot"),
    lambda: AttentiveConvNet(12, 2, embedding_dim=4, hidden_size=4, attention_type="bilinear"),
    lambda: AttentiveConvNet(12, 2, embedding_dim=4, hidden_size=4, attention_type="additive_projection"),
    lambda: EXAM(2, 12, embedding_size=4, region_size=3, max_sent_len=8),
])
def test_convolutional_models_ignore_padding_and_handle_empty_rows(build):
    torch.manual_seed(7)
    model = build().eval()
    tokens = torch.tensor([[2, 3]])
    with torch.no_grad():
        expected = model(tokens)
        batch = torch.tensor([[0, 0, 2, 0, 3, 0, 0, 0], [1, 2, 3, 4, 5, 6, 7, 8]])
        torch.testing.assert_close(model(batch)[:1], expected)
        empty = model(torch.empty(1, 0, dtype=torch.long))
        torch.testing.assert_close(model(torch.zeros(1, 5, dtype=torch.long)), empty)
    model(torch.zeros(1, 5, dtype=torch.long)).sum().backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())


def test_charcnn_id_batches_match_dense_inputs():
    model = CharCNN_Zhang(2, 2, max_seq_len=123).eval()
    vocab = {"a": 0, "b": 1}
    sentences = ["ab ?ba", ""]
    with torch.no_grad():
        ids = torch.from_numpy(char_token_ids(sentences, vocab, 123))
        dense = torch.from_numpy(char_vectorizer(sentences, vocab, 123))
        torch.testing.assert_close(model(ids), model(dense))


def test_exam_loads_legacy_aggregation_weights():
    model = EXAM(2, 12, embedding_size=4, region_size=3, max_sent_len=8)
    saved = model.state_dict()
    legacy_weights = saved["dense1.weight"][:, 1:-1].clone()
    saved["dense1.weight"] = legacy_weights
    model.load_state_dict(saved)
    torch.testing.assert_close(model.dense1.weight, F.pad(legacy_weights, (1, 1)))


def test_swem_hier_short_rows_ignore_padding():
    model = SWEM(2, 8, embedding_size=4, swem_mode="hier", swem_window=3, drop_out=0).eval()
    a = model(torch.tensor([[1, 2]]))
    b = model(torch.tensor([[1, 2, 0, 0], [1, 2, 3, 4]]))
    torch.testing.assert_close(a[0], b[0])


@pytest.mark.parametrize("build", [
    lambda: SWEM(vocabulary_size=20, num_classes=2, embedding_size=8, activation_function="none"),
    lambda: TextRCNN(vocabulary_size=20, num_classes=2, embedding_size=8, activation_function="none"),
    lambda: EXAM(vocabulary_size=20, num_classes=2, embedding_size=8, activation_function="none"),
    lambda: LEAM(vocabulary_size=20, num_classes=2, embedding_size=8, fc_activation_functions=["none"]),
])
def test_activation_none_runs_forward(build):
    out = build()(TOKENS)
    out = out[0] if isinstance(out, tuple) else out
    assert out.shape[0] == 2 and torch.isfinite(out).all()


def test_pretrained_vectors_accept_lists_and_check_the_shape():
    vectors = np.random.randn(20, 8).astype(np.float32)
    model = RNN(num_classes=2, vocabulary_size=20, embedding_size=8, pretrained_vec=vectors.tolist())
    assert torch.allclose(model.embedding.weight[1:], torch.from_numpy(vectors[1:]))
    with pytest.raises(ValueError, match="shape"):
        RNN(num_classes=2, vocabulary_size=20, embedding_size=8, pretrained_vec=vectors[:1])


@pytest.mark.parametrize("build", [
    lambda **kw: LEAM(vocabulary_size=20, num_classes=2, embedding_size=8, **kw),
    lambda **kw: EXAM(vocabulary_size=20, num_classes=2, embedding_size=8, **kw),
])
def test_unused_device_argument_is_deprecated(build):
    with pytest.warns(DeprecationWarning, match="device"):
        build(device="cpu")
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        build()
