import sys

import numpy as np
import pytest
from sklearn.base import clone

# The fixtures below build real tokenizer.json / model.safetensors checkpoints, so the whole module
# needs the [hf] extra; without it, collection must skip instead of failing (the encoder itself
# imports those packages lazily).
pytest.importorskip("tokenizers")
pytest.importorskip("safetensors")
from safetensors.numpy import save_file
from tokenizers import Tokenizer, models, pre_tokenizers, processors

from nlplay.features import model2vec

VOCAB = {"[UNK]": 0, "good": 1, "bad": 2, "movie": 3}
EMBEDDINGS = np.array([[0, 0], [2, 0], [0, 2], [2, 2]], dtype=np.float32)  # unk, good, bad, movie


def make_static_model(tmp_path, embeddings=EMBEDDINGS, vocab=VOCAB, extra_tensors=None):
    folder = tmp_path / "static-model"
    folder.mkdir(exist_ok=True)
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.save(str(folder / "tokenizer.json"))
    tensors = {"embeddings": np.asarray(embeddings, dtype=np.float32)}
    if extra_tensors:
        tensors.update(extra_tensors)
    save_file(tensors, str(folder / "model.safetensors"))
    return str(folder)


def encoder_on(tmp_path, embeddings=EMBEDDINGS, vocab=VOCAB, extra_tensors=None, **params):
    return model2vec.Model2VecEncoder(
        model_name=make_static_model(tmp_path, embeddings, vocab, extra_tensors), **params
    )


def test_mean_pooling_normalization_and_clone(tmp_path):
    encoder = clone(encoder_on(tmp_path))
    assert encoder.get_params() == encoder_on(tmp_path).get_params()

    vectors = encoder.fit_transform(["good movie", "bad"])

    assert encoder.embedding_dim_ == 2
    assert vectors.dtype == np.float32
    np.testing.assert_allclose(vectors, [[2 / np.sqrt(5), 1 / np.sqrt(5)], [0, 1]], rtol=1e-6)


def test_no_normalization_and_truncate_dim(tmp_path):
    encoder = encoder_on(tmp_path, normalize_embeddings=False)
    vectors = encoder.fit_transform(["good movie"])
    np.testing.assert_allclose(vectors, [[2, 1]])

    encoder = encoder_on(tmp_path, truncate_dim=1)
    vectors = encoder.fit_transform(["good movie", "bad"])
    assert encoder.embedding_dim_ == 1
    np.testing.assert_allclose(vectors, [[1], [0]], rtol=1e-6)


def test_weights_and_token_mapping(tmp_path):
    # Two table rows for four tokens: unk/good share row 0, bad/movie share row 1, bad weighs 3.
    embeddings = np.array([[10, 0], [0, 10]], dtype=np.float32)
    extra = {"weights": np.array([1, 1, 3, 1], dtype=np.float32),
             "token_mapping": np.array([0, 0, 1, 1])}
    encoder = encoder_on(tmp_path, embeddings=embeddings, extra_tensors=extra, normalize_embeddings=False)

    vectors = encoder.fit_transform(["good bad"])

    np.testing.assert_allclose(vectors, [[5, 15]])


def test_max_length_truncates_tokens(tmp_path):
    encoder = encoder_on(tmp_path, normalize_embeddings=False, max_length=1)
    vectors = encoder.fit_transform(["good bad movie"])
    np.testing.assert_allclose(vectors, [[2, 0]])


def test_empty_unknown_and_str_input(tmp_path):
    encoder = encoder_on(tmp_path).fit(["good"])
    assert encoder.transform([]).shape == (0, 2)
    np.testing.assert_allclose(encoder.transform(["", "zzz"]), [[0, 0], [0, 0]])
    with pytest.raises(ValueError, match="sequence of documents"):
        encoder.transform("good movie")



def test_special_and_unknown_tokens_are_left_out_like_upstream(tmp_path):
    # As POTION: the post-processor adds [CLS]/[SEP] and every token has a vector, [UNK] included
    vocab = {"[UNK]": 0, "good": 1, "bad": 2, "[CLS]": 3, "[SEP]": 4}
    embeddings = np.array([[0, 9], [2, 0], [0, 2], [9, 9], [-9, 9]], dtype=np.float32)
    folder = tmp_path / "with-specials"
    folder.mkdir()
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 3), ("[SEP]", 4)]
    )
    tokenizer.save(str(folder / "tokenizer.json"))
    save_file({"embeddings": embeddings}, str(folder / "model.safetensors"))
    encoder = model2vec.Model2VecEncoder(model_name=str(folder), normalize_embeddings=False, max_length=2)

    # max_length counts the unknown token, which is dropped after the truncation, as upstream
    vectors = encoder.fit_transform(["good zzz bad", "good bad zzz", "zzz", ""])

    np.testing.assert_allclose(vectors, [[2, 0], [1, 1], [0, 0], [0, 0]])

@pytest.mark.parametrize("truncate_dim", [0, -1, True, 1.5])
def test_invalid_truncate_dim(tmp_path, truncate_dim):
    with pytest.raises(ValueError, match="truncate_dim"):
        encoder_on(tmp_path, truncate_dim=truncate_dim).fit(["good"])


@pytest.mark.parametrize("max_length", [0, -1, True, 2.5])
def test_invalid_max_length(tmp_path, max_length):
    with pytest.raises(ValueError, match="max_length"):
        encoder_on(tmp_path, max_length=max_length).fit(["good"])


def test_truncate_dim_above_checkpoint_dim(tmp_path):
    with pytest.raises(ValueError, match="must not exceed"):
        encoder_on(tmp_path, truncate_dim=3).fit(["good"])


def test_binary_packing(tmp_path):
    embeddings = np.array([[0, 0], [2, -1], [0, 2], [2, 2]], dtype=np.float32)
    encoder = encoder_on(tmp_path, embeddings=embeddings, normalize_embeddings=False).fit(["good"])
    packed = encoder.transform_binary(["good", "bad"])
    assert packed.dtype == np.uint8
    np.testing.assert_array_equal(packed, [[128], [64]])


def test_missing_checkpoint_files(tmp_path):
    with pytest.raises(ValueError, match="model.safetensors"):
        model2vec.Model2VecEncoder(model_name=str(tmp_path)).fit(["good"])


def test_lazy_import_error_mentions_dependencies(monkeypatch):
    for module in ("huggingface_hub", "safetensors", "safetensors.numpy", "tokenizers"):
        monkeypatch.setitem(sys.modules, module, None)
    with pytest.raises(ImportError, match="huggingface_hub, safetensors and tokenizers"):
        model2vec.load_static_embeddings("whatever")
