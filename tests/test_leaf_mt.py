import sys
import types
from unittest.mock import Mock

import numpy as np
import pytest
from sklearn.base import clone

from nlplay.features import leaf_mt


def test_sentence_embeddings_forward_prompt_and_hardware_settings(monkeypatch):
    model = Mock(max_seq_length=32768)
    model.get_embedding_dimension.return_value = 640
    model.encode.return_value = np.ones((1, 640))
    loader = Mock(return_value=model)
    monkeypatch.setattr(leaf_mt, "load_leaf_mt", loader)
    encoder = clone(leaf_mt.LeafMTEncoder(
        model_name=leaf_mt.HARRIER_270M, prompt=leaf_mt.IMDB_SENTIMENT_PROMPT,
        device="cpu", batch_size=8, max_seq_length=1024, model_dtype="float32",
    ))

    vectors = encoder.fit_transform(["Great movie"])

    loader.assert_called_once_with(leaf_mt.HARRIER_270M, device="cpu", revision=None,
                                   local_files_only=False, model_kwargs={"dtype": "float32"})
    assert model.max_seq_length == 1024
    model.encode.assert_called_once_with(
        ["Great movie"], batch_size=8, prompt=leaf_mt.IMDB_SENTIMENT_PROMPT, truncate_dim=640,
        normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False,
    )
    assert vectors.shape == (1, 640)
    assert vectors.dtype == np.float32


def test_loader_disables_hub_kernels_unless_asked(monkeypatch):
    sentence_transformer = Mock()
    monkeypatch.setitem(sys.modules, "sentence_transformers",
                        types.SimpleNamespace(SentenceTransformer=sentence_transformer))
    options = dict(device="cpu", revision=None, local_files_only=True)

    leaf_mt.load_leaf_mt("model", model_kwargs={"dtype": "float32"}, **options)
    leaf_mt.load_leaf_mt("model", **options)
    leaf_mt.load_leaf_mt("model", model_kwargs={"use_kernels": True}, **options)

    passed = [call.kwargs["model_kwargs"] for call in sentence_transformer.call_args_list]
    assert passed == [{"use_kernels": False, "dtype": "float32"}, {"use_kernels": False}, {"use_kernels": True}]


def test_presets_set_the_model_and_its_prompt():
    e5 = leaf_mt.LeafMTEncoder.from_preset("e5-base-v2", batch_size=8)
    assert (e5.model_name, e5.prompt, e5.batch_size) == ("intfloat/e5-base-v2", "query: ", 8)
    harrier = leaf_mt.LeafMTEncoder.from_preset("harrier-270m", task="Classify the topic of the news article")
    assert harrier.prompt == "Instruct: Classify the topic of the news article\nQuery: "
    assert leaf_mt.instruct_prompt(
        "Classify the sentiment of the movie review as positive or negative") == leaf_mt.IMDB_SENTIMENT_PROMPT
    assert clone(harrier).get_params() == harrier.get_params()


def test_presets_check_the_task():
    with pytest.raises(ValueError, match="instruction model"):
        leaf_mt.LeafMTEncoder.from_preset("leaf-mt")
    with pytest.raises(ValueError, match="takes no task"):
        leaf_mt.LeafMTEncoder.from_preset("bge-base-en-v1.5", task="Classify")
    with pytest.raises(ValueError, match="Unknown preset"):
        leaf_mt.LeafMTEncoder.from_preset("e6")
