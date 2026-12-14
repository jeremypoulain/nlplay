import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from nlplay.models.pytorch.classifiers import ettin as ettin_module
from nlplay.models.pytorch.classifiers.ettin import (
    EttinClassifier,
    encode_texts,
    load_pretrained_encoder,
)
from nlplay.models.pytorch.sequence_dataset import SequenceDataset
from nlplay.models.pytorch.trainer import PytorchModelTrainer


class FakeEncoder(nn.Module):
    """Stand-in for a Hugging Face encoder: embedding lookup masked by the attention mask."""

    def __init__(self, vocab_size=30, hidden_size=16, as_tuple=False):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_size, padding_idx=0)
        self.config = SimpleNamespace(hidden_size=hidden_size)
        self.as_tuple = as_tuple

    def forward(self, input_ids, attention_mask=None):
        states = self.embedding(input_ids)
        if attention_mask is not None:
            states = states * attention_mask.unsqueeze(-1).to(states.dtype)
        return (states,) if self.as_tuple else SimpleNamespace(last_hidden_state=states)


class FakeTokenizer:
    pad_token_id = 0

    def __init__(self, vocab):
        self.vocab = vocab

    def __call__(self, texts, add_special_tokens=True):
        return {"input_ids": [[self.vocab.get(w, 1) for w in text.split()] for text in texts]}


def make_classifier(pooling="mean", train_encoder=False, as_tuple=False):
    encoder = FakeEncoder(as_tuple=as_tuple)
    model = EttinClassifier(3, pooling=pooling, dropout=0.0, train_encoder=train_encoder,
                            encoder=encoder, padding_idx=0)
    return model, encoder


@pytest.mark.parametrize("pooling", ["mean", "cls", "mean_max"])
def test_pooling_shapes(pooling):
    model, _ = make_classifier(pooling)
    model.eval()
    x = torch.randint(1, 30, (2, 6))
    expected = 16 * (2 if pooling == "mean_max" else 1)
    assert model.linear.in_features == expected
    assert model(x).shape == (2, 3)


def test_cls_pooling_reads_only_the_first_token():
    model, _ = make_classifier("cls")
    model.eval()
    x = torch.randint(1, 30, (2, 6))
    changed = x.clone()
    changed[:, 1:] = torch.randint(1, 30, (2, 5))
    with torch.no_grad():
        # the fake encoder does not mix tokens, so later tokens cannot change the cls state
        torch.testing.assert_close(model(x), model(changed))


def test_frozen_encoder_is_in_eval_from_construction():
    # Before any train() call, so the very first forward cannot apply encoder dropout
    encoder = FakeEncoder()
    assert encoder.training
    EttinClassifier(3, dropout=0.0, encoder=encoder, padding_idx=0)
    assert not encoder.training


def test_shared_encoder_heads_must_share_the_training_policy():
    encoder = FakeEncoder()
    EttinClassifier(3, dropout=0.0, train_encoder=True, encoder=encoder, padding_idx=0)
    with pytest.raises(ValueError, match="separate encoder"):
        EttinClassifier(3, dropout=0.0, train_encoder=False, encoder=encoder, padding_idx=0)
    # Compatible heads keep sharing one encoder
    frozen = FakeEncoder()
    EttinClassifier(3, dropout=0.0, encoder=frozen, padding_idx=0)
    EttinClassifier(2, dropout=0.0, encoder=frozen, padding_idx=0)
    fine_tuned = FakeEncoder()
    EttinClassifier(3, dropout=0.0, train_encoder=True, encoder=fine_tuned, padding_idx=0)
    EttinClassifier(2, dropout=0.0, train_encoder=True, encoder=fine_tuned, padding_idx=0)


def test_frozen_by_default_and_stays_in_eval():
    model, encoder = make_classifier()
    assert all(not p.requires_grad for p in encoder.parameters())
    model.train()
    assert model.training and not encoder.training

    x = torch.randint(1, 30, (2, 6))
    model(x).sum().backward()
    assert encoder.embedding.weight.grad is None
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.linear.parameters())


def test_train_encoder_unfreezes():
    model, encoder = make_classifier(train_encoder=True)
    assert all(p.requires_grad for p in encoder.parameters())
    model.train()
    assert encoder.training

    x = torch.randint(1, 30, (2, 6))
    model(x).sum().backward()
    assert encoder.embedding.weight.grad is not None


@pytest.mark.parametrize("pooling", ["mean", "mean_max"])
@pytest.mark.parametrize("side", ["pre", "post"])
def test_padding_invariance(pooling, side):
    model, _ = make_classifier(pooling)
    model.eval()
    x = torch.randint(1, 30, (3, 7))
    pad = torch.zeros(3, 4, dtype=torch.long)
    padded = torch.cat([pad, x], 1) if side == "pre" else torch.cat([x, pad], 1)
    with torch.no_grad():
        torch.testing.assert_close(model(padded), model(x))


def test_tuple_encoder_output_is_accepted():
    model, _ = make_classifier(as_tuple=True)
    model.eval()
    assert model(torch.randint(1, 30, (2, 5))).shape == (2, 3)


def test_invalid_pooling_and_missing_hidden_size():
    with pytest.raises(ValueError):
        make_classifier("max")
    encoder = FakeEncoder()
    del encoder.config
    with pytest.raises(ValueError):
        EttinClassifier(3, encoder=encoder, padding_idx=0)


def test_lazy_import_error_mentions_transformers(monkeypatch):
    monkeypatch.setitem(sys.modules, "transformers", None)
    with pytest.raises(ImportError, match="transformers"):
        load_pretrained_encoder("whatever")


def test_encode_texts_uses_tokenizer():
    tokenizer = FakeTokenizer({"a": 2, "b": 3})
    encoded = encode_texts(tokenizer, ["a b", "b zz"])
    assert [ids.tolist() for ids in encoded] == [[2, 3], [3, 1]]
    with pytest.raises(ValueError):
        encode_texts(None, ["a"])


def test_trainer_trains_the_frozen_head(tmp_path):
    texts = ["good great movie", "bad dull movie", "wonderful lovely film", "terrible boring film"] * 20
    labels = [0, 1, 0, 1] * 20
    vocab = {w: i + 2 for i, w in enumerate(sorted({w for t in texts for w in t.split()}))}
    vocab["<unk>"] = 1
    tokenizer = FakeTokenizer(vocab)
    ds = SequenceDataset(encode_texts(tokenizer, texts), labels)
    torch.manual_seed(0)
    model, encoder = make_classifier()
    # the fake encoder's table is the classifier's whole "pretrained" knowledge here
    trainer = PytorchModelTrainer(
        model, nn.CrossEntropyLoss(), torch.optim.Adam(model.linear.parameters(), lr=0.05),
        train_ds=ds, val_ds=ds, batch_size=16, epochs=6, model_output_folder=str(tmp_path / "models"),
    )
    trainer.train_evaluate(check_dl=False)
    assert trainer.best_score > 0.85
    assert encoder.embedding.weight.grad is None


def test_ettin_17m_checkpoint_name_is_forwarded(monkeypatch):
    loader = Mock(return_value=(FakeEncoder(), FakeTokenizer({})))
    monkeypatch.setattr(ettin_module, "load_pretrained_encoder", loader)
    EttinClassifier(2, model_name=ettin_module.ETTIN_17M)
    loader.assert_called_once_with("jhu-clsp/ettin-encoder-17m")


def test_encode_texts_keeps_a_single_string_whole():
    def tokenizer(texts, add_special_tokens):
        return {"input_ids": [[101, len(text), 102] for text in texts]}

    sequences = encode_texts(tokenizer, "un texte")
    assert len(sequences) == 1 and sequences[0].tolist() == [101, 8, 102]
