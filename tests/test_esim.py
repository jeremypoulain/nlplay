import numpy as np
import pytest
import torch
from torch import nn

from nlplay.models.pytorch.classifiers.esim import ESIM, _masked_softmax
from nlplay.models.pytorch.sequence_dataset import PairSequenceDataset
from nlplay.models.pytorch.trainer import PytorchModelTrainer


def arrays(*seqs):
    return [np.asarray(s, dtype=np.int32) for s in seqs]


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_masked_softmax_excludes_padding(dtype):
    scores = torch.tensor([[[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]]] * 2, dtype=dtype, requires_grad=True)
    mask = torch.tensor([[True, True, False], [False, False, False]])
    weights = _masked_softmax(scores, mask)
    torch.testing.assert_close(weights.sum(dim=-1), scores.new_tensor([[1, 1], [0, 0]]))
    assert weights[0, :, 2].abs().sum() == 0
    torch.testing.assert_close(weights[1], torch.zeros_like(weights[1]))
    weights[:, :, 0].sum().backward()
    assert torch.isfinite(scores.grad).all()
    torch.testing.assert_close(scores.grad[1], torch.zeros_like(scores.grad[1]))


@pytest.mark.parametrize("padding", ["post", "pre"])
def test_esim_ignores_padding_on_either_side(padding):
    torch.manual_seed(0)
    model = ESIM(3, 50, 16, hidden_size=12, dropout=0.0).eval()
    premise = torch.randint(1, 50, (4, 9))
    hypothesis = torch.randint(1, 50, (4, 7))
    pad = torch.zeros(4, 5, dtype=torch.long)

    def padded(x):
        return torch.cat([x, pad[:, :5]], 1) if padding == "post" else torch.cat([pad[:, :5], x], 1)

    with torch.no_grad():
        expected = model(premise, hypothesis)
        torch.testing.assert_close(model(padded(premise), hypothesis), expected)
        torch.testing.assert_close(model(premise, padded(hypothesis)), expected)
        torch.testing.assert_close(model(padded(premise), padded(hypothesis)), expected)


def test_esim_single_tensor_forward_matches_pair_forward():
    torch.manual_seed(0)
    model = ESIM(3, 50, 16, hidden_size=12, dropout=0.0).eval()
    premise = torch.randint(1, 50, (4, 8))
    hypothesis = torch.randint(1, 50, (4, 8))
    with torch.no_grad():
        torch.testing.assert_close(model(torch.stack([premise, hypothesis], dim=1)), model(premise, hypothesis))
    with pytest.raises(ValueError):
        model(premise)
    with pytest.raises(ValueError, match="same batch size"):
        model(premise, hypothesis[:1])
    with pytest.raises(ValueError, match="shape"):
        model(premise, hypothesis[0])


def test_esim_zero_width_matches_all_padding():
    model = ESIM(3, 10, 8, hidden_size=4, dropout=0.0).eval()
    empty = torch.empty(2, 0, dtype=torch.long)
    padded = torch.zeros(2, 3, dtype=torch.long)
    sentence = torch.ones(2, 4, dtype=torch.long)
    torch.testing.assert_close(model(empty, sentence), model(padded, sentence))
    torch.testing.assert_close(model(sentence, empty), model(sentence, padded))
    torch.testing.assert_close(model(torch.stack([empty, empty], dim=1)), model(padded, padded))
    model(empty, empty).sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_esim_empty_sentence_is_finite():
    torch.manual_seed(0)
    model = ESIM(3, 50, 16, hidden_size=12, dropout=0.0)
    premise = torch.randint(1, 50, (2, 6))
    empty = torch.zeros(2, 4, dtype=torch.long)
    logits = model(premise, empty)
    assert logits.shape == (2, 3) and torch.isfinite(logits).all()
    model(empty, empty).sum().backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())


def test_every_parameter_is_used():
    torch.manual_seed(0)
    model = ESIM(2, 30, 8, hidden_size=6, dropout=0.0)
    premise = torch.randint(1, 30, (3, 7))
    hypothesis = torch.randint(1, 30, (3, 5))
    premise[0, 4:] = 0
    hypothesis[1, 3:] = 0
    model(premise, hypothesis).sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_enhancement_order():
    states = torch.tensor([[[1.0, 2.0]]])
    attended = torch.tensor([[[3.0, 4.0]]])
    enhanced = ESIM._enhance(states, attended)
    torch.testing.assert_close(enhanced, torch.tensor([[[1.0, 2.0, 3.0, 4.0, -2.0, -2.0, 3.0, 8.0]]]))


def test_pair_dataset_collate_pads_each_side_on_its_own():
    ds = PairSequenceDataset(arrays([1, 2, 3], [4], []), arrays([5], [6, 7, 8], []), [0, 1, 2])
    (premise, hypothesis), labels = ds.collate_fn([ds[0], ds[1], ds[2]])
    assert premise.tolist() == [[1, 2, 3], [4, 0, 0], [0, 0, 0]]
    assert hypothesis.tolist() == [[5, 0, 0], [6, 7, 8], [0, 0, 0]]
    assert labels.tolist() == [0, 1, 2]
    np.testing.assert_array_equal(ds.lengths, [4, 4, 0])
    np.testing.assert_array_equal(ds.premise_lengths, [3, 1, 0])

    pre = PairSequenceDataset(arrays([1, 2], [3]), arrays([4], [5, 6]), [0, 1], padding="pre", max_len=(1, 2))
    (premise, hypothesis), _ = pre.collate_fn([pre[0], pre[1]])
    assert premise.tolist() == [[2], [3]] and hypothesis.tolist() == [[0, 4], [5, 6]]


def test_pair_dataset_invalid_arguments():
    with pytest.raises(ValueError):
        PairSequenceDataset(arrays([1]), arrays([1], [2]), [0])
    with pytest.raises(ValueError):
        PairSequenceDataset(arrays([1]), arrays([1]), [0], padding="middle")
    with pytest.raises(ValueError):
        PairSequenceDataset(arrays([1]), arrays([1]), [0], max_len=(1, 2, 3))
    with pytest.raises(ValueError):
        PairSequenceDataset(arrays([1]), arrays([1]), [0], bucket=False, max_tokens=10)


def test_trainer_trains_esim(tmp_path):
    # label 1 when the hypothesis animal matches the premise animal, 0 otherwise
    animals = ["dog", "cat", "bird", "fish"]
    premises, hypotheses, labels = [], [], []
    rng = np.random.default_rng(0)
    for i in range(160):
        animal = animals[i % 4]
        other = animals[(i + rng.integers(1, 4)) % 4]
        premises.append(f"a {animal} runs fast".split())
        hypotheses.append(f"a {(animal if i % 2 == 0 else other)} runs".split())
        labels.append(int(i % 2 == 0))
    vocab = {w: i + 2 for i, w in enumerate(sorted({w for a in premises for w in a} | {w for b in hypotheses for w in b}))}
    vocab["<pad>"], vocab["<unk>"] = 0, 1

    def encode(sentences):
        return [np.asarray([vocab[w] for w in s], dtype=np.int32) for s in sentences]

    ds = PairSequenceDataset(encode(premises), encode(hypotheses), labels)
    torch.manual_seed(0)
    model = ESIM(2, len(vocab), 16, hidden_size=16, dropout=0.0)
    trainer = PytorchModelTrainer(
        model, nn.CrossEntropyLoss(), torch.optim.Adam(model.parameters(), lr=0.02),
        train_ds=ds, val_ds=ds, batch_size=16, epochs=6, model_output_folder=str(tmp_path / "models"),
    )
    trainer.train_evaluate(check_dl=True)
    assert trainer.best_score > 0.85
