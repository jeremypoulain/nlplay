import importlib.util
import itertools
import json

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from nlplay.features.sequence_encoders import ByteBPEEncoder, WordEncoder
from nlplay.models.pytorch.classifiers.dan import DAN2L
from nlplay.models.pytorch.sequence_dataset import (
    LengthBucketBatchSampler,
    PairSequenceDataset,
    SequenceDataset,
    SequenceDatasetGenerator,
)
from nlplay.models.pytorch.trainer import PytorchModelTrainer

TEXTS = [
    "this movie was not good at all",
    "a good film , really good",
    "the plot was dull and the acting was worse",
    "great acting and a great story",
    "not worth the ticket",
    "one of the best films of the year",
] * 20


needs_tokenizers = pytest.mark.skipif(
    importlib.util.find_spec("tokenizers") is None, reason="tokenizers (nlplay-ml[hf]) is not installed"
)


def test_word_encoder_ids_by_frequency():
    encoder = WordEncoder().fit(["b a a", "c a b"])
    assert encoder.vocab == {"<pad>": 0, "<unk>": 1, "a": 2, "b": 3, "c": 4}
    ids = encoder.encode(["a c zzz", ""])
    np.testing.assert_array_equal(ids[0], [2, 4, 1])
    assert ids[0].dtype == np.int32 and len(ids[1]) == 0
    assert encoder.name == "word-5"


def test_word_encoder_reserved_tokens_in_text_keep_contiguous_ids():
    encoder = WordEncoder().fit(["<pad> hello <pad>", "<unk> world hello"])
    assert encoder.vocab == {"<pad>": 0, "<unk>": 1, "hello": 2, "world": 3}
    assert encoder.vocab_size == 4
    ids = encoder.encode(["<pad> hello <unk> mystery"])
    # Literal reserved tokens are content: <pad> never comes out of encode, anything unknown is <unk>.
    np.testing.assert_array_equal(ids[0], [1, 2, 1, 1])
    assert ids[0].max() < encoder.vocab_size


def test_word_encoder_limits_and_save(tmp_path):
    encoder = WordEncoder(max_vocab=4, min_freq=2).fit(["b a a", "c a b d"])
    assert encoder.vocab == {"<pad>": 0, "<unk>": 1, "a": 2, "b": 3}
    encoder.save(str(tmp_path / "vocab.json"))
    loaded = WordEncoder.load(str(tmp_path / "vocab.json"))
    assert loaded.vocab == encoder.vocab
    with pytest.raises(RuntimeError):
        WordEncoder().encode(["a"])


@needs_tokenizers
def test_byte_bpe_encoder(tmp_path):
    encoder = ByteBPEEncoder(vocab_size=300, min_frequency=2).fit(TEXTS)
    assert encoder.vocab["<pad>"] == 0
    assert 257 < encoder.vocab_size <= 300
    ids = encoder.encode(TEXTS[:6] + ["unseen wörds ✓", ""])
    assert all(len(s) and s.dtype == np.int32 and (s > 0).all() for s in ids[:-1]) and len(ids[-1]) == 0
    assert encoder.decode(ids[6]).strip() == "unseen wörds ✓"
    # merges shorten the frequent texts below their byte count
    assert len(ids[0]) < len(TEXTS[0])

    # A literal <pad> in the text is ordinary content, never the padding id, trained or loaded.
    literal = encoder.encode(["<pad>", "hello <pad> world"])
    assert all((s > 0).all() for s in literal)

    encoder.save(str(tmp_path / "tokenizer.json"))
    loaded = ByteBPEEncoder.load(str(tmp_path / "tokenizer.json"))
    # ids holds two extra encodings after the first six, asserted above; compare those six only
    assert all(np.array_equal(a, b) for a, b in zip(loaded.encode(TEXTS[:6]), ids[:6], strict=True))
    assert all(np.array_equal(a, b)
               for a, b in zip(loaded.encode(["<pad>", "hello <pad> world"]), literal, strict=True))
    assert "<pad>" in loaded.decode(literal[1])

    # A tokenizer file saved with <pad> registered as a special added token loads the same way.
    path = tmp_path / "tokenizer.json"
    data = json.loads(path.read_text(encoding="utf8"))
    data["added_tokens"] = [
        {"id": 0, "content": "<pad>", "single_word": False, "lstrip": False, "rstrip": False,
         "normalized": False, "special": True}
    ]
    path.write_text(json.dumps(data), encoding="utf8")
    reloaded = ByteBPEEncoder.load(str(path))
    assert all(np.array_equal(a, b)
               for a, b in zip(reloaded.encode(["<pad>", "hello <pad> world"]), literal, strict=True))
    # training is deterministic
    again = ByteBPEEncoder(vocab_size=300, min_frequency=2).fit(TEXTS)
    assert again.vocab == encoder.vocab


def arrays(*seqs):
    return [np.asarray(s, dtype=np.int32) for s in seqs]


@pytest.mark.parametrize("truncating,expected", [("pre", [3, 4]), ("post", [1, 2])])
def test_sequence_dataset_truncation(truncating, expected):
    ds = SequenceDataset(arrays([1, 2, 3, 4], [5]), [0, 1], max_len=2, truncating=truncating)
    np.testing.assert_array_equal(ds[0][0], expected)
    np.testing.assert_array_equal(ds.lengths, [2, 1])


@pytest.mark.parametrize("padding,expected", [
    ("post", [[1, 2, 3], [4, 0, 0], [0, 0, 0]]),
    ("pre", [[1, 2, 3], [0, 0, 4], [0, 0, 0]]),
])
def test_sequence_dataset_collate(padding, expected):
    ds = SequenceDataset(arrays([1, 2, 3], [4], []), [0, 1, 2], padding=padding)
    x, y = ds.collate_fn([ds[0], ds[1], ds[2]])
    assert x.dtype == torch.long
    assert x.tolist() == expected
    assert y.tolist() == [0, 1, 2]
    # a batch of empty texts is still one position wide
    assert ds.collate_fn([ds[2]])[0].shape == (1, 1)


def test_collate_truncates_extra_trailing_fields_of_longer_items_as_before():
    # Items carrying an extra trailing field (e.g. a weight) on some items only: zip truncated
    # to the shortest item, and the collate ignored the extra field of the longer items.
    ds = SequenceDataset(arrays([1, 2, 3], [4]), [0, 1])
    expected = ds.collate_fn([ds[0], ds[1]])
    x, y = ds.collate_fn([ds[0], (*ds[1], 99)])
    assert torch.equal(x, expected[0]) and torch.equal(y, expected[1])

    pair_ds = PairSequenceDataset(arrays([1, 2], [3]), arrays([4], [5, 6]), [0, 1])
    expected = pair_ds.collate_fn([pair_ds[0], pair_ds[1]])
    # extra field on the item and on the pair of the other item
    pair_with_extra = (pair_ds[1][0][0], pair_ds[1][0][1], 7)
    (premise, hypothesis), labels = pair_ds.collate_fn([(*pair_ds[0], 99), (pair_with_extra, pair_ds[1][1])])
    assert torch.equal(premise, expected[0][0]) and torch.equal(hypothesis, expected[0][1])
    assert torch.equal(labels, expected[1])


def test_sequence_dataset_invalid_arguments():
    with pytest.raises(ValueError):
        SequenceDataset(arrays([1]), [0, 1])
    with pytest.raises(ValueError):
        SequenceDataset(arrays([1]), [0], padding="left")
    with pytest.raises(ValueError):
        SequenceDataset(arrays([1]), [0], bucket=False, max_tokens=10)


def random_lengths(n=1000, seed=0):
    return np.random.default_rng(seed).integers(0, 400, n)


@pytest.mark.parametrize("shuffle", [True, False])
@pytest.mark.parametrize("batch_size,max_tokens", [(32, None), (None, 2000), (16, 2000)])
@pytest.mark.parametrize("pair", [False, True])
def test_bucket_sampler_covers_every_index_once(shuffle, batch_size, max_tokens, pair):
    lengths = random_lengths()
    # Pair datasets pass two-column widths (premise, hypothesis) to the sampler
    widths = np.column_stack((lengths, lengths[::-1])) if pair else lengths
    sampler = LengthBucketBatchSampler(widths, batch_size=batch_size, max_tokens=max_tokens, shuffle=shuffle,
                                       generator=torch.Generator().manual_seed(0))
    clipped = np.maximum(np.asarray(widths), 1) if pair else None
    for _ in range(2):
        expected_len = len(sampler)
        batches = list(sampler)
        assert len(batches) == expected_len
        assert sorted(itertools.chain.from_iterable(batches)) == list(range(len(lengths)))
        for batch in batches:
            if batch_size is not None:
                assert len(batch) <= batch_size
            if max_tokens is not None and len(batch) > 1:
                if pair:
                    widest = clipped[batch].max(axis=0).sum()
                    assert len(batch) * widest <= max_tokens
                else:
                    assert len(batch) * max(max(lengths[i], 1) for i in batch) <= max_tokens


def padded_tokens(batches, lengths):
    return sum(len(b) * max(lengths[i] for i in b) for b in batches)


def test_bucket_sampler_reduces_padding():
    lengths = random_lengths()
    bucketed = list(LengthBucketBatchSampler(lengths, batch_size=32, generator=torch.Generator().manual_seed(0)))
    random_batches = np.array_split(np.random.default_rng(0).permutation(len(lengths)), len(lengths) // 32)
    assert padded_tokens(bucketed, lengths) < 0.7 * padded_tokens(random_batches, lengths)


def test_bucket_sampler_order():
    lengths = random_lengths()
    sorted_batches = list(LengthBucketBatchSampler(lengths, batch_size=32, shuffle=False))
    flat = list(itertools.chain.from_iterable(sorted_batches))
    # empty texts count as one padded position
    assert (np.diff(np.maximum(lengths[flat], 1)) >= 0).all()

    def run(seed):
        return list(LengthBucketBatchSampler(lengths, batch_size=32, generator=torch.Generator().manual_seed(seed)))
    assert run(0) == run(0)
    assert run(0) != run(1)


def test_bucket_sampler_drop_last():
    sampler = LengthBucketBatchSampler(np.ones(100), batch_size=32, pool_batches=2, drop_last=True)
    assert all(len(b) == 32 for b in sampler)
    with pytest.raises(ValueError):
        LengthBucketBatchSampler(np.ones(10))


def write_csv(path, texts, labels):
    pd.DataFrame({"text": texts, "label": labels}).to_csv(path, index=False)
    return str(path)


@pytest.mark.parametrize(
    "encoder", [WordEncoder(), pytest.param(ByteBPEEncoder(vocab_size=300), marks=needs_tokenizers)]
)
def test_generator_and_trainer(tmp_path, encoder):
    labels = [int("not" in t or "dull" in t) for t in TEXTS]
    train_csv = write_csv(tmp_path / "train.csv", TEXTS, labels)
    test_csv = write_csv(tmp_path / "test.csv", TEXTS[:12], labels[:12])

    gen = SequenceDatasetGenerator(encoder)
    train_ds, val_ds, _ = gen.from_csv(train_csv, val_file=test_csv, max_len=16)
    assert gen.num_classes == 2 and gen.vocab_size == encoder.vocab_size
    assert gen.params["encoder"] == encoder.name and gen.params["max_len"] == 16
    assert len(train_ds) == len(TEXTS) and len(val_ds) == 12

    train_ds, val_ds, test_ds = gen.from_csv(train_csv, test_file=test_csv, val_size=0.25)
    assert (len(train_ds), len(test_ds), len(val_ds)) == (90, 12, 30)

    torch.manual_seed(0)
    model = DAN2L(gen.num_classes, gen.vocab_size, 8)
    trainer = PytorchModelTrainer(
        model, nn.CrossEntropyLoss(), torch.optim.Adam(model.parameters(), lr=0.05),
        train_ds=train_ds, val_ds=val_ds, batch_size=16, epochs=3, model_output_folder=str(tmp_path / "models"),
    )
    trainer.train_evaluate(check_dl=False)
    assert isinstance(trainer.train_dl.batch_sampler, LengthBucketBatchSampler)
    assert trainer.best_score > 0.9
