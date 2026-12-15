import numpy as np
import pandas as pd
import pytest

from nlplay.features.fasttext_features import FastTextFeaturizer
from nlplay.models.pytorch.dataset import FastTextDataset, FastTextDatasetGenerator

TEXTS = [
    "the movie was great and fun",
    "a terrible boring movie",
    "great acting great story",
    "boring plot and bad acting",
    "fun and great film",
    "bad film awful story",
    "what a great movie",
    "awful and boring",
    "loved the fun story",
    "hated the bad acting",
]
LABELS = [1, 0, 1, 0, 1, 0, 1, 0, 1, 0]


@pytest.fixture
def csv_files(tmp_path):
    files = {}
    for name, sl in (("train", slice(0, 10)), ("test", slice(0, 4)), ("val", slice(4, 8))):
        path = tmp_path / f"{name}.csv"
        pd.DataFrame({"text": TEXTS[sl], "label": LABELS[sl]}).to_csv(path, index=False)
        files[name] = str(path)
    return files


def test_features_match_featurizer(csv_files):
    ds = FastTextDatasetGenerator()
    train_ds, val_ds, _ = ds.from_csv(csv_files["train"], val_file=csv_files["val"], word_ngrams=2, bucket=1000)
    featurizer = FastTextFeaturizer(word_ngrams=2, bucket=1000).fit(TEXTS)
    assert isinstance(train_ds, FastTextDataset) and isinstance(val_ds, FastTextDataset)
    assert ds.num_features == featurizer.num_features == train_ds.padding_idx
    for got, expected in zip(train_ds.features, featurizer.transform(TEXTS), strict=True):
        assert np.array_equal(got, expected)
    for got, expected in zip(val_ds.features, featurizer.transform(TEXTS[4:8]), strict=True):
        assert np.array_equal(got, expected)
    assert train_ds.labels.tolist() == LABELS
    assert ds.num_classes == 2 and ds.class_counts == [5, 5]


def test_collate_truncates_extra_trailing_fields_of_longer_items_as_before():
    dataset = FastTextDataset([np.array([1, 2]), np.array([3])], [0, 1], padding_idx=0)
    expected = dataset.collate_fn([dataset[0], dataset[1]])
    x, y = dataset.collate_fn([dataset[0], (*dataset[1], 99)])
    assert x.tolist() == expected[0].tolist() and y.tolist() == expected[1].tolist()


def test_tokenize_stops_at_the_first_eos_or_newline():
    featurizer = FastTextFeaturizer(word_ngrams=2, bucket=1000)
    assert featurizer.tokenize("good </s> bad") == ["good", "</s>"]
    assert featurizer.tokenize("good\nbad") == ["good", "</s>"]
    assert featurizer.tokenize("</s> bad") == ["</s>"]
    assert featurizer.tokenize("good bad") == ["good", "bad", "</s>"]
    assert featurizer.tokenize("") == ["</s>"]
    no_eos = FastTextFeaturizer(word_ngrams=2, bucket=1000, add_eos=False)
    assert no_eos.tokenize("good </s> bad") == ["good"]
    assert no_eos.tokenize("good\nbad") == ["good"]
    assert no_eos.tokenize("good bad") == ["good", "bad"]
    # The resulting features are exactly those of the single native line.
    native = FastTextFeaturizer.from_words(["good", "bad", "</s>"], word_ngrams=2, bucket=1000)
    np.testing.assert_array_equal(native.features("good </s> bad"), native.features("good"))
    np.testing.assert_array_equal(native.features("good\nbad"), native.features("good"))


def test_empty_fitted_vocabulary_still_transforms():
    featurizer = FastTextFeaturizer(word_ngrams=1, bucket=1000, minn=2, maxn=3, min_count=2)
    featurizer.fit(["rare"])
    assert featurizer.words_ == []
    transformed = featurizer.transform(["rare"])
    assert len(transformed[0]) > 0  # hashed character n-grams of an empty vocabulary
    # An actually unfitted featurizer still refuses, and from_words([]) counts as fitted.
    with pytest.raises(ValueError, match="must be fitted first"):
        FastTextFeaturizer(bucket=1000).transform(["rare"])
    assert len(FastTextFeaturizer.from_words([], bucket=1000).transform(["rare"])[0]) >= 0


def test_returned_datasets(csv_files):
    train, test, val = csv_files["train"], csv_files["test"], csv_files["val"]
    only_train = FastTextDatasetGenerator().from_csv(train)
    assert isinstance(only_train.train, FastTextDataset) and only_train.val is None and only_train.test is None
    with_test = FastTextDatasetGenerator().from_csv(train, test_file=test)
    assert with_test.val is None and len(with_test.test) == 4
    all_three = FastTextDatasetGenerator().from_csv(train, val_file=val, test_file=test)
    assert [len(ds) for ds in all_three] == [10, 4, 4]
    train_ds, val_ds, _ = FastTextDatasetGenerator().from_csv(train, val_size=0.4)
    assert len(train_ds) == 6 and len(val_ds) == 4
    # stratified split, both classes kept in each partition
    assert sorted(val_ds.labels.tolist()) == [0, 0, 1, 1]


def test_preprocess_func_is_applied(csv_files):
    ds = FastTextDatasetGenerator()
    train_ds = ds.from_csv(csv_files["train"], preprocess_func=str.upper, preprocess_ncore=1, word_ngrams=1).train
    assert "GREAT" in ds.featurizer.word2id_ and "great" not in ds.featurizer.word2id_
    assert ds.params["preprocess_func"] == "upper"
    assert len(train_ds) == 10


def test_refit_without_pretrained_vectors_forgets_the_previous_fit(csv_files, tmp_path):
    vec_file = tmp_path / "vectors.vec"
    vec_file.write_text("3 2\nhello 1 0\nmovie 0 1\nzebra 0.5 0.5\n", encoding="utf8")

    ds = FastTextDatasetGenerator()
    ds.from_csv(csv_files["train"], pretrained_vec_file=str(vec_file), word_ngrams=1, bucket=1000)
    assert ds.pretrained_words == ["hello", "movie", "zebra"]
    assert ds.pretrained_vectors.shape == (3, 2)
    assert "zebra" in ds.featurizer.word2id_ and "hello" in ds.featurizer.word2id_

    # No vector file on the refit: nothing of the previous fit may leak into vocabulary or features
    train_ds = ds.from_csv(csv_files["train"], word_ngrams=1, bucket=1000).train
    assert ds.pretrained_words is None and ds.pretrained_vectors is None
    assert ds.params["pretrained_vec_file"] is None
    assert "zebra" not in ds.featurizer.word2id_ and "hello" not in ds.featurizer.word2id_

    fresh = FastTextDatasetGenerator()
    fresh_train = fresh.from_csv(csv_files["train"], word_ngrams=1, bucket=1000).train
    assert ds.featurizer.word2id_ == fresh.featurizer.word2id_
    assert ds.num_features == fresh.num_features
    for got, expected in zip(train_ds.features, fresh_train.features, strict=True):
        assert np.array_equal(got, expected)

    # Giving a file again loads it again
    ds.from_csv(csv_files["train"], pretrained_vec_file=str(vec_file), word_ngrams=1, bucket=1000)
    assert ds.pretrained_words == ["hello", "movie", "zebra"] and "zebra" in ds.featurizer.word2id_


def test_length_bucketing_batches_texts_of_similar_lengths(csv_files):
    plain = FastTextDatasetGenerator().from_csv(csv_files["train"], word_ngrams=2, bucket=1000).train
    assert plain.batch_sampler(4, shuffle=False) is None
    train_ds = FastTextDatasetGenerator(length_bucketing=True).from_csv(csv_files["train"], word_ngrams=2,
                                                                       bucket=1000).train
    batches = list(train_ds.batch_sampler(4, shuffle=False))
    assert sorted(i for batch in batches for i in batch) == list(range(len(train_ds)))
    lengths = [len(train_ds.features[i]) for batch in batches for i in batch]
    assert lengths == sorted(lengths)  # without shuffle, batches follow the lengths
