import functools

import numpy as np
import pandas as pd
import pytest
import torch
from scipy.sparse import csr_matrix
from sklearn.model_selection import train_test_split

from nlplay.data.partitions import Partitions
from nlplay.features.text_cleaner import kimyoon_text_cleaner
from nlplay.models.pytorch.classifiers.exam import (
    EXAM,
    EXAMTextPredictor,
    load_exam_checkpoint,
    save_exam_checkpoint,
)
from nlplay.models.pytorch.classifiers.linear import SMLinearModel
from nlplay.models.pytorch.classifiers.nbsvm import NBSVM
from nlplay.models.pytorch.dataset import (
    CSRDataset,
    CSRDatasetGenerator,
    DSGenerator,
    FastTextDatasetGenerator,
    NBSVMDatasetGenerator,
    NNDatasetGenerator,
    SparseCSRDataset,
    encode_batch,
)


@pytest.mark.parametrize("stop_words, kept", [("english", False), (None, True)])
def test_stop_words_option(tmp_path, stop_words, kept):
    train_csv = tmp_path / "train.csv"
    pd.DataFrame({"text": ["this movie is not good", "a very good movie", "not a bad film"] * 4,
                  "label": [0, 1, 1] * 4}).to_csv(train_csv, index=False)
    ds = DSGenerator()
    train_ds = ds.from_csv(train_file=str(train_csv), stop_words=stop_words, ngram_range=(1, 1), ds_max_seq=8).train
    assert ("not" in ds.vocab) == kept
    assert ds.params["stop_words"] == stop_words
    # the ids of "this movie is not good", padded at the end
    ids = train_ds[0][0].tolist()
    words = [ds.vectorizer.index2w[i] for i in ids if i != 0]
    assert words == (["this", "movie", "is", "not", "good"] if kept else ["movie", "good"])


def _write_headerless_csv(path, rows):
    pd.DataFrame(rows, columns=["label", "text"]).to_csv(path, index=False, header=False)


def _headerless_ds(tmp_path, ngram_range=(1, 1), ds_type="TensorDataset"):
    train_rows = [
        (1, "alpha first good movie"),
        (1, "good great film story"),
        (0, "bad terrible film story"),
        (0, "not good bad movie"),
    ] * 3
    test_rows = [(1, "alpha good film"), (0, "bad awful movie")]
    train_csv = tmp_path / "train.csv"
    test_csv = tmp_path / "test.csv"
    _write_headerless_csv(train_csv, train_rows)
    _write_headerless_csv(test_csv, test_rows)
    ds = DSGenerator()
    train_ds, _, test_ds = ds.from_csv(
        train_file=str(train_csv),
        test_file=str(test_csv),
        text_col_idx=1,
        label_col_idx=0,
        header=None,
        ngram_range=ngram_range,
        min_df=1,
        max_features=None,
        stop_words=None,
        ds_max_seq=8,
        ds_type=ds_type,
        val_size=0.0,
    )
    assert len(test_ds) == len(test_rows)
    return ds, train_ds, train_rows, test_rows


def _decoded_words(vectorizer, row):
    return [vectorizer.index2w[i] for i in row.tolist() if i != vectorizer.padding_index]


def _tiny_exam(ds):
    torch.manual_seed(0)
    return EXAM(
        num_classes=ds.num_classes,
        vocabulary_size=ds.vocab_size,
        embedding_size=8,
        region_size=3,
        max_sent_len=8,
        activation_function="relu",
        drop_out=0.0,
    )


def test_ds_generator_headerless_keeps_first_row(tmp_path):
    ds, train_ds, train_rows, test_rows = _headerless_ds(tmp_path)

    assert len(train_ds) == len(train_rows)
    assert ds.y_train.tolist() == [label for label, _ in train_rows]
    assert "alpha" in ds.vocab
    assert _decoded_words(ds.vectorizer, ds.X_train[0]) == ["alpha", "first", "good", "movie"]

    assert ds.y_test.tolist() == [label for label, _ in test_rows]
    assert _decoded_words(ds.vectorizer, ds.X_test[0]) == ["alpha", "good", "film"]


def test_exam_saved_checkpoint_reloaded_prediction_parity(tmp_path):
    ds, _, _, _ = _headerless_ds(tmp_path, ngram_range=(1, 2))
    model = _tiny_exam(ds)
    model.eval()
    predictor = EXAMTextPredictor(model, ds.vectorizer, seq_len=8)

    texts = [
        "Good movie, not bad!",
        "terrible BAD film unseenword",
        "not a good story",
        "one two three four five six seven eight nine ten good movie",
    ]
    expected_scores = predictor.predict_scores(texts)
    expected_prediction = predictor.predict(texts)

    checkpoint_path = tmp_path / "checkpoint_EXAM.pt"
    save_exam_checkpoint(checkpoint_path, model, ds.vectorizer, ds_max_seq=8)

    reloaded = load_exam_checkpoint(checkpoint_path)
    assert reloaded.vectorizer.w2index == ds.vectorizer.w2index
    assert reloaded.vectorizer.index2w == ds.vectorizer.index2w
    assert reloaded.encode(texts).tolist() == predictor.encode(texts).tolist()
    torch.testing.assert_close(reloaded.predict_scores(texts), expected_scores)
    assert reloaded.predict(texts).tolist() == expected_prediction.tolist()

    # The "model" entry stays a plain state_dict for existing weight-only callers.
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    fresh = _tiny_exam(ds)
    fresh.load_state_dict(checkpoint["model"])
    fresh.eval()
    torch.testing.assert_close(fresh(predictor.encode(texts)), expected_scores)


def _article_text(text):
    return text.split(" | ", 1)[-1]


def test_exam_reload_applies_the_cleaner_used_for_cached_text(tmp_path):
    ds, _, _, test_rows = _headerless_ds(tmp_path)
    model = _tiny_exam(ds).eval()
    checkpoint_path = tmp_path / "checkpoint_EXAM.pt"
    save_exam_checkpoint(checkpoint_path, model, ds.vectorizer, raw_preprocess_func=_article_text)

    with pytest.raises(ValueError, match="raw_preprocess_func"):
        load_exam_checkpoint(checkpoint_path)
    predictor = load_exam_checkpoint(checkpoint_path, raw_preprocess_func=_article_text)
    texts = [f"metadata | {text}" for _, text in test_rows]
    encoded = torch.as_tensor(ds.X_test, dtype=torch.long)
    torch.testing.assert_close(predictor.encode(texts), encoded)
    torch.testing.assert_close(predictor.predict_scores(texts), model(encoded))


def test_exam_predictor_with_zero_seq_len_keeps_no_tokens(tmp_path):
    ds, _, _, _ = _headerless_ds(tmp_path)
    model = _tiny_exam(ds).eval()
    predictor = EXAMTextPredictor(model, ds.vectorizer, seq_len=0)
    encoded = predictor.encode(["good movie"])
    assert encoded.shape == (1, 0)
    # Raw text with known tokens must not overflow the one-slot dynamic batch either
    assert predictor.predict_scores(["good movie"]).shape == (1, ds.num_classes)


def _strip_metadata(text, marker):
    return text.split(marker, 1)[-1]


def test_exam_checkpoint_distinguishes_a_partial_cleaner_from_an_absent_one(tmp_path):
    ds, _, _, test_rows = _headerless_ds(tmp_path)
    model = _tiny_exam(ds).eval()
    checkpoint_path = tmp_path / "checkpoint_EXAM.pt"
    cleaner = functools.partial(_strip_metadata, marker=" | ")
    save_exam_checkpoint(checkpoint_path, model, ds.vectorizer, raw_preprocess_func=cleaner)

    # Loading without the cleaner (or with a different one) must fail, as for a named cleaner
    with pytest.raises(ValueError, match="raw_preprocess_func"):
        load_exam_checkpoint(checkpoint_path)
    with pytest.raises(ValueError, match="raw_preprocess_func"):
        load_exam_checkpoint(
            checkpoint_path,
            raw_preprocess_func=functools.partial(_strip_metadata, marker=" >> "),
        )
    predictor = load_exam_checkpoint(checkpoint_path, raw_preprocess_func=cleaner)
    texts = [f"metadata | {text}" for _, text in test_rows]
    encoded = torch.as_tensor(ds.X_test, dtype=torch.long)
    torch.testing.assert_close(predictor.encode(texts), encoded)


def _strip_two(text, marker, count):
    return text.split(marker, count)[-1]


def test_exam_partial_cleaner_identity_ignores_keyword_order(tmp_path):
    ds, _, _, _ = _headerless_ds(tmp_path)
    model = _tiny_exam(ds).eval()
    checkpoint_path = tmp_path / "checkpoint_EXAM.pt"
    save_exam_checkpoint(checkpoint_path, model, ds.vectorizer,
                         raw_preprocess_func=functools.partial(_strip_two, marker=" | ", count=1))
    load_exam_checkpoint(checkpoint_path, raw_preprocess_func=functools.partial(_strip_two, count=1, marker=" | "))
    with pytest.raises(ValueError, match="raw_preprocess_func"):
        load_exam_checkpoint(checkpoint_path,
                             raw_preprocess_func=functools.partial(_strip_two, count=1, marker=" >> "))


def test_exam_dynamic_batches_keep_logits_and_only_embed_batch_width(tmp_path):
    ds, train, _, _ = _headerless_ds(tmp_path, ds_type="SequenceDataset")
    model = _tiny_exam(ds).eval()
    x, _ = train.collate_fn([train[0], train[1]])
    assert x.shape == (2, 4)
    padding = torch.zeros((2, 4), dtype=torch.long)
    expected = model(torch.cat((x, padding), dim=1))
    widths = []
    hook = model.embedding_region.register_forward_pre_hook(lambda module, args: widths.append(args[0].size(1)))
    try:
        torch.testing.assert_close(model(x), expected)
    finally:
        hook.remove()
    assert widths == [4]


def test_bow_conversion_preserves_empty_rows():
    generator = NBSVMDatasetGenerator()
    for matrix in (csr_matrix([[1, 0], [0, 0], [0, 0]]), csr_matrix((3, 2))):
        indices, values = generator._bow2adjlist(matrix)
        assert indices.shape[0] == values.shape[0] == 3


@pytest.mark.filterwarnings("ignore:Sparse CSR tensor support is in beta state")
@pytest.mark.parametrize("padding_idx", [0, 1, 3])
def test_nbsvm_sparse_scores_and_gradients_match_padded_input(padding_idx):
    features = csr_matrix([[1, 0, 2], [0, 0, 0], [1, 1, 1]])
    dataset = NBSVMDatasetGenerator._presence_dataset(features, [0, 1, 0], max_seq=2)
    batch, _ = dataset.collate_fn([dataset[i] for i in range(len(dataset))])
    model = NBSVM(3, 2, np.arange(6).reshape(3, 2), padding_idx=padding_idx)
    ids = torch.arange(3)
    ids += (ids >= padding_idx).long()
    padded = torch.tensor([[ids[0], ids[2], padding_idx],
                           [padding_idx, padding_idx, padding_idx],
                           [ids[0], ids[1], padding_idx]])
    dense_scores = model(padded)
    sparse_scores = model(batch)
    torch.testing.assert_close(sparse_scores, dense_scores)
    dense_grad, = torch.autograd.grad(dense_scores.sum(), model.w.weight)
    sparse_grad, = torch.autograd.grad(sparse_scores.sum(), model.w.weight)
    torch.testing.assert_close(sparse_grad, dense_grad)


@pytest.mark.filterwarnings("ignore:Sparse CSR tensor support is in beta state")
def test_nbsvm_numpy_round_trip_restores_labels_ratios_and_sparse_batches(tmp_path):
    train_csv = tmp_path / "train.csv"
    test_csv = tmp_path / "test.csv"
    pd.DataFrame({"text": ["a b c", "a d", "d e", "e b"], "label": [10, 10, 20, 20]}).to_csv(
        train_csv, index=False
    )
    pd.DataFrame({"text": ["a b", ""], "label": [10, 20]}).to_csv(test_csv, index=False)
    original = NBSVMDatasetGenerator()
    train, _, test = original.from_csv(train_csv, test_file=test_csv, ngram_range=(1, 1), ds_max_seq=1)
    ratios = original.r
    original.to_numpy(tmp_path)
    restored = NBSVMDatasetGenerator()
    restored_train, _, restored_test = restored.from_numpy(
        tmp_path / "train_data_nbsvm.npz", test_data_file=tmp_path / "test_data_nbsvm.npz",
    )
    restored_ratios = restored.r
    np.testing.assert_array_equal(restored.classes_, [10, 20])
    np.testing.assert_allclose(restored_ratios, ratios)
    assert not np.allclose(ratios, 0)
    for before, after in ((train, restored_train), (test, restored_test)):
        x, y = before.collate_fn([before[i] for i in range(len(before))])
        restored_x, restored_y = after.collate_fn([after[i] for i in range(len(after))])
        torch.testing.assert_close(restored_x.to_dense(), x.to_dense())
        torch.testing.assert_close(restored_y, y)

    legacy = tmp_path / "legacy.npz"
    np.savez_compressed(legacy, X=original.X_train, y=original.classes_[original.y_train])
    with pytest.warns(UserWarning, match="legacy archive"):
        legacy_generator = NBSVMDatasetGenerator()
        legacy_train = legacy_generator.from_numpy(legacy).train
    np.testing.assert_allclose(legacy_generator.r, ratios)
    assert legacy_train.collate_fn([legacy_train[0]])[0].layout == torch.sparse_csr


def test_legacy_csr_archive_loads_with_a_warning(tmp_path):
    X = csr_matrix(np.array([[1.0, 0.0, 2.0], [0.0, 3.0, 0.0]]))
    legacy = tmp_path / "legacy.npz"
    np.savez_compressed(legacy, X=X, y=np.array([0, 1]))
    generator = CSRDatasetGenerator()
    with pytest.warns(UserWarning, match="legacy archive"):
        train = generator.from_numpy(legacy).train
    assert len(train) == 2 and (generator.X_train != X).nnz == 0


@pytest.mark.parametrize("generator_class", [CSRDatasetGenerator, DSGenerator, NBSVMDatasetGenerator])
def test_validation_split_is_disjoint_and_vectorizer_fits_only_training(tmp_path, generator_class):
    train_csv = tmp_path / "train.csv"
    test_csv = tmp_path / "test.csv"
    pd.DataFrame({"text": [f"word{i}" for i in range(20)], "label": [0, 1] * 10}).to_csv(train_csv, index=False)
    pd.DataFrame({"text": ["onlytest", None, ""], "label": [1] * 3}).to_csv(test_csv, index=False)
    # The generators split with seed 123 before fitting: replicate that split to know the training rows
    train_texts, val_texts, _, _ = train_test_split(
        [f"word{i}" for i in range(20)], np.array([0, 1] * 10), stratify=np.array([0, 1] * 10),
        test_size=0.2, random_state=123,
    )
    train_ids = {int(text[4:]) for text in train_texts}
    val_ids = {int(text[4:]) for text in val_texts}
    assert train_ids.isdisjoint(val_ids) and train_ids | val_ids == set(range(20))
    generator = generator_class()
    train, val, test = generator.from_csv(
        train_file=train_csv, test_file=test_csv, val_size=0.2, ngram_range=(1, 1), min_df=1,
    )
    assert (len(train), len(test), len(val)) == (16, 3, 4)
    vectorizer = generator.vectorizer
    fitted = vectorizer.vectorizer if generator_class is DSGenerator else vectorizer
    assert len(fitted.vocabulary_) == 16
    # Fitted on exactly the stratified training rows, not e.g. the first 16 CSV rows
    assert set(fitted.vocabulary_) == set(train_texts)
    assert "onlytest" not in fitted.vocabulary_
    np.testing.assert_array_equal(generator.y_test, [1, 1, 1])
    np.testing.assert_array_equal(np.sort(generator.y_val), [0, 0, 1, 1])



@pytest.mark.parametrize("generator_class", [
    CSRDatasetGenerator, DSGenerator, NBSVMDatasetGenerator, NNDatasetGenerator, FastTextDatasetGenerator,
])
@pytest.mark.parametrize("splits, sizes", [
    ({}, [20, None, None]),
    ({"test_file": "test"}, [20, None, 3]),
    ({"val_file": "val"}, [20, 2, None]),
    ({"test_file": "test", "val_file": "val"}, [20, 2, 3]),
])
def test_generators_return_partitions_in_train_val_test_order(tmp_path, generator_class, splits, sizes):
    for name, n in (("train", 20), ("test", 3), ("val", 2)):
        rows = {"text": [f"{name} word{i}" for i in range(n)], "label": [i % 2 for i in range(n)]}
        pd.DataFrame(rows).to_csv(tmp_path / f"{name}.csv", index=False)
    files = {key: tmp_path / f"{name}.csv" for key, name in splits.items()}
    # min_df: the defaults of the TF-IDF generator would prune the whole toy vocabulary
    options = {"min_df": 1} if generator_class is CSRDatasetGenerator else {}
    out = generator_class().from_csv(train_file=tmp_path / "train.csv", val_size=0.0, **files, **options)
    assert isinstance(out, Partitions) and out._fields == ("train", "val", "test")
    assert [None if ds is None else len(ds) for ds in out] == sizes
    assert out.val is out[1] and out.test is out[2]

def test_nn_dataset_generator_tokenizer_roundtrip(tmp_path):
    # NNDatasetGenerator's word tokenizer replaces keras_preprocessing: ids by decreasing frequency
    # (ties by first appearance), num_words cutoff, and a tokenizer.json other readers can load.
    train_csv = tmp_path / "train.csv"
    pd.DataFrame(
        {"text": ["the cat sat", "the dog sat cat", "the bird"] * 4, "label": [0, 1, 0] * 4}
    ).to_csv(train_csv, index=False)
    generator = NNDatasetGenerator()
    train_ds = generator.from_csv(
        train_file=str(train_csv), val_size=0.0, ngram_range=(1, 1), max_features=3, ds_max_seq=4,
    ).train
    assert generator.tokenizer.word_index == {"the": 1, "cat": 2, "sat": 3, "dog": 4, "bird": 5}
    # num_words=3 drops ids >= 3 ("sat") and unknown words
    assert generator.tokenizer.texts_to_sequences(["the cat sat unseen"]) == [[1, 2]]
    assert generator.vocab_size == 3
    assert len(train_ds) == 12

    # keras applied no cutoff for a falsy num_words: max_features=0 keeps every id (regression test)
    no_cutoff = NNDatasetGenerator()
    no_cutoff.from_csv(
        train_file=str(train_csv), val_size=0.0, ngram_range=(1, 1), max_features=0, ds_max_seq=4,
    )
    assert no_cutoff.tokenizer.texts_to_sequences(["the cat sat bird"]) == [[1, 2, 3, 5]]

    generator.to_numpy(tmp_path)
    restored = NNDatasetGenerator()
    train_npz = tmp_path / "train_data_nn.npz"
    restored_ds = restored.from_numpy(train_npz).train
    assert restored.tokenizer.word_index == generator.tokenizer.word_index
    assert restored.vocab == generator.vocab
    np.testing.assert_array_equal(restored.X_train, generator.X_train)
    assert len(restored_ds) == len(train_ds)


@pytest.mark.parametrize("max_features,ngram_range,vocab_size,ngram_ids", [
    # 0 means no cutoff, like None: the bigram gets its own id after the unigrams, size covers every id
    (0, (1, 2), 4, {(1, 2): 3}),
    (0, (1, 1), 3, {}),
    (None, (1, 2), 4, {(1, 2): 3}),
    # A positive cutoff keeps its historical layout: n-grams start at max_features + 1
    (3, (1, 2), 5, {(1, 2): 4}),
])
def test_nn_dataset_generator_max_features_zero_sizes_the_vocabulary(
        tmp_path, max_features, ngram_range, vocab_size, ngram_ids):
    train_csv = tmp_path / "train.csv"
    pd.DataFrame({"text": ["a b"] * 4, "label": [0, 1] * 2}).to_csv(train_csv, index=False)
    generator = NNDatasetGenerator()
    generator.from_csv(
        train_file=str(train_csv), val_size=0.0, ngram_range=ngram_range, max_features=max_features, ds_max_seq=10,
    )
    assert generator.tokenizer.word_index == {"a": 1, "b": 2}
    assert generator.token_indice == ngram_ids
    assert not (set(ngram_ids.values()) & set(generator.tokenizer.word_index.values()))
    assert generator.vocab_size == vocab_size
    assert generator.vocab == {"a": 1, "b": 2}
    emitted = {int(i) for row in generator.X_train for i in row}
    assert emitted == {0, 1, 2} | set(ngram_ids.values())
    assert max(emitted) < generator.vocab_size


def test_encode_batch_offsets_per_example():
    flat, offsets = encode_batch([])
    assert flat.shape == (0,) and offsets.shape == (0,)

    flat, offsets = encode_batch([np.array([], dtype=np.int64)])
    assert flat.shape == (0,) and offsets.tolist() == [0]

    flat, offsets = encode_batch([np.array([1, 2]), np.array([], dtype=np.int64), np.array([3])])
    assert flat.tolist() == [1, 2, 3] and offsets.tolist() == [0, 2, 2]


@pytest.mark.filterwarnings("ignore:Sparse CSR tensor support is in beta state")
def test_sparse_csr_generator_batches_sparse_rows_for_the_linear_model(tmp_path):
    train_csv = tmp_path / "train.csv"
    pd.DataFrame({"text": [f"good movie {i}" if i % 2 else f"bad film {i}" for i in range(20)],
                  "label": ["pos" if i % 2 else "neg" for i in range(20)]}).to_csv(train_csv, index=False)
    dense_train, dense_val, _ = CSRDatasetGenerator().from_csv(train_file=train_csv, val_size=0.2, min_df=1)
    generator = CSRDatasetGenerator(sparse=True)
    sparse_train, sparse_val, _ = generator.from_csv(train_file=train_csv, val_size=0.2, min_df=1)
    assert isinstance(sparse_train, SparseCSRDataset) and isinstance(dense_train, CSRDataset)

    x, y = sparse_train.collate_fn([sparse_train[i] for i in range(len(sparse_train))])
    dense_x = torch.stack([dense_train[i][0] for i in range(len(dense_train))])
    torch.testing.assert_close(x.to_dense(), dense_x)
    assert y.tolist() == [int(dense_train[i][1]) for i in range(len(dense_train))]

    model = SMLinearModel(generator.vocab_size, 2).eval()
    torch.testing.assert_close(model(x), model(dense_x))

    generator.to_numpy(tmp_path / "npz")
    restored = CSRDatasetGenerator(sparse=True).from_numpy(tmp_path / "npz" / "train_data.npz").train
    assert isinstance(restored, SparseCSRDataset)
    torch.testing.assert_close(restored.labels, sparse_train.labels)


@pytest.mark.filterwarnings("ignore:Sparse CSR tensor support is in beta state")
def test_sparse_csr_collate_truncates_extra_trailing_fields_of_longer_items_as_before():
    dataset = SparseCSRDataset(csr_matrix([[1.0, 0.0], [0.0, 2.0]]), [0, 1])
    expected_x, expected_y = dataset.collate_fn([dataset[0], dataset[1]])
    x, y = dataset.collate_fn([dataset[0], (*dataset[1], 99)])
    torch.testing.assert_close(x.to_dense(), expected_x.to_dense())
    assert y.tolist() == expected_y.tolist()


def test_ds_generator_punctuation_tokenizer_matches_between_cache_paths(tmp_path):

    raw_texts = ["I can't! Good film.", "I can go. Bad film!"] * 6
    labels = [1, 0] * 6
    raw_csv = tmp_path / "raw.csv"
    pd.DataFrame({"text": raw_texts, "label": labels}).to_csv(raw_csv, index=False)
    # The preprocessed cache holds the cleaned texts: reading it passes no cleaner to the generator.
    cached_csv = tmp_path / "cached.csv"
    pd.DataFrame({"text": [kimyoon_text_cleaner(t) for t in raw_texts], "label": labels}).to_csv(
        cached_csv, index=False)

    direct = DSGenerator()
    _, _, _ = direct.from_csv(
        train_file=str(raw_csv), preprocess_func=kimyoon_text_cleaner, preprocess_ncore=1,
        punctuation_tokenizer=True, ngram_range=(1, 1), min_df=1, max_features=None,
        stop_words=None, ds_max_seq=16, val_size=0.0,
    )
    cached = DSGenerator()
    _, _, _ = cached.from_csv(
        train_file=str(cached_csv), preprocess_func=None, punctuation_tokenizer=True,
        ngram_range=(1, 1), min_df=1, max_features=None, stop_words=None, ds_max_seq=16, val_size=0.0,
    )
    assert direct.vectorizer.index2w == cached.vectorizer.index2w
    np.testing.assert_array_equal(direct.X_train, cached.X_train)
    assert "!" in direct.vocab and direct.params["punctuation_tokenizer"] is True

    # Neighbouring legacy behaviour: without the pin, the cleaner still selects the default tokenizer.
    legacy = DSGenerator()
    legacy.from_csv(
        train_file=str(raw_csv), preprocess_func=kimyoon_text_cleaner, preprocess_ncore=1,
        ngram_range=(1, 1), min_df=1, max_features=None, stop_words=None, ds_max_seq=16, val_size=0.0,
    )
    assert "!" not in legacy.vocab


def test_exam_checkpoint_records_the_punctuation_tokenizer_choice(tmp_path):

    train_csv = tmp_path / "train.csv"
    pd.DataFrame({"text": ["I can't! Good film.", "I can go. Bad film!"] * 6,
                  "label": [1, 0] * 6}).to_csv(train_csv, index=False)
    ds = DSGenerator()
    ds.from_csv(
        train_file=str(train_csv), preprocess_func=kimyoon_text_cleaner, preprocess_ncore=1,
        punctuation_tokenizer=True, ngram_range=(1, 1), min_df=1, max_features=None,
        stop_words=None, ds_max_seq=16, val_size=0.0,
    )
    model = _tiny_exam(ds).eval()
    checkpoint_path = tmp_path / "checkpoint_EXAM.pt"
    save_exam_checkpoint(checkpoint_path, model, ds.vectorizer, ds_max_seq=16)

    # Reloading supplies the same cleaner; the recorded tokenizer choice must survive the round trip,
    # or the reloaded vectorizer would rebuild the vocabulary with the default tokenizer.
    reloaded = load_exam_checkpoint(checkpoint_path, preprocess_func=kimyoon_text_cleaner)
    assert reloaded.vectorizer.punctuation_tokenizer is True
    assert reloaded.vectorizer.index2w == ds.vectorizer.index2w
    texts = ["I can't! Good film."]
    assert reloaded.encode(texts).tolist() == EXAMTextPredictor(
        model, ds.vectorizer, seq_len=16, raw_preprocess_func=None
    ).encode(texts).tolist()


def test_ds_generator_bucketing_option(tmp_path):
    train_csv = tmp_path / "train.csv"
    texts = ["word " * (i % 7 + 1) + "end" for i in range(30)]
    pd.DataFrame({"text": texts, "label": [i % 2 for i in range(30)]}).to_csv(train_csv, index=False)
    kwargs = dict(train_file=train_csv, ds_type="SequenceDataset", stop_words=None, min_df=1, ngram_range=(1, 1))
    assert DSGenerator().from_csv(**kwargs).train.batch_sampler(8, shuffle=False) is None
    assert DSGenerator().from_csv(bucket=True, **kwargs).train.batch_sampler(8, shuffle=False) is not None


def test_ds_generator_from_csv_keeps_global_numpy_rng_and_is_deterministic(tmp_path):
    train_csv = tmp_path / "train.csv"
    test_csv = tmp_path / "test.csv"
    texts = ["good great movie fun", "bad awful movie dull"] * 10
    pd.DataFrame({"text": texts, "label": [1, 0] * 10}).to_csv(train_csv, index=False)
    pd.DataFrame({"text": ["good fun movie", "bad dull film"], "label": [1, 0]}).to_csv(test_csv, index=False)
    kwargs = dict(
        train_file=str(train_csv), test_file=str(test_csv), val_size=0.25, ngram_range=(1, 2),
        min_df=1, max_features=None, stop_words=None, ds_max_seq=10,
    )

    # A state no seed(self.seed) of the generator under test (456) could produce, advanced by a draw
    saved_state = np.random.get_state()
    try:
        np.random.seed(2024)
        np.random.rand(3)
        before = np.random.get_state()
        first = DSGenerator(seed=456)
        first_parts = first.from_csv(**kwargs)
        after = np.random.get_state()
        assert after[0] == before[0]
        np.testing.assert_array_equal(after[1], before[1])
        assert after[2:] == before[2:]

        second = DSGenerator(seed=456)
        second_parts = second.from_csv(**kwargs)
        after_second = np.random.get_state()
        assert after_second[0] == before[0]
        np.testing.assert_array_equal(after_second[1], before[1])
        assert after_second[2:] == before[2:]

        # The seed must actually control the split: another seed gives another validation partition
        # (comparing only the two seed=456 runs above would also pass if the split ignored the seed).
        third = DSGenerator(seed=457)
        third_parts = third.from_csv(**kwargs)
        after_third = np.random.get_state()
        assert after_third[0] == before[0]
        np.testing.assert_array_equal(after_third[1], before[1])
        assert after_third[2:] == before[2:]
    finally:
        np.random.set_state(saved_state)

    assert [len(part) for part in first_parts] == [len(part) for part in second_parts] == [15, 5, 2]
    assert [len(part) for part in third_parts] == [15, 5, 2]
    assert not np.array_equal(first.X_val, third.X_val)
    assert first.vocab == second.vocab
    assert first.vectorizer.index2w == second.vectorizer.index2w
    np.testing.assert_array_equal(first.classes_, second.classes_)
    for split in ("train", "val", "test"):
        np.testing.assert_array_equal(getattr(first, f"X_{split}"), getattr(second, f"X_{split}"))
        np.testing.assert_array_equal(getattr(first, f"y_{split}"), getattr(second, f"y_{split}"))
