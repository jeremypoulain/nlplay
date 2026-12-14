import numpy as np
import pandas as pd
import pytest
import torch
from scipy.sparse import csr_matrix

from nlplay.models.pytorch.classifiers.exam import (
    EXAM,
    EXAMTextPredictor,
    load_exam_checkpoint,
    save_exam_checkpoint,
)
from nlplay.models.pytorch.classifiers.nbsvm import NBSVM
from nlplay.models.pytorch.dataset import (
    CSRDatasetGenerator,
    DSGenerator,
    NBSVMDatasetGenerator,
)


@pytest.mark.parametrize("stop_words, kept", [("english", False), (None, True)])
def test_stop_words_option(tmp_path, stop_words, kept):
    train_csv = tmp_path / "train.csv"
    pd.DataFrame({"text": ["this movie is not good", "a very good movie", "not a bad film"] * 4,
                  "label": [0, 1, 1] * 4}).to_csv(train_csv, index=False)
    ds = DSGenerator()
    train_ds = ds.from_csv(train_file=str(train_csv), stop_words=stop_words, ngram_range=(1, 1), ds_max_seq=8)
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
    train_ds = ds.from_csv(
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
    ratios, train, test = original.from_csv(train_csv, test_csv, ngram_range=(1, 1), ds_max_seq=1)
    original.to_numpy(tmp_path)
    restored = NBSVMDatasetGenerator()
    restored_ratios, restored_train, restored_test = restored.from_numpy(
        tmp_path / "train_data_nbsvm.npz", tmp_path / "test_data_nbsvm.npz",
    )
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
    legacy_ratios, legacy_train = NBSVMDatasetGenerator().from_numpy(legacy)
    np.testing.assert_allclose(legacy_ratios, ratios)
    assert legacy_train.collate_fn([legacy_train[0]])[0].layout == torch.sparse_csr


@pytest.mark.parametrize("generator_class", [CSRDatasetGenerator, DSGenerator, NBSVMDatasetGenerator])
def test_validation_split_is_disjoint_and_vectorizer_fits_only_training(tmp_path, generator_class):
    train_csv = tmp_path / "train.csv"
    test_csv = tmp_path / "test.csv"
    pd.DataFrame({"text": [f"word{i}" for i in range(20)], "label": [0, 1] * 10}).to_csv(train_csv, index=False)
    pd.DataFrame({"text": ["onlytest", None, ""], "label": [1] * 3}).to_csv(test_csv, index=False)
    generator = generator_class()
    train, test, val = generator.from_csv(
        train_file=train_csv, test_file=test_csv, val_size=0.2, ngram_range=(1, 1), min_df=1,
    )[-3:]
    assert (len(train), len(test), len(val)) == (16, 3, 4)
    vectorizer = generator.vectorizer
    fitted = vectorizer.vectorizer if generator_class is DSGenerator else vectorizer
    assert len(fitted.vocabulary_) == 16
    assert "onlytest" not in fitted.vocabulary_
    np.testing.assert_array_equal(generator.y_test, [1, 1, 1])
    np.testing.assert_array_equal(np.sort(generator.y_val), [0, 0, 1, 1])
