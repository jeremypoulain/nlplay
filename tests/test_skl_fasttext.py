from pathlib import Path

import numpy as np
import pytest
from sklearn.base import clone, is_classifier
from sklearn.exceptions import NotFittedError

from nlplay.models.pytorch.calibration import calibration_metrics
from nlplay.models.sklearn.classifiers.skl_fasttext import FastTextClassifier


def _corpus(labels):
    words = {labels[0]: "great fun superb lovely", labels[1]: "awful boring dull bad", labels[2]: "plain average okay"}
    rng = np.random.default_rng(0)
    y = [labels[i] for i in rng.integers(0, 3, 300)]
    X = [" ".join(rng.choice(words[cls].split(), 4)) for cls in y]
    return X, np.array(y)


@pytest.mark.parametrize("labels", [[2, 0, 1], ["pos", "neg", "neutral"]])
def test_probabilities_are_aligned_with_classes(labels, tmp_path):
    pytest.importorskip("fasttext")  # optional extra (nlplay-ml[fasttext]), imported lazily by the classifier
    X, y = _corpus(labels)
    clf = FastTextClassifier(epoch=20, lr=0.5, thread=1, bucket=1000, verbose=0).fit(X, y)
    assert list(clf.classes_) == sorted(labels) and clf.classes_.dtype == y.dtype

    y_pred, proba = clf.predict(X), clf.predict_proba(X)
    assert y_pred.dtype == y.dtype and clf.score(X, y) > 0.9
    assert proba.shape == (len(X), 3)
    assert np.allclose(proba.sum(axis=1), 1, atol=1e-3)
    assert np.array_equal(clf.classes_[proba.argmax(axis=1)], y_pred)
    assert calibration_metrics(y, proba, classes=clf.classes_)["accuracy"] > 0.9

    path = tmp_path / "model.bin"
    clf.save_model(str(path), compress=False)
    loaded = FastTextClassifier(verbose=0)
    loaded.load_model(str(path))
    assert np.allclose(loaded.predict_proba(X), proba)


def test_fasttext_compressed_round_trip_preserves_labels_and_text_handling(tmp_path):
    pytest.importorskip("fasttext")  # optional extra (nlplay-ml[fasttext]), imported lazily by the classifier
    wrapper = FastTextClassifier(label="TAG_", dim=8, bucket=1000, thread=1, verbose=0)
    assert is_classifier(wrapper)
    with pytest.raises(NotFittedError):
        wrapper.predict(["hello"])
    X = [("good", "TAG_literal"), "bad\nnews"] * 20
    labels = np.array([2, 10] * 20, dtype=np.int16)
    with pytest.raises(ValueError, match="inconsistent numbers"):
        wrapper.fit(X, labels[:-1])
    wrapper.fit(X, labels)
    assert wrapper.predict([]).shape == (0,)
    assert wrapper.predict_proba([]).shape == (0, 2)

    with np.errstate(divide="ignore"):
        np.testing.assert_allclose(wrapper.predict_log_proba(X), np.log(wrapper.predict_proba(X)))
    assert wrapper.__sklearn_tags__().input_tags.string

    path = tmp_path / "model.bin.gz"
    wrapper.save_model(path)
    restored = FastTextClassifier.load(path, verbose=0)
    assert restored.verbose == 0
    assert restored.classes_.dtype == labels.dtype
    np.testing.assert_array_equal(restored.classes_, [2, 10])
    np.testing.assert_array_equal(restored.predict(X), wrapper.predict(X))
    np.testing.assert_allclose(restored.predict_proba(X), wrapper.predict_proba(X))

    candidate = clone(FastTextClassifier(ft_pretrained_vec_path=tmp_path / "vectors.vec"))
    assert candidate.ft_pretrained_vec_path == tmp_path / "vectors.vec"


def test_fasttext_fit_cleans_up_its_corpus(monkeypatch):
    wrapper = FastTextClassifier(thread=1)
    paths = []

    def fail(path):
        paths.append(path)
        assert path.is_file()
        raise RuntimeError("native training failed")

    monkeypatch.setattr(wrapper, "_train", fail)
    with pytest.raises(RuntimeError, match="native training failed"):
        wrapper.fit(["first", "second"], ["two words", "other label"])
    assert not paths[0].exists()


def _tiny_fasttext(**kwargs):
    X = ["good great fun lovely superb awesome"] * 10 + ["bad awful dull boring terrible horrible"] * 10
    y = np.array([0] * 10 + [1] * 10)
    params = {"epoch": 5, "lr": 0.5, "thread": 1, "bucket": 1000, "verbose": 0, "dim": 10}
    return FastTextClassifier(**{**params, **kwargs}).fit(X, y), X, y


def test_save_model_writes_exactly_the_requested_path_and_returns_it(tmp_path):
    pytest.importorskip("fasttext")
    clf, X, _ = _tiny_fasttext()

    destination = tmp_path / "m.bin"  # no .gz suffix: the compressed model lands exactly here
    returned = clf.save_model(str(destination))
    assert Path(returned) == destination
    assert destination.read_bytes()[:2] == b"\x1f\x8b"
    assert Path(str(destination) + ".labels.json").is_file()
    loaded = FastTextClassifier.load(destination, verbose=0)
    np.testing.assert_allclose(loaded.predict_proba(X), clf.predict_proba(X))

    # An explicit path, uncompressed or quantized, round-trips as before.
    plain = tmp_path / "plain.bin"
    clf.save_model(plain, compress=False)
    np.testing.assert_allclose(FastTextClassifier.load(plain, verbose=0).predict_proba(X), clf.predict_proba(X))
    quantized = tmp_path / "quantized.bin"
    clf.save_model(quantized, quantize=True, compress=False)
    np.testing.assert_array_equal(FastTextClassifier.load(quantized, verbose=0).predict(X), clf.predict(X))


def test_save_model_rejects_a_truncated_native_write_and_keeps_the_old_model(tmp_path):
    pytest.importorskip("fasttext")
    clf, X, _ = _tiny_fasttext()
    destination = tmp_path / "m.bin"
    clf.save_model(destination, compress=False)
    good_model, good_sidecar = destination.read_bytes(), Path(str(destination) + ".labels.json").read_bytes()

    def truncated(path):
        Path(path).write_bytes(good_model[:100])

    clf._model.save_model = truncated
    try:
        with pytest.raises(OSError, match="expected"):
            clf.save_model(destination, compress=False)
        with pytest.raises(OSError, match="expected"):
            clf.save_model(destination, quantize=True, compress=False)
    finally:
        del clf._model.save_model
    assert destination.read_bytes() == good_model
    assert Path(str(destination) + ".labels.json").read_bytes() == good_sidecar
    np.testing.assert_allclose(
        FastTextClassifier.load(destination, verbose=0).predict_proba(X), clf.predict_proba(X)
    )
    # A well-formed save after restoring the writer replaces the model normally.
    clf.save_model(destination, compress=False)
    assert destination.read_bytes() == good_model


def test_save_model_failure_publishing_either_file_rolls_back(tmp_path):
    pytest.importorskip("fasttext")
    clf, _, _ = _tiny_fasttext()
    destination = tmp_path / "m.bin"
    clf.save_model(destination, compress=False)
    good_sidecar = Path(str(destination) + ".labels.json").read_bytes()
    # Put a different (older) model at the destination, so replacing it would be visible.
    other = FastTextClassifier(
        epoch=5, lr=0.5, thread=1, bucket=1000, verbose=0, dim=5,
    ).fit(["unrelated words here now"] * 5 + ["completely different tokens"] * 5, [3] * 5 + [7] * 5)
    other.save_model(destination, compress=False)
    good_model = destination.read_bytes()
    sidecar = Path(str(destination) + ".labels.json")

    # The sidecar path is a directory: publishing it fails before the model is touched.
    sidecar.unlink()
    sidecar.mkdir()
    with pytest.raises(IsADirectoryError):
        clf.save_model(destination, compress=False)
    assert destination.read_bytes() == good_model
    sidecar.rmdir()

    # The model path is a directory: the sidecar is published first, then rolled back.
    model_dir = tmp_path / "dir.bin"
    model_dir.mkdir()
    Path(str(model_dir) + ".labels.json").write_bytes(good_sidecar)
    with pytest.raises(IsADirectoryError):
        clf.save_model(model_dir, compress=False)
    assert Path(str(model_dir) + ".labels.json").read_bytes() == good_sidecar
    assert model_dir.is_dir()


def test_label_prefix_must_not_be_the_end_of_sentence_token():
    clf = FastTextClassifier(label="</s>", thread=1, verbose=0)
    with pytest.raises(ValueError, match="end-of-sentence"):
        clf.fit(["good", "bad"], [0, 1])


def test_literal_end_of_sentence_and_default_prefix_tokens_survive_a_round_trip(tmp_path):
    pytest.importorskip("fasttext")
    # The classes differ only in the word after a literal </s>: escaping it (instead of letting the
    # native tokenizer end the document there) is what keeps the documents distinguishable.
    X = ["common </s> apple"] * 15 + ["common </s> berry"] * 15
    y = np.array([0] * 15 + [1] * 15)
    clf = FastTextClassifier(
        label="_TAG_", epoch=20, lr=0.5, thread=1, bucket=1000, verbose=0, dim=10,
        wordNgrams=1, minn=2, maxn=4,
    ).fit(X, y)
    np.testing.assert_array_equal(clf.predict(X), y)
    proba_before = clf.predict_proba(["__label__unseen apple", "__label__unseen berry"])
    prediction_before = clf.predict(["__label__unseen"])

    path = tmp_path / "m.bin"
    clf.save_model(path, compress=False)
    loaded = FastTextClassifier.load(path, verbose=0)
    np.testing.assert_array_equal(loaded.predict(X), y)
    # A token starting with the native default prefix is an ordinary word before and after the save,
    # although the saved native model reverts to that default prefix.
    np.testing.assert_allclose(loaded.predict_proba(["__label__unseen apple", "__label__unseen berry"]), proba_before)
    np.testing.assert_array_equal(loaded.predict(["__label__unseen"]), prediction_before)


def test_document_without_native_prediction_gets_a_uniform_row():
    pytest.importorskip("fasttext")
    clf = FastTextClassifier(
        minCount=3, wordNgrams=1, minn=0, maxn=0, epoch=25, lr=0.5, thread=1, verbose=0, dim=10, bucket=1000,
    ).fit(["apple apple apple", "berry berry berry"], [0, 1])
    proba = clf.predict_proba(["apple", "somenovelword", "berry"])
    np.testing.assert_allclose(proba[1], [0.5, 0.5])
    np.testing.assert_allclose(clf.predict_log_proba(["somenovelword"])[0], np.log([0.5, 0.5]))
    # predict takes the corresponding (first) class, normal rows are untouched.
    np.testing.assert_array_equal(clf.predict(["apple", "somenovelword", "berry"]), [0, 0, 1])
    assert proba[0, 0] > 0.9 and proba[2, 1] > 0.9
    assert clf.predict([]).shape == (0,) and clf.predict_proba([]).shape == (0, 2)


def test_predict_proba_no_longer_takes_native_selection_arguments():
    clf = FastTextClassifier()
    for kwargs in ({"k_best": 2}, {"threshold": 0.1}, {"order_by_confidence": False}):
        with pytest.raises(TypeError):
            clf.predict_proba(["x"], **kwargs)


