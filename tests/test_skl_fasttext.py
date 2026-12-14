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
    pytest.importorskip("fasttext")  # optional extra (nlplay[fasttext]), imported lazily by the classifier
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
    pytest.importorskip("fasttext")  # optional extra (nlplay[fasttext]), imported lazily by the classifier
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
