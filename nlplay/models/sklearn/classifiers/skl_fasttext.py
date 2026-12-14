"""
Title   : Bag of Tricks for Efficient Text Classification
Author  : Joulin, Armand and Grave, Edouard and Bojanowski, Piotr and Mikolov, Tomas
Papers  : https://arxiv.org/abs/1607.01759

A scikit-learn wrapper for Facebook FastText python interface
Inspired by work from :
Author: Evgenii Nikitin <e.nikitin@nyu.edu>
Github : https://github.com/crazyfrogspb/RedditScore
Copyright (c) 2018 Evgenii Nikitin. All rights reserved.
This work is licensed under the terms of the MIT license.
"""
import gzip
import json
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
from joblib import cpu_count
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.multiclass import unique_labels
from sklearn.utils.validation import check_consistent_length, check_is_fitted, column_or_1d


def _fasttext():
    # fastText is optional: it is only published as a source distribution on PyPI and often needs the
    # build workaround documented in docs/fasttext.md, so it is the nlplay[fasttext] extra, imported lazily
    # here like the other optional dependencies (see nlplay.experiments.tuning._optuna).
    try:
        import fasttext
    except ImportError as error:
        raise ImportError(
            'FastTextClassifier requires fasttext: pip install "nlplay[fasttext]" '
            "(its source build may need the CXXFLAGS workaround, see https://github.com/jeremypoulain/nlplay/blob/master/docs/fasttext.md)"
        ) from error
    return fasttext


def _fasttext_pybind():
    # The pybind submodule of the same optional fastText install, through the same lazy boundary so
    # a missing install names the nlplay[fasttext] extra here too (see HashedFastText.from_fasttext)
    _fasttext()
    try:
        import fasttext_pybind
    except ImportError as error:
        raise ImportError(
            'FastText conversion requires fasttext: pip install "nlplay[fasttext]" '
            "(its source build may need the CXXFLAGS workaround, see https://github.com/jeremypoulain/nlplay/blob/master/docs/fasttext.md)"
        ) from error
    return fasttext_pybind


class FastTextClassifier(ClassifierMixin, BaseEstimator):
    def __init__(
        self,
        lr=0.1,
        dim=100,
        ws=5,
        epoch=5,
        minCount=1,
        minCountLabel=0,
        minn=0,
        maxn=0,
        neg=5,
        wordNgrams=2,
        loss="softmax",
        bucket=2000000,
        thread=None,
        lrUpdateRate=100,
        t=1e-4,
        label="__label__",
        verbose=2,
        ft_pretrained_vec_path=None,
        ft_tmp_model_name="ft_tmp_model",
    ):
        self.lr = lr
        self.dim = dim
        self.ws = ws
        self.epoch = epoch
        self.minCount = minCount
        self.minCountLabel = minCountLabel
        self.minn = minn
        self.maxn = maxn
        self.neg = neg
        self.wordNgrams = wordNgrams
        self.loss = loss
        self.bucket = bucket
        self.thread = thread
        self.lrUpdateRate = lrUpdateRate
        self.t = t
        self.label = label
        self.verbose = verbose

        self.ft_pretrained_vec_path = ft_pretrained_vec_path
        self.ft_tmp_model_name = ft_tmp_model_name

        self._model = None

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        # Documents (strings or sequences of tokens), not numeric arrays
        tags.input_tags.two_d_array = False
        tags.input_tags.string = True
        return tags

    @property
    def label_dict(self):
        check_is_fitted(self, "classes_")
        return {label: index for index, label in enumerate(self._model.labels)}

    @staticmethod
    def _docs(X):
        if isinstance(X, str):
            raise ValueError("X must be an iterable of documents")
        documents = []
        for doc in X:
            if isinstance(doc, (list, tuple, np.ndarray)):
                doc = " ".join(doc)
            if not isinstance(doc, str):
                raise ValueError("X must contain strings or sequences of tokens")
            documents.append(" ".join(doc.replace("\0", " ").split()))
        return documents

    @staticmethod
    def _escape_label_tokens(documents, prefix):
        # fastText interprets any token beginning with the label prefix as metadata.
        escape = "~" if prefix.startswith("_") else "_"
        return [" ".join(escape + token if token.startswith((prefix, escape)) else token
                         for token in doc.split()) for doc in documents]

    def _train(self, path):
        threads = max(1, cpu_count() - 1) if self.thread is None else self.thread
        if not isinstance(threads, (int, np.integer)) or threads < 1:
            raise ValueError("thread must be a positive integer or None")
        return _fasttext().train_supervised(
            os.fspath(path),
            lr=self.lr,
            dim=self.dim,
            ws=self.ws,
            epoch=self.epoch,
            minCount=self.minCount,
            minCountLabel=self.minCountLabel,
            minn=self.minn,
            maxn=self.maxn,
            neg=self.neg,
            wordNgrams=self.wordNgrams,
            loss=self.loss,
            bucket=self.bucket,
            thread=int(threads),
            lrUpdateRate=self.lrUpdateRate,
            t=self.t,
            label=self.label,
            verbose=self.verbose,
            pretrainedVectors=os.fspath(self.ft_pretrained_vec_path) if self.ft_pretrained_vec_path else "",
        )

    def fit(self, X=None, y=None, tmp_file_path=None):
        """Fit from documents and labels or from a fastText-format corpus."""
        if not self.label or any(char.isspace() or char == "\0" for char in self.label):
            raise ValueError("label must be a nonempty prefix without whitespace")
        encode_labels = tmp_file_path is None
        if encode_labels:
            if X is None or y is None:
                raise ValueError("Must provide X and y or a fastText-formatted file")
            documents = self._docs(X)
            targets = column_or_1d(y)
            check_consistent_length(documents, targets)
            classes = unique_labels(targets)
            if not len(classes):
                raise ValueError("At least one labelled document is required")
            indices = np.searchsorted(classes, targets)
            documents = self._escape_label_tokens(documents, self.label)
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "train.txt"
                with path.open("w", encoding="utf-8") as corpus:
                    for text, index in zip(documents, indices):
                        corpus.write(f"{self.label}{index} {text}\n")
                model = self._train(path)
        else:
            classes = unique_labels(y) if y is not None else None
            model = self._train(tmp_file_path)
        self._set_model(model, self.label, classes, encode_labels)
        return self

    def _set_model(self, model, prefix, classes=None, encode_labels=False):
        labels = list(model.labels)
        if not labels or any(not label.startswith(prefix) for label in labels):
            raise ValueError(f"No valid fastText labels found for prefix {prefix!r}")
        if classes is None:
            classes = np.array(sorted(label[len(prefix):] for label in labels))
        native_classes = range(len(classes)) if encode_labels else classes
        indices = {prefix + str(label): index for index, label in enumerate(native_classes)}
        if not all(label in indices for label in labels):
            raise ValueError("Native fastText labels do not match the supplied classes")
        self._model = model
        self.classes_ = classes
        self._label_prefix = prefix
        self._encode_labels = encode_labels
        self._class_index = {label: indices[label] for label in labels}

    def _predict_native(self, X, k):
        check_is_fitted(self, "classes_")
        documents = self._docs(X)
        if self._encode_labels:
            documents = self._escape_label_tokens(documents, self._label_prefix)
        return self._model.predict(documents, k=k) if documents else ([], [])

    def predict(self, X):
        """Predicted classes, of the type of classes_."""
        labels, _ = self._predict_native(X, k=1)
        return self.classes_[[self._class_index[row[0]] for row in labels]]

    def predict_proba(self, X):
        """Class probabilities in classes_ order. With OVA, probabilities are independent."""
        labels, probs = self._predict_native(X, k=-1)
        proba = np.zeros((len(labels), len(self.classes_)))
        for row, (doc_labels, doc_probs) in enumerate(zip(labels, probs)):
            proba[row, [self._class_index[label] for label in doc_labels]] = doc_probs
        return proba

    def predict_log_proba(self, X):
        """Log of predict_proba, -inf for the classes of zero probability."""
        with np.errstate(divide="ignore"):
            return np.log(self.predict_proba(X))

    def save_model(self, model_path: str, quantize: bool = False, compress: bool = True):
        """Save the native model and a JSON sidecar carrying the original label mapping."""
        check_is_fitted(self, "classes_")
        destination = Path(model_path)
        if compress and destination.suffix != ".gz":
            destination = destination.with_suffix(destination.suffix + ".gz")
        metadata = {
            "classes": self.classes_.tolist(),
            "dtype": self.classes_.dtype.str,
            "prefix": self._label_prefix,
            "encode_labels": self._encode_labels,
        }
        with tempfile.TemporaryDirectory(dir=destination.parent) as directory:
            directory = Path(directory)
            native = directory / "native.bin"
            self._model.save_model(str(native))
            if quantize:
                model = _fasttext().load_model(str(native))
                model.quantize()
                model.save_model(str(native))
            artifact = native
            if compress:
                artifact = directory / "model.gz"
                with native.open("rb") as source, gzip.open(artifact, "wb") as target:
                    shutil.copyfileobj(source, target)
            sidecar = directory / "labels.json"
            sidecar.write_text(json.dumps(metadata, ensure_ascii=False), encoding="utf-8")
            os.replace(artifact, destination)
            os.replace(sidecar, str(destination) + ".labels.json")

    @classmethod
    def load(cls, model_path: str, **params):
        """
        A FastTextClassifier(**params) holding a saved model, see load_model; label must be passed when the model
        uses a custom prefix and has no labels.json sidecar.
        """
        return cls(**params).load_model(model_path)

    def load_model(self, model_path: str):
        """Load a native fastText model, restoring the original classes if a sidecar is available."""
        path = Path(model_path)
        with path.open("rb") as source:
            compressed = source.read(2) == b"\x1f\x8b"
        if compressed:
            with tempfile.TemporaryDirectory() as directory:
                native = Path(directory) / "native.bin"
                with gzip.open(path, "rb") as source, native.open("wb") as target:
                    shutil.copyfileobj(source, target)
                model = _fasttext().load_model(str(native))
        else:
            model = _fasttext().load_model(str(path))
        sidecar = Path(str(path) + ".labels.json")
        if sidecar.is_file():
            metadata = json.loads(sidecar.read_text(encoding="utf-8"))
            classes = np.asarray(metadata["classes"], dtype=metadata["dtype"])
            self._set_model(model, metadata["prefix"], classes, metadata["encode_labels"])
        else:
            # The native format does not always persist custom prefixes.
            self._set_model(model, self.label)
        return self
