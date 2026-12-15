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
import mmap
import os
import shutil
import signal
import struct
import tempfile
import threading
from importlib import metadata
from pathlib import Path

import numpy as np
from joblib import cpu_count
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.multiclass import unique_labels
from sklearn.utils.validation import check_consistent_length, check_is_fitted, column_or_1d


def _fasttext():
    # fastText is optional: it is only published as a source distribution on PyPI and often needs the
    # build workaround documented in docs/fasttext.md, so it is the nlplay-ml[fasttext] extra, imported lazily
    # here like the other optional dependencies (see nlplay.experiments.tuning._optuna).
    try:
        import fasttext
    except ImportError as error:
        raise ImportError(
            'FastTextClassifier requires fasttext: pip install "nlplay-ml[fasttext]" '
            "(its source build may need the CXXFLAGS workaround, see https://github.com/jeremypoulain/nlplay/blob/master/docs/fasttext.md)"
        ) from error
    return fasttext


def _fasttext_pybind():
    # The pybind submodule of the same optional fastText install, through the same lazy boundary so
    # a missing install names the nlplay-ml[fasttext] extra here too (see HashedFastText.from_fasttext)
    _fasttext()
    try:
        import fasttext_pybind
    except ImportError as error:
        raise ImportError(
            'FastText conversion requires fasttext: pip install "nlplay-ml[fasttext]" '
            "(its source build may need the CXXFLAGS workaround, see https://github.com/jeremypoulain/nlplay/blob/master/docs/fasttext.md)"
        ) from error
    return fasttext_pybind


def _is_quantized(model) -> bool:
    try:
        return bool(model.is_quantized())
    except Exception:
        return False


def _expected_native_size(model, quantized: bool):
    """
    Size in bytes of the .bin file fastText 0.9.2 writes for this model, or None when no such size can
    be derived in memory (a layout the formula below does not cover such as qout/qnorm, a quantized
    input matrix that fastText 0.9.2 does not expose, or words that do not decode as UTF-8); the caller
    then falls back to parsing the staged file (see _check_staged_native_file), which itself skips
    other fastText versions whose layout may differ. The native writer reports no error when a write
    fails (e.g. a file-size limit), so comparing the staged file size with the expected value is what
    detects a truncated save before anything is published.
    """
    try:
        if metadata.version("fasttext") != "0.9.2":
            return None
    except metadata.PackageNotFoundError:
        return None
    try:
        words = model.get_words()
        labels = list(model.labels)
        dim = int(model.get_dimension())
        # The native buffers' shapes: get_input_matrix() would copy the whole matrix (about 800 MB
        # with the default bucket and dim) only to read its shape. A model loaded already quantized
        # has no dense input matrix: getInputMatrix raises and the caller falls back to the staged
        # file check, see the docstring.
        in_rows, in_cols = memoryview(model.f.getInputMatrix()).shape
        out_rows, out_cols = memoryview(model.f.getOutputMatrix()).shape
        args = model.f.getArgs()
        if quantized and _is_quantized(model) and (bool(args.qout) or bool(args.qnorm)):
            return None
        if in_cols != dim or out_cols != dim or out_rows != len(labels):
            return None
        dsub = int(args.dsub) if quantized else 2
        if quantized and dsub <= 0:
            return None
        # magic+version (8) + args (56) + dictionary header (28), then per word/label: string + NUL,
        # int64 count and a type byte.
        dictionary_bytes = sum(len(word.encode("utf-8")) + 1 + 8 + 1 for word in [*words, *labels])
    except Exception:
        return None
    total = 92 + dictionary_bytes
    total += 1  # quantized flag byte before the input matrix
    if quantized:
        # qnorm byte, (rows, cols) header, codes size + codes, quantizer params, 256*dim centroids.
        total += 1 + 16 + 4 + in_rows * (-(-dim // dsub)) + 16 + 256 * dim * 4
    else:
        total += 16 + in_rows * in_cols * 4
    total += 1  # quantized-output flag byte before the output matrix
    total += 16 + out_rows * out_cols * 4
    return total


def _check_native_file(path, expected):
    """Raise OSError when the staged native file is not exactly the expected size (prune entries included)."""
    if expected is None:
        return
    path = Path(path)
    actual = path.stat().st_size
    if actual >= 92:
        with path.open("rb") as staged:
            staged.seek(84)
            prune_size = struct.unpack("<q", staged.read(8))[0]
        if prune_size > 0:
            expected += 8 * prune_size
    if actual != expected:
        raise OSError(
            f"fastText native save wrote {actual} bytes, expected {expected}; refusing to publish it"
        )


def _staged_native_expected_size(path):
    """
    Expected size of a staged fastText 0.9.2 file, parsed from the file itself: the 92-byte header,
    the dictionary entries and prune pairs, then the input and output matrices (dense or quantized,
    with the norm quantizer of a qnorm model). A model loaded already quantized exposes neither its
    input rows nor its qnorm flag to Python, but the staged file carries both in its matrix headers,
    so its completeness can be checked without the in-memory matrices. The byte before the output
    matrix is fastText's qout flag: the output is stored quantized only when that flag and the
    input quantized flag are both set, so a dense input keeps the dense output layout even with
    qout set. Raises OSError when the file ends inside the layout or a header value is inconsistent
    with it.
    """
    path = Path(path)
    actual = path.stat().st_size

    def refuse(reason):
        return OSError(f"fastText native save wrote {actual} bytes ({reason}); refusing to publish it")

    if actual < 92:
        raise refuse("shorter than the 92-byte header")
    with path.open("rb") as source, mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ) as data:
        size, _nwords, _nlabels, _ntokens, prune = struct.unpack_from("<iiiqq", data, 64)
        if size < 0 or prune < -1:
            raise refuse("the dictionary header is inconsistent with the 0.9.2 layout")
        offset = 92
        for _ in range(size):
            end = data.find(b"\x00", offset)
            if end < 0 or end + 10 > actual:
                raise refuse("it ended inside the dictionary")
            offset = end + 10  # NUL, int64 count and the type byte
        if prune > 0:
            offset += 8 * prune

        def matrix_flag(offset):
            if offset >= actual:
                raise refuse("it ended before a matrix")
            flag = data[offset]
            if flag not in (0, 1):
                raise refuse("a matrix header is inconsistent with the 0.9.2 layout")
            return flag

        def matrix(offset, quantized):
            if offset >= actual:
                raise refuse("it ended before a matrix")
            offset += 1
            if not quantized:
                if offset + 16 > actual:
                    raise refuse("it ended inside a matrix header")
                rows, cols = struct.unpack_from("<qq", data, offset)
                if rows < 0 or cols < 0:
                    raise refuse("a matrix header is inconsistent with the 0.9.2 layout")
                return offset + 16 + rows * cols * 4
            if offset + 21 > actual:
                raise refuse("it ended inside a matrix header")
            qnorm = data[offset]
            offset += 1
            if qnorm not in (0, 1):
                raise refuse("a matrix header is inconsistent with the 0.9.2 layout")
            rows, cols = struct.unpack_from("<qq", data, offset)
            if rows < 0 or cols < 0:
                raise refuse("a matrix header is inconsistent with the 0.9.2 layout")
            offset += 16
            codes, = struct.unpack_from("<i", data, offset)
            if codes < 0:
                raise refuse("a matrix header is inconsistent with the 0.9.2 layout")
            offset += 4 + codes
            if offset + 16 > actual:
                raise refuse("it ended inside a quantizer header")
            dim, _nsubq, _dsub, _last_dsub = struct.unpack_from("<iiii", data, offset)
            if dim < 0:
                raise refuse("a quantizer header is inconsistent with the 0.9.2 layout")
            offset += 16 + 256 * dim * 4  # quantizer header and centroids
            if qnorm:
                # One norm code per row, then the norm quantizer (dimension 1) and its centroids.
                offset += rows
                if offset + 16 > actual:
                    raise refuse("it ended inside the norm quantizer header")
                norm_dim, _nnsubq, _ndsub, _nlast_dsub = struct.unpack_from("<iiii", data, offset)
                if norm_dim != 1:
                    raise refuse("the norm quantizer header is inconsistent with the 0.9.2 layout")
                offset += 16 + 256 * norm_dim * 4
            return offset

        input_quantized = matrix_flag(offset) == 1
        offset = matrix(offset, input_quantized)
        output_flag = matrix_flag(offset)
        return matrix(offset, input_quantized and output_flag == 1)


def _check_staged_native_file(path):
    """
    Size-check a staged file whose expected size cannot be derived from the in-memory model: compare
    its actual size with the size its own 0.9.2 layout implies. Skipped for other fastText versions,
    whose layout this parser does not assume.
    """
    try:
        if metadata.version("fasttext") != "0.9.2":
            return
    except metadata.PackageNotFoundError:
        return
    expected = _staged_native_expected_size(path)
    actual = Path(path).stat().st_size
    if actual != expected:
        raise OSError(
            f"fastText native save wrote {actual} bytes, expected {expected}; refusing to publish it"
        )


def _save_native(model, path):
    # Ignore SIGXFSZ for the duration of the native save so a file-size limit makes the write fail
    # (and the size check above raise) instead of killing the process; the old handler is restored.
    sigxfsz = getattr(signal, "SIGXFSZ", None)
    if sigxfsz is None or threading.current_thread() is not threading.main_thread():
        model.save_model(path)
        return
    previous = signal.getsignal(sigxfsz)
    signal.signal(sigxfsz, signal.SIG_IGN)
    try:
        model.save_model(path)
    finally:
        signal.signal(sigxfsz, previous)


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
        # fastText interprets any token beginning with the label prefix as metadata, and the literal
        # </s> token as its end-of-sentence marker. Escape both so they stay ordinary document words.
        # The native default prefix is escaped too: it is not serialized in a saved model, so after a
        # reload the native tokenizer would otherwise treat "__label__..." tokens as labels while the
        # model saved with a custom prefix treated them as words (and vice versa before the save).
        escape = "~" if prefix.startswith("_") else "_"
        return [" ".join(
            escape + token
            if token == "</s>" or token.startswith((prefix, "__label__", escape))
            else token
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
        if not self.label or self.label == "</s>" or any(char.isspace() or char == "\0" for char in self.label):
            raise ValueError(
                "label must be a nonempty prefix without whitespace and different from "
                "'</s>', the fastText end-of-sentence token"
            )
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
                    for text, index in zip(documents, indices, strict=True):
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
        """
        Predicted classes, of the type of classes_.

        A document the native model gives no prediction for (no known word, subword or </s>
        feature) gets classes_[0], the argmax of the uniform fallback row of predict_proba.
        """
        labels, _ = self._predict_native(X, k=1)
        indices = [self._class_index[row[0]] if row else 0 for row in labels]
        return self.classes_[indices]

    def predict_proba(self, X):
        """
        Class probabilities in classes_ order: a full (n_documents, n_classes) matrix, with no
        k_best/threshold/order_by_confidence selection. With OVA, probabilities are independent.

        A document the native model gives no prediction for (no known word, subword or </s>
        feature) gets a uniform row over the classes instead of an all-zero row.
        """
        labels, probs = self._predict_native(X, k=-1)
        proba = np.zeros((len(labels), len(self.classes_)))
        for row, (doc_labels, doc_probs) in enumerate(zip(labels, probs, strict=True)):
            if doc_labels:
                proba[row, [self._class_index[label] for label in doc_labels]] = doc_probs
            elif len(self.classes_):
                proba[row] = 1.0 / len(self.classes_)
        return proba

    def predict_log_proba(self, X):
        """Log of predict_proba, -inf for the classes of zero probability."""
        with np.errstate(divide="ignore"):
            return np.log(self.predict_proba(X))

    def save_model(self, model_path: str, quantize: bool = False, compress: bool = True) -> Path:
        """
        Save the native model to exactly model_path (gzipped when compress, whatever its suffix;
        load_model recognizes it by contents) plus a JSON sidecar at model_path + ".labels.json"
        carrying the original label mapping, and return the saved model path.

        The native artifact is staged and its size validated before publication, and the model and
        sidecar are published together: when publishing either fails, the previous artifacts (if
        any) are restored, so a failed save never replaces a good model with a truncated one or
        pairs a new model with an old sidecar.
        """
        check_is_fitted(self, "classes_")
        destination = Path(model_path)
        sidecar_destination = Path(str(destination) + ".labels.json")
        metadata = {
            "classes": self.classes_.tolist(),
            "dtype": self.classes_.dtype.str,
            "prefix": self._label_prefix,
            "encode_labels": self._encode_labels,
        }
        with tempfile.TemporaryDirectory(dir=destination.parent) as directory:
            directory = Path(directory)
            native = directory / "native.bin"
            quantized = _is_quantized(self._model)
            expected = _expected_native_size(self._model, quantized)
            _save_native(self._model, str(native))
            if expected is None:
                # No in-memory size is available (already quantized, or words that do not decode as
                # UTF-8), so check the staged file against its own layout before anything is published.
                _check_staged_native_file(native)
            else:
                _check_native_file(native, expected)
            if quantize and not quantized:
                # An already quantized model needs no second pass: its staged file is already quantized
                # and size-checked above, and fastText 0.9.2 crashes if asked to quantize it again.
                model = _fasttext().load_model(str(native))
                expected_quantized = _expected_native_size(model, quantized=True)
                model.quantize()
                _save_native(model, str(native))
                if expected_quantized is None:
                    _check_staged_native_file(native)
                else:
                    _check_native_file(native, expected_quantized)
            artifact = native
            if compress:
                artifact = directory / "model.gz"
                with native.open("rb") as source, gzip.open(artifact, "wb") as target:
                    shutil.copyfileobj(source, target)
            sidecar = directory / "labels.json"
            sidecar.write_text(json.dumps(metadata, ensure_ascii=False), encoding="utf-8")

            # Back up the current artifacts (hard links where possible) so a failure while
            # publishing the sidecar or the model can restore both previous files untouched.
            backups = {}
            for target, name in ((destination, "backup-model"), (sidecar_destination, "backup-sidecar")):
                backup = None
                if target.is_file():
                    backup = directory / name
                    try:
                        os.link(target, backup)
                    except OSError:
                        shutil.copyfile(target, backup)
                backups[target] = backup
            published = []
            try:
                os.replace(sidecar, sidecar_destination)
                published.append(sidecar_destination)
                os.replace(artifact, destination)
                published.append(destination)
            except BaseException:
                for target in reversed(published):
                    backup = backups[target]
                    try:
                        if backup is not None:
                            os.replace(backup, target)
                        else:
                            target.unlink(missing_ok=True)
                    except OSError:
                        pass
                raise
        return destination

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
