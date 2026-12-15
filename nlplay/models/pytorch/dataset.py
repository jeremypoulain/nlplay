import gc
import json
import logging
from pathlib import Path
import os
import re
import string
import time
import warnings
from collections.abc import Sequence
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, TensorDataset
from scipy.sparse import coo_matrix, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from nlplay.data.partitions import Partitions
from nlplay.features.fasttext_features import FastTextFeaturizer, read_word_vectors
from nlplay.features.text_vectorizer import DataVectorizer
from nlplay.models.pytorch.sequence_dataset import LengthBucketBatchSampler, SequenceDataset
from nlplay.models.pytorch.utils import encode_labels, label_classes
from nlplay.utils.parlib import parallelApply
from nlplay.utils.utils import get_elapsed_time

logger = logging.getLogger(__name__)


def _warn_legacy_archive(filename):
    warnings.warn(
        f"{filename} is a legacy archive: loading it unpickles its objects, which can run arbitrary code. Only load "
        "files you created, or delete the cached archive to rebuild it in the current format.",
        UserWarning, stacklevel=3,
    )


def pad_sequences(sequences, maxlen: int | None = None, padding: str = "pre", truncating: str = "pre",
                  value: int = 0, dtype="int32") -> np.ndarray:
    """
    Pad or truncate sequences of token ids to the same length, same defaults as keras pad_sequences,
    whose keras_preprocessing version fails with numpy 2.
    :param sequences: list of token id sequences.
    :param maxlen: output length, the longest sequence length if None.
    :param padding: "pre" (left) or "post" (right) padding.
    :param truncating: "pre" keeps the end of longer sequences, "post" keeps their beginning.
    :param value: padding value.
    :param dtype: output dtype.
    :returns: array of shape (n_sequences, maxlen).
    """
    if padding not in ("pre", "post") or truncating not in ("pre", "post"):
        raise ValueError("padding and truncating must be 'pre' or 'post'")
    if maxlen is None:
        maxlen = max((len(seq) for seq in sequences), default=0)
    out = np.full((len(sequences), maxlen), value, dtype=dtype)
    if maxlen == 0:
        return out
    for i, seq in enumerate(sequences):
        seq = list(seq)
        seq = seq[-maxlen:] if truncating == "pre" else seq[:maxlen]
        if not seq:
            continue
        if padding == "post":
            out[i, : len(seq)] = seq
        else:
            out[i, -len(seq):] = seq
    return out


class CSRDataset(Dataset):
    """Custom dataset for PyTorch"""

    def __init__(self, csr_matrix, labels):
        """Initialization"""
        self.csr_matrix = csr_matrix
        self.labels = labels

    def __len__(self):
        """Get the total number of samples"""
        return self.csr_matrix.shape[0]

    def __getitem__(self, index):
        """Generates one sample of data"""
        # Load/Convert vectorized data and get label
        X = torch.from_numpy(self.csr_matrix[index].toarray()[0]).float()
        y = int(self.labels[index])

        return X, y


class SparseCSRDataset(Dataset):
    """
    Sparse feature rows (e.g. TF-IDF) and labels, batched by collate_fn as sparse CSR tensors, which the
    PytorchModelTrainer uses automatically. Unlike CSRDataset, the rows are never densified.
    """

    def __init__(self, features, labels, dtype: torch.dtype = torch.float32):
        """
        :param features: scipy sparse matrix of shape (n_samples, n_features).
        :param labels: class index of each sample.
        :param dtype: dtype of the feature values.
        """
        if features.shape[0] != len(labels):
            raise ValueError("features and labels must have the same length")
        numpy_dtype = {torch.float32: np.float32, torch.float64: np.float64}.get(dtype)
        self.features = csr_matrix(features, dtype=numpy_dtype)
        self.features.sum_duplicates()
        self.labels = torch.tensor(np.asarray(labels), dtype=torch.long)
        self.dtype = dtype

    def __len__(self):
        return self.features.shape[0]

    def __getitem__(self, idx):
        return idx, self.labels[idx]

    def collate_fn(self, batch):
        """
        :param batch: list of (row index, label).
        :returns: (sparse CSR tensor of shape (batch, n_features), labels).
        """
        # strict=False: an item may carry extra trailing fields (e.g. a weight) that zip truncates, as before
        rows, labels = zip(*batch, strict=False)
        x = self.features[list(rows)]
        x = torch.sparse_csr_tensor(
            torch.from_numpy(x.indptr.astype(np.int64)),
            torch.from_numpy(x.indices.astype(np.int64)),
            torch.from_numpy(x.data).to(self.dtype),
            size=x.shape,
            check_invariants=False,
        )
        return x, torch.stack(labels)


class CSRDatasetGenerator(object):
    def __init__(self, seed: int = 123, sparse: bool = False):
        """
        :param seed: seed of the validation split.
        :param sparse: SparseCSRDataset partitions, batched as sparse CSR tensors (SMLinearModel accepts them),
            instead of CSRDataset ones, whose rows are densified one by one.
        """
        self.sparse = sparse

        self.seed = seed
        self.train_file = None
        self.test_file = None
        self.val_file = None

        self.text_col_idx = None
        self.label_col_idx = None

        self.vocab_size = None
        self.num_classes = None

        self.X_train = None
        self.y_train = None
        self.X_test = None
        self.y_test = None
        self.X_val = None
        self.y_val = None

        self.vectorizer = None

    def _dataset(self, X, labels):
        return SparseCSRDataset(X, labels) if self.sparse else CSRDataset(X, labels)

    def from_csv(
        self,
        train_file: str,
        *,
        val_file: str = None,
        test_file: str = None,
        val_size: float = 0.0,
        text_col_idx=0,
        label_col_idx=1,
        sep: str = ",",
        header=0,
        encoding: str = "utf8",
        ngram_range=(1, 2),
        min_df=5,
        max_df=0.9,
        use_idf: bool = True,
        sublinear_tf: bool = False,
        norm="l2",
        binary=False,
        max_features=None,
        stop_words=None,
        preprocess_func=None,
        preprocess_ncore=2,
    ):

        logger.info("Starting Data Preparation...")
        start_time = time.time()

        self.train_file = train_file
        self.test_file = test_file
        self.val_file = val_file

        self.text_col_idx = text_col_idx
        self.label_col_idx = label_col_idx

        re_tok = re.compile("([%s“”¨«»®´·º½¾¿¡§£₤‘’])" % string.punctuation)
        tokenizer = lambda x: re_tok.sub(r" \1 ", x).split()

        self.vectorizer = TfidfVectorizer(
            use_idf=use_idf,
            tokenizer=tokenizer,
            token_pattern=None,
            ngram_range=ngram_range,
            min_df=min_df,
            max_df=max_df,
            sublinear_tf=sublinear_tf,
            norm=norm,
            binary=binary,
            max_features=max_features,
            stop_words=stop_words,
        )

        df = pd.read_csv(self.train_file, sep=sep, encoding=encoding, header=header)
        if preprocess_func is not None:
            df[df.columns[self.text_col_idx]] = parallelApply(
                df[df.columns[self.text_col_idx]].fillna(""), preprocess_func, preprocess_ncore
            )
        X = df[df.columns[self.text_col_idx]].fillna("").tolist()
        y = df[df.columns[self.label_col_idx]].to_numpy(copy=True)
        del df

        split_validation = self.val_file is None and val_size > 0
        if split_validation:
            X, X_val, y, y_val = train_test_split(
                X, y, stratify=y, test_size=val_size, random_state=self.seed,
            )

        self.X_train = self.vectorizer.fit_transform(X)
        self.y_train = y
        self.vocab_size = len([v for k, v in self.vectorizer.vocabulary_.items()])
        self.classes_ = label_classes(self.y_train)
        self.num_classes = len(self.classes_)
        del X, y

        train_ds = self._dataset(self.X_train, encode_labels(self.y_train, self.classes_))
        gc.collect()

        if self.test_file is not None:
            df = pd.read_csv(self.test_file, sep=sep, encoding=encoding, header=header)
            if preprocess_func is not None:
                df[df.columns[self.text_col_idx]] = parallelApply(
                    df[df.columns[self.text_col_idx]].fillna(""), preprocess_func, preprocess_ncore
                )
            X = df[df.columns[self.text_col_idx]].fillna("").tolist()
            y = df[df.columns[self.label_col_idx]].to_numpy(copy=True)
            del df
            self.X_test = self.vectorizer.transform(X)
            self.y_test = y
            del X, y
            test_ds = self._dataset(self.X_test, encode_labels(self.y_test, self.classes_))
            gc.collect()

        if self.val_file is not None or split_validation:
            if split_validation:
                X, y = X_val, y_val
            else:
                df = pd.read_csv(self.val_file, sep=sep, encoding=encoding, header=header)
                if preprocess_func is not None:
                    df[df.columns[self.text_col_idx]] = parallelApply(
                        df[df.columns[self.text_col_idx]].fillna(""), preprocess_func, preprocess_ncore
                    )
                X = df[df.columns[self.text_col_idx]].fillna("").tolist()
                y = df[df.columns[self.label_col_idx]].to_numpy(copy=True)
                del df
            self.X_val = self.vectorizer.transform(X)
            self.y_val = y
            del X, y
            val_ds = self._dataset(self.X_val, encode_labels(self.y_val, self.classes_))

            gc.collect()

        logger.info(
            "Data Preparation Completed - Time elapsed: " + get_elapsed_time(start_time)
        )

        return Partitions(
            train_ds,
            val_ds if self.val_file is not None or split_validation else None,
            test_ds if self.test_file is not None else None,
        )

    def from_numpy(self, train_data_file, *, val_data_file=None, test_data_file=None):
        """Load the saved partitions, returned as Partitions(train, val, test) like from_csv."""
        datasets = []
        for split, filename in (("train", train_data_file), ("val", val_data_file), ("test", test_data_file)):
            if filename is None:
                setattr(self, f"X_{split}", None)
                setattr(self, f"y_{split}", None)
                continue
            with np.load(filename) as archive:
                if "X" not in archive:
                    X = csr_matrix((archive["data"], archive["indices"], archive["indptr"]),
                                   shape=tuple(archive["shape"]))
                    y = archive["y"]
                else:
                    # Legacy archives contain pickled SciPy objects. Load only trusted legacy files.
                    _warn_legacy_archive(filename)
                    with np.load(filename, allow_pickle=True) as legacy:
                        X, y = csr_matrix(legacy["X"].item()), legacy["y"]
            setattr(self, f"X_{split}", X)
            setattr(self, f"y_{split}", y)
            datasets.append((split, X, y))
        self.vocab_size = self.X_train.shape[1]
        self.classes_ = label_classes(self.y_train)
        self.num_classes = len(self.classes_)
        built = {split: self._dataset(X, encode_labels(y, self.classes_)) for split, X, y in datasets}
        return Partitions(built["train"], built.get("val"), built.get("test"))

    def to_numpy(self, dest_folder):
        """Save CSR buffers and labels without pickling the SciPy matrix."""
        folder = Path(dest_folder)
        folder.mkdir(parents=True, exist_ok=True)
        for split in ("train", "test", "val"):
            X = getattr(self, f"X_{split}")
            if X is not None:
                np.savez_compressed(folder / f"{split}_data.npz", data=X.data, indices=X.indices,
                                    indptr=X.indptr, shape=X.shape, y=np.asarray(getattr(self, f"y_{split}").tolist()))


class NBSVMDatasetGenerator(object):
    def __init__(self, seed: int = 123):

        self.seed = seed
        self.train_file = None
        self.test_file = None
        self.val_file = None

        self.text_col_idx = None
        self.label_col_idx = None

        self.vocab_size = None
        self.num_classes = None

        self.X_train = None
        self.y_train = None
        self.X_test = None
        self.y_test = None
        self.X_val = None
        self.y_val = None

        self.r = None
        self.vectorizer = None


    def _bow2adjlist(self, X, max_seq=None):
        x = coo_matrix(X)
        _, counts = np.unique(x.row, return_counts=True)
        pos = np.concatenate([np.arange(c) for c in counts]) if counts.size else np.array([], dtype=int)
        shape = (x.shape[0], int(counts.max()) if counts.size else 0)
        adjlist = csr_matrix((x.col + 1, (x.row, pos)), shape=shape)
        datlist = csr_matrix((x.data, (x.row, pos)), shape=shape)

        if max_seq is not None:
            adjlist, datlist = adjlist[:, :max_seq], datlist[:, :max_seq]

        return adjlist, datlist

    def from_csv(
        self,
        train_file: str,
        *,
        val_file: str = None,
        test_file: str = None,
        val_size: float = 0.0,
        text_col_idx=0,
        label_col_idx=1,
        sep: str = ",",
        header=0,
        encoding: str = "utf8",
        ngram_range=(1, 3),
        min_df=1,
        max_df=1.0,
        use_idf: bool = False,
        sublinear_tf: bool = False,
        norm="l2",
        binary=False,
        max_features=None,
        stop_words=None,
        preprocess_func=None,
        preprocess_ncore=2,
        ds_max_seq=1000,
        ds_type="Dataset",
    ):

        logger.info("Starting Data Preparation...")
        logger.info("  Training Data ...")
        start_time = time.time()

        self.train_file = train_file
        self.test_file = test_file
        self.val_file = val_file
        self.X_test = self.y_test = self.X_val = self.y_val = None

        self.text_col_idx = text_col_idx
        self.label_col_idx = label_col_idx

        re_tok = re.compile("([%s“”¨«»®´·º½¾¿¡§£₤‘’])" % string.punctuation)
        tokenizer = lambda x: re_tok.sub(r" \1 ", x).split()
        #
        self.vectorizer = TfidfVectorizer(
            use_idf=use_idf,
            tokenizer=tokenizer,
            token_pattern=None,
            ngram_range=ngram_range,
            min_df=min_df,
            max_df=max_df,
            sublinear_tf=sublinear_tf,
            norm=norm,
            binary=binary,
            max_features=max_features,
            stop_words=stop_words,
        )

        df = pd.read_csv(self.train_file, sep=sep, encoding=encoding, header=header)
        if preprocess_func is not None:
            df[df.columns[self.text_col_idx]] = parallelApply(
                df[df.columns[self.text_col_idx]].fillna(""), preprocess_func, preprocess_ncore
            )
        X = df[df.columns[self.text_col_idx]].fillna("").tolist()
        y = df[df.columns[self.label_col_idx]].to_numpy(copy=True)
        del df
        split_validation = self.val_file is None and val_size > 0
        if split_validation:
            X, X_val, y, y_val = train_test_split(
                X, y, stratify=y, test_size=val_size, random_state=self.seed,
            )

        self.X_train = self.vectorizer.fit_transform(X)
        self.y_train = y

        if self.test_file is not None:
            logger.info("  Test Data ...")
            df = pd.read_csv(self.test_file, sep=sep, encoding=encoding, header=header)
            if preprocess_func is not None:
                df[df.columns[self.text_col_idx]] = parallelApply(
                    df[df.columns[self.text_col_idx]].fillna(""), preprocess_func, preprocess_ncore
                )
            X = df[df.columns[self.text_col_idx]].fillna("").tolist()
            y = df[df.columns[self.label_col_idx]].to_numpy(copy=True)
            del df
            self.X_test = self.vectorizer.transform(X)
            self.y_test = y
        if self.val_file is not None or split_validation:
            if split_validation:
                X, y = X_val, y_val
            else:
                logger.info("  Validation Data ...")
                df = pd.read_csv(self.val_file, sep=sep, encoding=encoding, header=header)
                if preprocess_func is not None:
                    df[df.columns[self.text_col_idx]] = parallelApply(
                        df[df.columns[self.text_col_idx]].fillna(""), preprocess_func, preprocess_ncore
                    )
                X = df[df.columns[self.text_col_idx]].fillna("").tolist()
                y = df[df.columns[self.label_col_idx]].to_numpy(copy=True)
                del df
            self.X_val = self.vectorizer.transform(X)
            self.y_val = y

        datasets = self._build_datasets(ds_max_seq)
        logger.info("Data Preparation Completed - Time elapsed: %s", get_elapsed_time(start_time))
        return datasets

    def _build_datasets(self, max_seq):
        if max_seq is not None and max_seq < 0:
            raise ValueError("ds_max_seq must be non-negative or None")
        self.ds_max_seq = max_seq
        self.classes_, self.y_train = np.unique(self.y_train, return_inverse=True)
        if self.classes_.dtype.kind == "O":
            self.classes_ = np.asarray(self.classes_.tolist())
        self.vocab_size = self.X_train.shape[1]
        self.num_classes = len(self.classes_)
        if self.num_classes < 2:
            raise ValueError("NBSVM++ requires at least two training classes")

        # Count document presence before truncation, matching the original NBSVM++ recipe.
        indicator = csr_matrix((np.ones(len(self.y_train)), (self.y_train, np.arange(len(self.y_train)))),
                               shape=(self.num_classes, len(self.y_train)))
        counts = (indicator @ self.X_train.sign()).toarray()
        positive = 1 + counts
        negative = 1 + counts.sum(axis=0) - counts
        self.r = (np.log(positive / positive.sum(axis=1, keepdims=True))
                  - np.log(negative / negative.sum(axis=1, keepdims=True))).T

        # The ratios stay available as self.r
        datasets = {"train": self._presence_dataset(self.X_train, self.y_train, max_seq)}
        for split in ("val", "test"):
            X = getattr(self, f"X_{split}")
            if X is None:
                continue
            if X.shape[1] != self.vocab_size:
                raise ValueError(f"{split} features must use the training vocabulary")
            y = getattr(self, f"y_{split}")
            if not np.isin(y, self.classes_).all():
                raise ValueError(f"{split} labels must be present in the training split")
            indices = np.searchsorted(self.classes_, y)
            setattr(self, f"y_{split}", indices)
            datasets[split] = self._presence_dataset(X, indices, max_seq)
        return Partitions(datasets["train"], datasets.get("val"), datasets.get("test"))

    @staticmethod
    def _presence_dataset(X, y, max_seq):
        # Match the first max_seq feature IDs of each original CSR row without padding.
        lengths = np.diff(X.indptr)
        columns = X.indices
        if max_seq is not None and lengths.max(initial=0) > max_seq:
            positions = np.arange(X.nnz) - np.repeat(X.indptr[:-1], lengths)
            columns = columns[positions < max_seq]
            lengths = np.minimum(lengths, max_seq)
        indptr = np.concatenate(([0], np.cumsum(lengths)))
        presence = csr_matrix((np.ones(len(columns), dtype=np.float32), columns, indptr), shape=X.shape)
        return SparseCSRDataset(presence, y)

    def from_numpy(
        self,
        train_data_file: str,
        *,
        val_data_file: str = None,
        test_data_file: str = None,
        ds_type="Dataset",
        ds_max_seq=None,
    ):
        """Read a saved sparse corpus and recompute ratios on the training partition."""
        for split, filename in (("train", train_data_file), ("val", val_data_file), ("test", test_data_file)):
            if filename is None:
                setattr(self, f"X_{split}", None)
                setattr(self, f"y_{split}", None)
                continue
            with np.load(filename) as archive:
                if "X" not in archive:
                    X = csr_matrix((archive["data"], archive["indices"], archive["indptr"]),
                                   shape=tuple(archive["shape"]))
                    y = archive["y"]
                    if split == "train" and ds_max_seq is None:
                        saved_limit = int(archive["max_seq"])
                        ds_max_seq = saved_limit if saved_limit >= 0 else None
                else:
                    # Compatibility for trusted archives written by the old exporter.
                    _warn_legacy_archive(filename)
                    with np.load(filename, allow_pickle=True) as legacy:
                        X = csr_matrix(legacy["X"].item())
                        y = legacy["y"]
            setattr(self, f"X_{split}", X)
            setattr(self, f"y_{split}", y)

        return self._build_datasets(ds_max_seq)

    def to_numpy(self, dest_folder: str):
        """Export CSR buffers and original labels, without pickled SciPy objects."""
        os.makedirs(dest_folder, exist_ok=True)
        for split in ("train", "test", "val"):
            X = getattr(self, f"X_{split}")
            if X is not None:
                np.savez_compressed(
                    os.path.join(dest_folder, f"{split}_data_nbsvm.npz"),
                    data=X.data,
                    indices=X.indices,
                    indptr=X.indptr,
                    shape=X.shape,
                    max_seq=-1 if self.ds_max_seq is None else self.ds_max_seq,
                    y=self.classes_[getattr(self, f"y_{split}")],
                )


class NNDataset(Dataset):
    """Custom dataset for PyTorch"""

    def __init__(self, X_data, Y_data, max_seq=400, replace_unk=False):
        """Initialization"""
        self.X_data = X_data
        self.Y_data = Y_data
        self.max_seq = max_seq
        self.replace_unk = replace_unk

    def __len__(self):
        """Denotes the total number of samples"""
        return len(self.X_data)

    def __getitem__(self, index):
        """Generates one sample of data"""
        # Load/Convert vectorized data and get label
        record = np.asarray(self.X_data[index], dtype=int)
        record.resize((1, self.max_seq), refcheck=False)
        if self.replace_unk:
            record = np.where(record == 1, 0, record)
        X = torch.from_numpy(record.squeeze())
        y = int(self.Y_data[index])

        return X, y


class _TextTokenizer:
    """
    Word tokenizer with the semantics NNDatasetGenerator relied on from the archived keras_preprocessing
    package, reimplemented here so the PyTorch datasets have no dead dependency: ids are 1-based, ordered
    by decreasing train frequency (ties keep first-appearance order), unknown words are dropped (or mapped
    to oov_token when set), and texts_to_sequences drops ids >= num_words. The JSON format is the one
    keras_preprocessing wrote ({"class_name": "Tokenizer", "config": {...}} with nested JSON strings), so
    tokenizer.json files saved by the old exporter still load, and files written here still load there.
    """

    _DEFAULT_FILTERS = '!"#$%&\'()*+,-./:;<=>?@[\\]^_`{|}~\t\n'

    def __init__(self, num_words=None, filters=None, lower=True, split=" ", oov_token=None):
        self.num_words = num_words
        self.filters = self._DEFAULT_FILTERS if filters is None else filters
        self.lower = lower
        self.split = split
        self.oov_token = oov_token
        self.word_counts = {}
        self.word_docs = {}
        self.document_count = 0
        self.word_index = {}
        self.index_word = {}

    def _text_to_words(self, text):
        if isinstance(text, list):
            return [word.lower() if self.lower else word for word in text]
        if self.lower:
            text = text.lower()
        if self.filters:
            text = text.translate(str.maketrans({char: self.split for char in self.filters}))
        if not self.split:
            return list(text)
        return [word for word in text.split(self.split) if word]

    def fit_on_texts(self, texts):
        for text in texts:
            self.document_count += 1
            seen = set()
            for word in self._text_to_words(text):
                self.word_counts[word] = self.word_counts.get(word, 0) + 1
                seen.add(word)
            for word in seen:
                self.word_docs[word] = self.word_docs.get(word, 0) + 1
        # Frequency order, ties keep first-appearance order (dict order, sort is stable), as keras did.
        ranked = sorted(self.word_counts.items(), key=lambda item: -item[1])
        self.word_counts = dict(ranked)
        # The oov_token is forced to index 1 by heading the ranked list: when it is also a fitted word,
        # its later occurrence wins the zip below, exactly as in keras_preprocessing.
        vocabulary = ([self.oov_token] if self.oov_token is not None else []) + [w for w, _ in ranked]
        self.word_index = dict(zip(vocabulary, range(1, len(vocabulary) + 1), strict=True))
        self.index_word = {i: word for word, i in self.word_index.items()}
        return self

    def texts_to_sequences(self, texts):
        oov_index = self.word_index.get(self.oov_token) if self.oov_token is not None else None
        sequences = []
        for text in texts:
            sequence = []
            for word in self._text_to_words(text):
                index = self.word_index.get(word)
                if index is not None:
                    # keras tested `if num_words`, so 0 and None both mean no cutoff.
                    if self.num_words and index >= self.num_words:
                        # Words past the cutoff fall back to the oov index, as in keras_preprocessing.
                        index = oov_index
                    if index is not None:
                        sequence.append(index)
                elif oov_index is not None:
                    sequence.append(oov_index)
            sequences.append(sequence)
        return sequences

    def to_json(self):
        config = {
            "num_words": self.num_words,
            "filters": self.filters,
            "lower": self.lower,
            "split": self.split,
            "char_level": False,
            "oov_token": self.oov_token,
            "document_count": self.document_count,
            "word_counts": json.dumps(self.word_counts),
            "word_docs": json.dumps(self.word_docs),
            "word_index": json.dumps(self.word_index),
            "index_word": json.dumps({str(i): w for i, w in self.index_word.items()}),
            "index_docs": json.dumps(
                {str(i): self.word_docs[w] for w, i in self.word_index.items() if w in self.word_docs}
            ),
        }
        return json.dumps({"class_name": "Tokenizer", "config": config}, separators=(",", ": "))

    @classmethod
    def from_json(cls, json_string):
        data = json.loads(json_string)
        config = data["config"] if isinstance(data, dict) and "config" in data else data
        if config.get("char_level"):
            raise ValueError("character-level tokenizer.json files are not supported")
        tokenizer = cls(
            num_words=config.get("num_words"),
            filters=config.get("filters"),
            lower=config.get("lower", True),
            split=config.get("split", " "),
            oov_token=config.get("oov_token"),
        )

        def _as_dict(value):
            return json.loads(value) if isinstance(value, str) else (value or {})

        tokenizer.word_counts = {str(w): int(c) for w, c in _as_dict(config.get("word_counts")).items()}
        tokenizer.word_docs = {str(w): int(c) for w, c in _as_dict(config.get("word_docs")).items()}
        tokenizer.word_index = {str(w): int(i) for w, i in _as_dict(config.get("word_index")).items()}
        tokenizer.index_word = {i: w for w, i in tokenizer.word_index.items()}
        tokenizer.document_count = int(config.get("document_count", 0))
        return tokenizer


class NNDatasetGenerator(object):
    def __init__(self, seed: int = 123):

        self.seed = seed
        self.train_file = None
        self.test_file = None
        self.val_file = None

        self.text_col_idx = None
        self.label_col_idx = None
        self.tokenizer = None
        self.vocab = None
        self.vocab_size = None
        self.num_classes = None

        self.X_train = None
        self.y_train = None
        self.X_test = None
        self.y_test = None
        self.X_val = None
        self.y_val = None


    def from_csv(
        self,
        train_file: str,
        *,
        val_file: str = None,
        test_file: str = None,
        val_size: float = 0.1,
        text_col_idx=0,
        label_col_idx=1,
        sep: str = ",",
        header=0,
        encoding: str = "utf8",
        preprocess_func=None,
        preprocess_ncore=2,
        ngram_range=(1, 3),
        max_features=20000,
        ds_max_seq=1000,
        ds_type="TensorDataset",
    ):

        self.train_file, self.test_file, self.val_file = train_file, test_file, val_file
        self.text_col_idx, self.label_col_idx = text_col_idx, label_col_idx

        def read(filename):
            frame = pd.read_csv(filename, sep=sep, encoding=encoding, header=header)
            texts = frame.iloc[:, text_col_idx].fillna("")
            if preprocess_func is not None:
                texts = parallelApply(texts, preprocess_func, preprocess_ncore)
            return texts.tolist(), frame.iloc[:, label_col_idx].to_numpy()

        texts, labels = read(train_file)
        validation = read(val_file) if val_file is not None else None
        if validation is None and val_size > 0:
            texts, val_texts, labels, val_labels = train_test_split(
                texts, labels, stratify=labels, test_size=val_size, random_state=self.seed,
            )
            validation = val_texts, val_labels
        self.tokenizer = _TextTokenizer(num_words=max_features, lower=False, filters="")
        self.tokenizer.fit_on_texts(texts)
        self.classes_ = label_classes(labels)
        self.num_classes = len(self.classes_)
        self.ngram_range = ngram_range
        self.token_indice = {}
        sequences = self.tokenizer.texts_to_sequences(texts)
        # The tokenizer treats a falsy num_words (0 or None) as no cutoff, size the vocabulary the same way
        cutoff = max_features if max_features else None
        if ngram_range[1] > 1:
            ngrams = {gram for seq in sequences for n in range(2, ngram_range[1] + 1)
                      for gram in self.create_ngram_set(seq, n)}
            start = (cutoff if cutoff is not None else len(self.tokenizer.word_index)) + 1
            self.token_indice = {gram: i for i, gram in enumerate(sorted(ngrams), start)}
        self.vocab_size = cutoff if cutoff is not None else len(self.tokenizer.word_index) + 1
        if self.token_indice:
            self.vocab_size = max(self.token_indice.values()) + 1
        self.vocab = {word: i for word, i in self.tokenizer.word_index.items() if i < self.vocab_size}

        test = read(test_file) if test_file is not None else None
        datasets = {}
        for split, data in (("train", (texts, labels)), ("val", validation), ("test", test)):
            if data is None:
                setattr(self, f"X_{split}", None)
                setattr(self, f"y_{split}", None)
                continue
            split_texts, y = data
            ids = sequences if split == "train" else self.tokenizer.texts_to_sequences(split_texts)
            ids = self.add_ngram(ids, self.token_indice, ngram_range[1]) if self.token_indice else ids
            X = pad_sequences(ids, maxlen=ds_max_seq)
            setattr(self, f"X_{split}", X)
            setattr(self, f"y_{split}", y)
            datasets[split] = self._as_dataset(X, encode_labels(y, self.classes_), ds_type)
        return Partitions(datasets["train"], datasets.get("val"), datasets.get("test"))

    @staticmethod
    def _as_dataset(X, y, ds_type):
        if ds_type == "TensorDataset":
            return TensorDataset(torch.as_tensor(X, dtype=torch.long), torch.as_tensor(y, dtype=torch.long))
        return NNDataset(X, y, max_seq=X.shape[1])

    def create_ngram_set(self, input_list, ngram_value=2):
        # strict=False: the shifted slices shorten, dropping incomplete tail windows
        return set(zip(*(input_list[i:] for i in range(ngram_value)), strict=False))

    def add_ngram(self, sequences, token_indice, ngram_range=2):
        new_sequences = []
        for tokens in sequences:
            ids = list(tokens)
            for n in range(2, ngram_range + 1):
                for i in range(len(tokens) - n + 1):
                    gram = tuple(tokens[i:i + n])
                    if gram in token_indice:
                        ids.append(token_indice[gram])
            new_sequences.append(ids)
        return new_sequences

    def to_numpy(self, dest_folder):
        folder = Path(dest_folder)
        folder.mkdir(parents=True, exist_ok=True)
        if self.tokenizer is not None:
            (folder / "tokenizer.json").write_text(self.tokenizer.to_json(), encoding="utf-8")
        for split in ("train", "test", "val"):
            X = getattr(self, f"X_{split}")
            if X is not None:
                y = getattr(self, f"y_{split}")
                np.savez_compressed(folder / f"{split}_data_nn.npz", X=X, y=np.asarray(y.tolist()),
                                    vocab_size=self.vocab_size, ngram_range=self.ngram_range,
                                    ngram_keys=np.array([" ".join(map(str, key)) for key in self.token_indice], dtype=str),
                                    ngram_ids=list(self.token_indice.values()))

    def from_numpy(self, train_data_file, *, val_data_file=None, test_data_file=None, ds_type="TensorDataset",
                   tokenizer_file=None):
        """Load padded arrays and the tokenizer JSON placed alongside them by to_numpy."""
        path = Path(tokenizer_file) if tokenizer_file else Path(train_data_file).with_name("tokenizer.json")
        self.tokenizer = _TextTokenizer.from_json(path.read_text(encoding="utf-8")) if path.is_file() else None
        datasets = {}
        for split, filename in (("train", train_data_file), ("val", val_data_file), ("test", test_data_file)):
            if filename is None:
                setattr(self, f"X_{split}", None)
                setattr(self, f"y_{split}", None)
                continue
            with np.load(filename) as archive:
                X, y = archive["X"], archive["y"]
                if split == "train":
                    self.classes_ = label_classes(y)
                    self.num_classes = len(self.classes_)
                    self.vocab_size = int(archive["vocab_size"]) if "vocab_size" in archive else int(X.max(initial=0)) + 1
                    self.ngram_range = tuple(archive["ngram_range"]) if "ngram_range" in archive else (1, 1)
                    self.token_indice = {
                        tuple(map(int, key.split())): int(i)
                        for key, i in zip(archive["ngram_keys"], archive["ngram_ids"], strict=False)
                    } if "ngram_keys" in archive else {}
            setattr(self, f"X_{split}", X)
            setattr(self, f"y_{split}", y)
            datasets[split] = self._as_dataset(X, encode_labels(y, self.classes_), ds_type)
        self.vocab = {} if self.tokenizer is None else {
            word: i for word, i in self.tokenizer.word_index.items() if i < self.vocab_size
        }
        return Partitions(datasets["train"], datasets.get("val"), datasets.get("test"))


class DSGenerator(object):
    def __init__(self, seed: int = 123):

        self.seed = seed
        self.train_file = None
        self.test_file = None
        self.val_file = None

        self.text_col_idx = None
        self.label_col_idx = None

        self.vectorizer = None
        self.vocab = None
        self.vocab_size = None
        self.num_classes = None

        self.X_train = None
        self.y_train = None
        self.X_test = None
        self.y_test = None
        self.X_val = None
        self.y_val = None

        self.params = {}


    @staticmethod
    def _dataset(sequences, labels, max_seq, ds_type, bucket=False):
        if ds_type == "SequenceDataset":
            dataset = SequenceDataset(sequences, labels, max_len=max_seq, bucket=bucket)
            return dataset.sequences, dataset
        padded = pad_sequences(sequences, maxlen=max_seq, padding="post")
        if ds_type == "TensorDataset":
            return padded, TensorDataset(torch.from_numpy(padded).long(), torch.from_numpy(labels).long())
        return padded, NNDataset(padded, labels, max_seq=max_seq)

    def from_csv(
        self,
        train_file: str,
        *,
        val_file: str = None,
        test_file: str = None,
        val_size: float = 0.0,
        text_col_idx=0,
        label_col_idx=1,
        sep: str = ",",
        header=0,
        encoding: str = "utf8",
        preprocess_func=None,
        preprocess_ncore=2,
        ngram_range=(1, 3),
        min_df=1,
        max_df=1.0,
        # "english" drops negations such as "not" and "never": None keeps them for sequence models
        stop_words="english",
        max_features=20000,
        ds_max_seq=1000,
        ds_type="TensorDataset",
        bucket: bool = False,
        punctuation_tokenizer: bool | None = None,
    ):
        """
        :param ds_type: "TensorDataset" or "NNDataset" (sequences padded to ds_max_seq), or "SequenceDataset"
            (padded per batch).
        :param bucket: with ds_type="SequenceDataset", batch sequences of similar lengths together, see
            LengthBucketBatchSampler; ignored by the other dataset types.
        :param punctuation_tokenizer: DataVectorizer tokenizer choice, see there. Pass True to keep the
            punctuation-splitting tokenizer whether or not preprocess_func cleans the texts, so that reading
            a preprocessed cache (preprocess_func=None on already cleaned texts) tokenizes like cleaning
            the raw texts on the fly.
        """

        logger.info("Starting Data Preparation ...")
        logger.info("  Training Data ...")
        start_time = time.time()

        # No np.random.seed(self.seed) here: for an integer seed no library code below draws from the
        # global NumPy RNG (the split passes random_state=self.seed to train_test_split, which then uses
        # its own RandomState, and the vectorizer fit draws nothing), so reseeding would only clobber the
        # caller's global RNG state. (random_state=None would draw from that global RNG in sklearn, as in
        # the other dataset generators; the typed interface is an int seed.)
        self.vectorizer = DataVectorizer(
            preprocess_func,
            preprocess_ncore,
            ngram_range=ngram_range,
            min_df=min_df,
            max_df=max_df,
            max_features=max_features,
            stop_words=stop_words,
            punctuation_tokenizer=punctuation_tokenizer,
        )

        self.train_file = train_file
        self.test_file = test_file
        self.val_file = val_file

        self.text_col_idx = text_col_idx
        self.label_col_idx = label_col_idx

        df = pd.read_csv(self.train_file, sep=sep, encoding=encoding, header=header)
        X = df[df.columns[self.text_col_idx]].fillna("").tolist()
        y = df[df.columns[self.label_col_idx]].to_numpy(copy=True)
        del df

        if val_size > 0.0 and self.val_file is None:
            # create valid partition from train partition, keeping class distribution
            X_train, X_val, y_train, y_val = train_test_split(
                X, y, stratify=y, test_size=val_size, random_state=self.seed
            )
            X = X_train
            y = y_train
            del X_train, y_train
            gc.collect()

        # Input features features
        X = self.vectorizer.fit_transform(X)
        self.classes_ = label_classes(y)
        self.y_train = encode_labels(y, self.classes_)
        self.X_train, train_ds = self._dataset(X, self.y_train, ds_max_seq, ds_type, bucket)
        del X, y
        gc.collect()

        self.vocab_size = self.vectorizer.vocab_size
        self.vocab = self.vectorizer.w2index
        self.num_classes = len(self.classes_)

        if self.test_file is not None:
            logger.info("  Test Data ...")
            df = pd.read_csv(self.test_file, sep=sep, encoding=encoding, header=header)
            X = df[df.columns[self.text_col_idx]].fillna("").tolist()
            y = df[df.columns[self.label_col_idx]].to_numpy(copy=True)
            del df

            X = self.vectorizer.transform(X)
            self.y_test = encode_labels(y, self.classes_)
            self.X_test, test_ds = self._dataset(X, self.y_test, ds_max_seq, ds_type, bucket)
            del X, y
            gc.collect()

        if (val_size > 0.0 and self.val_file is None) or self.val_file is not None:
            logger.info("  Validation Data ...")
            if self.val_file is not None:
                df = pd.read_csv(self.val_file, sep=sep, encoding=encoding, header=header)
                X_val = df[df.columns[self.text_col_idx]].fillna("").tolist()
                y_val = df[df.columns[self.label_col_idx]].to_numpy(copy=True)
                del df
            X_val = self.vectorizer.transform(X_val)
            self.y_val = encode_labels(y_val, self.classes_)
            self.X_val, val_ds = self._dataset(X_val, self.y_val, ds_max_seq, ds_type, bucket)
            del X_val, y_val
            gc.collect()

        logger.info(
            "Data Preparation Completed - Time elapsed: " + get_elapsed_time(start_time)
        )

        self.params = {
            "seed": self.seed,
            "train_file": self.train_file,
            "test_file": self.test_file,
            "val_file": self.val_file,
            "vocabulary_size":  self.vocab_size,
            "preprocess_ncore": preprocess_ncore,
            "stop_words": stop_words,
            "max_features": max_features,
            "ngram_range": ngram_range,
            "min_df": min_df,
            "max_df": max_df,
            "ds_max_seq": ds_max_seq,
            "punctuation_tokenizer": punctuation_tokenizer,
            "num_classes": self.num_classes
        }
        if preprocess_func is not None:
            self.params.update({"preprocess_func": getattr(preprocess_func, "__name__", type(preprocess_func).__name__)})
        else:
            self.params.update({"preprocess_func": None})

        return Partitions(
            train_ds,
            val_ds if self.val_file is not None or val_size > 0 else None,
            test_ds if self.test_file is not None else None,
        )


def encode_batch(features: Sequence[np.ndarray]) -> tuple[torch.Tensor, torch.Tensor]:
    """
    :param features: feature ids of each text, from FastTextFeaturizer.transform.
    :returns: (flat feature ids, offsets) for HashedFastText(x, offsets), no padding involved.
    """
    lengths = torch.tensor([len(f) for f in features], dtype=torch.long)
    offsets = torch.cat([torch.zeros(1, dtype=torch.long), lengths.cumsum(0)[:-1]]) if len(features) else lengths
    flat = np.concatenate(features) if len(features) else np.zeros(0, dtype=np.int64)
    return torch.as_tensor(flat, dtype=torch.long), offsets


class FastTextDataset(Dataset):
    """
    Variable length feature ids and labels, padded per batch by collate_fn, which the
    PytorchModelTrainer uses automatically, as batch_sampler when length_bucketing is on.
    """

    def __init__(self, features: Sequence[np.ndarray], labels, padding_idx: int, length_bucketing: bool = False):
        """
        :param features: feature ids of each text, from FastTextFeaturizer.transform.
        :param labels: class index of each text.
        :param padding_idx: HashedFastText.padding_idx, i.e. FastTextFeaturizer.num_features.
        :param length_bucketing: batch texts of similar numbers of features together (LengthBucketBatchSampler),
            which saves most of the padding on corpora of mixed lengths.
        """
        if len(features) != len(labels):
            raise ValueError("features and labels must have the same length")
        self.features = features
        self.labels = torch.tensor(np.asarray(labels), dtype=torch.long)
        self.padding_idx = padding_idx
        self.length_bucketing = length_bucketing

    def batch_sampler(self, batch_size: int, shuffle: bool) -> LengthBucketBatchSampler | None:
        """:returns: the batch sampler the trainer uses, None for plain batches of batch_size."""
        if not self.length_bucketing:
            return None
        return LengthBucketBatchSampler([max(1, len(f)) for f in self.features], batch_size=batch_size,
                                        shuffle=shuffle)

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]

    def collate_fn(self, batch):
        """
        :param batch: list of (feature ids, label).
        :returns: (feature ids padded to the longest text of the batch, labels).
        """
        # strict=False: an item may carry extra trailing fields (e.g. a weight) that zip truncates, as before
        features, labels = zip(*batch, strict=False)
        x = torch.full((len(features), max(1, max(len(f) for f in features))), self.padding_idx, dtype=torch.long)
        for i, f in enumerate(features):
            x[i, : len(f)] = torch.as_tensor(f, dtype=torch.long)
        return x, torch.stack(labels)


class FastTextDatasetGenerator(object):
    """
    Datasets of fastText feature ids for HashedFastText: words, hashed word n-grams and optional
    character n-grams, with the ids of native fastText (FastTextFeaturizer), variable length texts
    padded per batch by FastTextDataset.collate_fn.
    """

    def __init__(self, seed: int = 123, length_bucketing: bool = False):
        """
        :param seed: seed of the validation split.
        :param length_bucketing: FastTextDataset partitions batching texts of similar lengths together.
        """
        self.seed = seed
        self.length_bucketing = length_bucketing
        self.train_file = None
        self.test_file = None
        self.val_file = None

        self.text_col_idx = None
        self.label_col_idx = None

        self.featurizer = None
        self.num_features = None
        self.num_classes = None
        self.class_counts = None
        self.pretrained_words = None
        self.pretrained_vectors = None

        self.params = {}

    def _read_csv(self, file, sep, encoding, header, preprocess_func, preprocess_ncore):
        df = pd.read_csv(file, sep=sep, encoding=encoding, header=header)
        texts = df[df.columns[self.text_col_idx]].fillna("")
        if preprocess_func is not None:
            texts = parallelApply(texts, preprocess_func, preprocess_ncore)
        X = texts.tolist()
        y = df[df.columns[self.label_col_idx]].to_numpy(copy=True)
        del df
        return X, y

    def _to_dataset(self, X, y):
        return FastTextDataset(self.featurizer.transform(X), encode_labels(y, self.classes_), self.num_features,
                               length_bucketing=self.length_bucketing)

    def from_csv(
        self,
        train_file: str,
        *,
        val_file: str = None,
        test_file: str = None,
        val_size: float = 0.0,
        text_col_idx=0,
        label_col_idx=1,
        sep: str = ",",
        header=0,
        encoding: str = "utf8",
        preprocess_func=None,
        preprocess_ncore=2,
        word_ngrams: int = 2,
        minn: int = 0,
        maxn: int = 0,
        bucket: int = 2000000,
        min_count: int = 1,
        pretrained_vec_file: str = None,
    ):
        """
        :param val_size: share of the train file kept for validation (stratified) when val_file is None.
        :param word_ngrams, minn, maxn, bucket, min_count: FastTextFeaturizer parameters (fastText
            -wordNgrams, -minn, -maxn, -bucket, -minCount).
        :param pretrained_vec_file: .vec / GloVe file, its words are added to the vocabulary as fastText
            -pretrainedVectors, load them with HashedFastText.load_word_vectors(ds.featurizer,
            ds.pretrained_words, ds.pretrained_vectors).
        :returns: Partitions(train, val, test) of FastTextDatasets, val None without val_file or val_size, test
            None without test_file.
        """
        logger.info("Starting Data Preparation ...")
        logger.info("  Training Data ...")
        start_time = time.time()

        self.train_file = train_file
        self.test_file = test_file
        self.val_file = val_file
        self.text_col_idx = text_col_idx
        self.label_col_idx = label_col_idx
        read_args = (sep, encoding, header, preprocess_func, preprocess_ncore)

        X, y = self._read_csv(train_file, *read_args)
        X_val, y_val = None, None
        if val_size > 0.0 and val_file is None:
            # create valid partition from train partition, keeping class distribution
            X, X_val, y, y_val = train_test_split(
                X, y, stratify=y, test_size=val_size, random_state=self.seed
            )

        if pretrained_vec_file is not None:
            self.pretrained_words, self.pretrained_vectors = read_word_vectors(
                pretrained_vec_file
            )
        else:
            # A refit without a vector file must not keep the previous fit's words
            self.pretrained_words = self.pretrained_vectors = None
        self.featurizer = FastTextFeaturizer(
            word_ngrams=word_ngrams,
            minn=minn,
            maxn=maxn,
            bucket=bucket,
            min_count=min_count,
        )
        self.classes_ = label_classes(y)
        self.featurizer.fit(X, pretrained_words=self.pretrained_words)
        self.num_features = self.featurizer.num_features
        train_ds = self._to_dataset(X, y)
        del X, y
        gc.collect()
        val_ds = test_ds = None

        if test_file is not None:
            logger.info("  Test Data ...")
            test_ds = self._to_dataset(*self._read_csv(test_file, *read_args))

        if val_file is not None:
            X_val, y_val = self._read_csv(val_file, *read_args)
        if X_val is not None:
            logger.info("  Validation Data ...")
            val_ds = self._to_dataset(X_val, y_val)
            del X_val, y_val
            gc.collect()

        self.num_classes = len(self.classes_)
        self.class_counts = train_ds.labels.bincount(minlength=self.num_classes).tolist()

        logger.info(
            "Data Preparation Completed - Time elapsed: " + get_elapsed_time(start_time)
        )

        self.params = {
            "seed": self.seed,
            "train_file": self.train_file,
            "test_file": self.test_file,
            "val_file": self.val_file,
            "val_size": val_size,
            "num_features": self.num_features,
            "nwords": self.featurizer.nwords,
            "preprocess_func": getattr(preprocess_func, "__name__", type(preprocess_func).__name__) if preprocess_func else None,
            "preprocess_ncore": preprocess_ncore,
            "word_ngrams": word_ngrams,
            "minn": minn,
            "maxn": maxn,
            "bucket": bucket,
            "min_count": min_count,
            "pretrained_vec_file": pretrained_vec_file,
            "num_classes": self.num_classes,
        }

        return Partitions(train_ds, val_ds, test_ds)
