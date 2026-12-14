import gc
import logging
from pathlib import Path
import os
import re
import string
import time
from collections.abc import Sequence
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, TensorDataset
from scipy.sparse import coo_matrix, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from keras_preprocessing.text import Tokenizer
from keras_preprocessing import text
from nlplay.features.fasttext_features import FastTextFeaturizer, read_word_vectors
from nlplay.features.text_vectorizer import DataVectorizer
from nlplay.models.pytorch.sequence_dataset import SequenceDataset
from nlplay.models.pytorch.utils import encode_labels, label_classes
from nlplay.utils.parlib import parallelApply
from nlplay.utils.utils import get_elapsed_time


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
        rows, labels = zip(*batch)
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

        self.vectorizer = None
        logging.getLogger(__name__)

    def from_csv(
        self,
        train_file: str,
        test_file: str = None,
        val_file: str = None,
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

        logging.info("Starting Data Preparation...")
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

        train_ds = CSRDataset(self.X_train, encode_labels(self.y_train, self.classes_))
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
            test_ds = CSRDataset(self.X_test, encode_labels(self.y_test, self.classes_))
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
            val_ds = CSRDataset(self.X_val, encode_labels(self.y_val, self.classes_))

            gc.collect()

        logging.info(
            "Data Preparation Completed - Time elapsed: " + get_elapsed_time(start_time)
        )

        if self.val_file is not None or split_validation:
            if self.test_file is not None:
                return train_ds, test_ds, val_ds
            return train_ds, val_ds
        return train_ds

    def from_numpy(self, train_data_file, test_data_file=None, val_data_file=None):
        """Load partitions in train, test, validation order, as with from_csv."""
        datasets = []
        for split, filename in (("train", train_data_file), ("test", test_data_file), ("val", val_data_file)):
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
                    with np.load(filename, allow_pickle=True) as legacy:
                        X, y = csr_matrix(legacy["X"].item()), legacy["y"]
            setattr(self, f"X_{split}", X)
            setattr(self, f"y_{split}", y)
            datasets.append(CSRDataset(X, y))
        self.vocab_size = self.X_train.shape[1]
        self.classes_ = label_classes(self.y_train)
        self.num_classes = len(self.classes_)
        for dataset in datasets:
            dataset.labels = encode_labels(dataset.labels, self.classes_)
        return tuple(datasets) if len(datasets) > 1 else datasets[0]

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

        logging.getLogger(__name__)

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
        test_file: str = None,
        val_file: str = None,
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

        logging.info("Starting Data Preparation...")
        logging.info("  Training Data ...")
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
            logging.info("  Test Data ...")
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
                logging.info("  Validation Data ...")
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
        logging.info("Data Preparation Completed - Time elapsed: %s", get_elapsed_time(start_time))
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

        datasets = [self.r, self._presence_dataset(self.X_train, self.y_train, max_seq)]
        for split in ("test", "val"):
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
            datasets.append(self._presence_dataset(X, indices, max_seq))
        return tuple(datasets)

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
        test_data_file: str = None,
        val_data_file: str = None,
        ds_type="Dataset",
        ds_max_seq=None,
    ):
        """Read a saved sparse corpus and recompute ratios on the training partition."""
        for split, filename in (("train", train_data_file), ("test", test_data_file), ("val", val_data_file)):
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

        logging.basicConfig(
            format="%(asctime)s %(message)s",
            level=logging.DEBUG,
            datefmt="%Y-%m-%d %H:%M:%S",
        )

    def from_csv(
        self,
        train_file: str,
        test_file: str = None,
        val_file: str = None,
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
        self.tokenizer = Tokenizer(num_words=max_features, lower=False, filters="")
        self.tokenizer.fit_on_texts(texts)
        self.classes_ = label_classes(labels)
        self.num_classes = len(self.classes_)
        self.ngram_range = ngram_range
        self.token_indice = {}
        sequences = self.tokenizer.texts_to_sequences(texts)
        if ngram_range[1] > 1:
            ngrams = {gram for seq in sequences for n in range(2, ngram_range[1] + 1)
                      for gram in self.create_ngram_set(seq, n)}
            start = (max_features if max_features is not None else len(self.tokenizer.word_index)) + 1
            self.token_indice = {gram: i for i, gram in enumerate(sorted(ngrams), start)}
        self.vocab_size = max_features if max_features is not None else len(self.tokenizer.word_index) + 1
        if self.token_indice:
            self.vocab_size = max(self.token_indice.values()) + 1
        self.vocab = {word: i for word, i in self.tokenizer.word_index.items() if i < self.vocab_size}

        test = read(test_file) if test_file is not None else None
        datasets = []
        for split, data in (("train", (texts, labels)), ("test", test), ("val", validation)):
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
            datasets.append(self._as_dataset(X, encode_labels(y, self.classes_), ds_type))
        return tuple(datasets) if len(datasets) > 1 else datasets[0]

    @staticmethod
    def _as_dataset(X, y, ds_type):
        if ds_type == "TensorDataset":
            return TensorDataset(torch.as_tensor(X, dtype=torch.long), torch.as_tensor(y, dtype=torch.long))
        return NNDataset(X, y, max_seq=X.shape[1])

    def create_ngram_set(self, input_list, ngram_value=2):
        return set(zip(*(input_list[i:] for i in range(ngram_value))))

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

    def from_numpy(self, train_data_file, test_data_file=None, val_data_file=None, ds_type="TensorDataset",
                   tokenizer_file=None):
        """Load padded arrays and the tokenizer JSON placed alongside them by to_numpy."""
        path = Path(tokenizer_file) if tokenizer_file else Path(train_data_file).with_name("tokenizer.json")
        self.tokenizer = text.tokenizer_from_json(path.read_text(encoding="utf-8")) if path.is_file() else None
        datasets = []
        for split, filename in (("train", train_data_file), ("test", test_data_file), ("val", val_data_file)):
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
                        for key, i in zip(archive["ngram_keys"], archive["ngram_ids"])
                    } if "ngram_keys" in archive else {}
            setattr(self, f"X_{split}", X)
            setattr(self, f"y_{split}", y)
            datasets.append(self._as_dataset(X, encode_labels(y, self.classes_), ds_type))
        self.vocab = {} if self.tokenizer is None else {
            word: i for word, i in self.tokenizer.word_index.items() if i < self.vocab_size
        }
        return tuple(datasets) if len(datasets) > 1 else datasets[0]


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

        logging.getLogger(__name__)

    @staticmethod
    def _dataset(sequences, labels, max_seq, ds_type):
        if ds_type == "SequenceDataset":
            dataset = SequenceDataset(sequences, labels, max_len=max_seq, bucket=False)
            return dataset.sequences, dataset
        padded = pad_sequences(sequences, maxlen=max_seq, padding="post")
        if ds_type == "TensorDataset":
            return padded, TensorDataset(torch.from_numpy(padded).long(), torch.from_numpy(labels).long())
        return padded, NNDataset(padded, labels, max_seq=max_seq)

    def from_csv(
        self,
        train_file: str,
        test_file: str = None,
        val_file: str = None,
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
    ):

        logging.info("Starting Data Preparation ...")
        logging.info("  Training Data ...")
        start_time = time.time()

        np.random.seed(self.seed)
        self.vectorizer = DataVectorizer(
            preprocess_func,
            preprocess_ncore,
            ngram_range=ngram_range,
            min_df=min_df,
            max_df=max_df,
            max_features=max_features,
            stop_words=stop_words,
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
        self.X_train, train_ds = self._dataset(X, self.y_train, ds_max_seq, ds_type)
        del X, y
        gc.collect()

        self.vocab_size = self.vectorizer.vocab_size
        self.vocab = self.vectorizer.w2index
        self.num_classes = len(self.classes_)

        if self.test_file is not None:
            logging.info("  Test Data ...")
            df = pd.read_csv(self.test_file, sep=sep, encoding=encoding, header=header)
            X = df[df.columns[self.text_col_idx]].fillna("").tolist()
            y = df[df.columns[self.label_col_idx]].to_numpy(copy=True)
            del df

            X = self.vectorizer.transform(X)
            self.y_test = encode_labels(y, self.classes_)
            self.X_test, test_ds = self._dataset(X, self.y_test, ds_max_seq, ds_type)
            del X, y
            gc.collect()

        if (val_size > 0.0 and self.val_file is None) or self.val_file is not None:
            logging.info("  Validation Data ...")
            if self.val_file is not None:
                df = pd.read_csv(self.val_file, sep=sep, encoding=encoding, header=header)
                X_val = df[df.columns[self.text_col_idx]].fillna("").tolist()
                y_val = df[df.columns[self.label_col_idx]].to_numpy(copy=True)
                del df
            X_val = self.vectorizer.transform(X_val)
            self.y_val = encode_labels(y_val, self.classes_)
            self.X_val, val_ds = self._dataset(X_val, self.y_val, ds_max_seq, ds_type)
            del X_val, y_val
            gc.collect()

        logging.info(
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
            "num_classes": self.num_classes
        }
        if preprocess_func is not None:
            self.params.update({"preprocess_func": getattr(preprocess_func, "__name__", type(preprocess_func).__name__)})
        else:
            self.params.update({"preprocess_func": None})

        if self.val_file is not None or val_size > 0:
            if self.test_file is not None:
                return train_ds, test_ds, val_ds
            return train_ds, val_ds
        return train_ds


def encode_batch(features: Sequence[np.ndarray]) -> tuple[torch.Tensor, torch.Tensor]:
    """
    :param features: feature ids of each text, from FastTextFeaturizer.transform.
    :returns: (flat feature ids, offsets) for HashedFastText(x, offsets), no padding involved.
    """
    lengths = torch.tensor([len(f) for f in features], dtype=torch.long)
    offsets = torch.cat([torch.zeros(1, dtype=torch.long), lengths.cumsum(0)[:-1]])
    flat = np.concatenate(features) if len(features) else np.zeros(0, dtype=np.int64)
    return torch.as_tensor(flat, dtype=torch.long), offsets


class FastTextDataset(Dataset):
    """
    Variable length feature ids and labels, padded per batch by collate_fn, which the
    PytorchModelTrainer uses automatically.
    """

    def __init__(self, features: Sequence[np.ndarray], labels, padding_idx: int):
        """
        :param features: feature ids of each text, from FastTextFeaturizer.transform.
        :param labels: class index of each text.
        :param padding_idx: HashedFastText.padding_idx, i.e. FastTextFeaturizer.num_features.
        """
        if len(features) != len(labels):
            raise ValueError("features and labels must have the same length")
        self.features = features
        self.labels = torch.tensor(np.asarray(labels), dtype=torch.long)
        self.padding_idx = padding_idx

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]

    def collate_fn(self, batch):
        """
        :param batch: list of (feature ids, label).
        :returns: (feature ids padded to the longest text of the batch, labels).
        """
        features, labels = zip(*batch)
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

    def __init__(self, seed: int = 123):
        self.seed = seed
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
        return FastTextDataset(self.featurizer.transform(X), encode_labels(y, self.classes_), self.num_features)

    def from_csv(
        self,
        train_file: str,
        test_file: str = None,
        val_file: str = None,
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
        :returns: train_ds, then test_ds if test_file is given, then val_ds if val_file or val_size is given.
        """
        logging.info("Starting Data Preparation ...")
        logging.info("  Training Data ...")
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
        datasets = [train_ds]

        if test_file is not None:
            logging.info("  Test Data ...")
            datasets.append(self._to_dataset(*self._read_csv(test_file, *read_args)))

        if val_file is not None:
            X_val, y_val = self._read_csv(val_file, *read_args)
        if X_val is not None:
            logging.info("  Validation Data ...")
            datasets.append(self._to_dataset(X_val, y_val))
            del X_val, y_val
            gc.collect()

        self.num_classes = len(self.classes_)
        self.class_counts = train_ds.labels.bincount(minlength=self.num_classes).tolist()

        logging.info(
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

        return tuple(datasets) if len(datasets) > 1 else train_ds
