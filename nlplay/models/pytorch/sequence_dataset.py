"""
Unpadded token id sequences padded per batch, with length bucketed batches, for any SequenceEncoder.
Batches are (token ids, labels) like the other datasets, the models derive their mask from the padding id.
"""
import gc
import logging
import time
from collections.abc import Iterator, Sequence

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, Sampler

from nlplay.data.partitions import Partitions
from nlplay.features.sequence_encoders import SequenceEncoder
from nlplay.utils.parlib import parallelApply
from nlplay.utils.utils import get_elapsed_time
from nlplay.models.pytorch.utils import encode_labels, label_classes

logger = logging.getLogger(__name__)


def _truncate_sequences(sequences, max_len, truncating):
    if max_len is None:
        return sequences
    if max_len < 0:
        raise ValueError("max_len must be non-negative")
    if max_len == 0:
        return [s[:0] for s in sequences]
    return [s[-max_len:] if truncating == "pre" else s[:max_len] for s in sequences]


class LengthBucketBatchSampler(Sampler[list[int]]):
    """
    Batches of sequences of similar length, so that per batch padding adds few padding tokens.
    With shuffle, the indices are shuffled, split into pools of pool_batches batches, sorted by length within each
    pool, cut into batches, and the batch order is shuffled. Without shuffle, the batches follow the length order.
    """

    def __init__(
        self,
        lengths: Sequence[int],
        batch_size: int | None = None,
        max_tokens: int | None = None,
        shuffle: bool = True,
        pool_batches: int = 50,
        drop_last: bool = False,
        generator: torch.Generator | None = None,
    ):
        """
        :param lengths: length of each sequence, as padded in its batch.
        :param batch_size: maximum number of sequences per batch.
        :param max_tokens: maximum number of tokens per batch, padding included (batch size x longest sequence),
            a longer sequence gets a batch of its own. At least one of batch_size and max_tokens is required.
        :param pool_batches: batches per sorted pool, a larger pool pads less but batches are less random.
        :param drop_last: drop the last, smaller batch of each pool.
        :param generator: random generator, the torch global one if None.
        """
        if batch_size is None and max_tokens is None:
            raise ValueError("batch_size or max_tokens is required")
        if any(value is not None and value < 1 for value in (batch_size, max_tokens)) or pool_batches < 1:
            raise ValueError("batch_size, max_tokens and pool_batches must be positive")
        widths = np.maximum(np.asarray(lengths, dtype=np.int64), 1)
        self.widths = widths[:, None] if widths.ndim == 1 else widths
        self.lengths = self.widths.sum(axis=1)
        self.batch_size = batch_size
        self.max_tokens = max_tokens
        self.shuffle = shuffle
        self.pool_batches = pool_batches
        self.drop_last = drop_last
        self.generator = generator
        self._planned = None

    def _pool_size(self) -> int:
        if self.batch_size is not None:
            return self.batch_size * self.pool_batches
        mean_len = max(1, int(self.lengths.mean())) if len(self.lengths) else 1
        return max(1, self.max_tokens // mean_len) * self.pool_batches

    def _split(self, order: np.ndarray) -> list[list[int]]:
        """Cut indices sorted by length into batches."""
        batches, batch, widest = [], [], 0
        for idx in order.tolist():
            width = self.widths[idx]
            padded_width = np.maximum(widest, width)
            full = self.batch_size is not None and len(batch) == self.batch_size
            too_long = self.max_tokens is not None and batch and (len(batch) + 1) * padded_width.sum() > self.max_tokens
            if full or too_long:
                batches.append(batch)
                batch, padded_width = [], width
            batch.append(idx)
            widest = padded_width
        if batch and not (self.drop_last and self.batch_size is not None and len(batch) < self.batch_size):
            batches.append(batch)
        return batches

    def _plan(self) -> list[list[int]]:
        if not self.shuffle:
            return self._split(np.argsort(self.lengths, kind="stable"))
        perm = torch.randperm(len(self.lengths), generator=self.generator).numpy()
        pool_size = self._pool_size()
        batches = []
        for start in range(0, len(perm), pool_size):
            pool = perm[start: start + pool_size]
            batches.extend(self._split(pool[np.argsort(self.lengths[pool], kind="stable")]))
        order = torch.randperm(len(batches), generator=self.generator).tolist()
        return [batches[i] for i in order]

    def __iter__(self) -> Iterator[list[int]]:
        # The batches of the next epoch are planned in advance, so that __len__ is exact with max_tokens too
        batches = self._planned if self._planned is not None else self._plan()
        self._planned = None
        # Dataset indices in the order of the batches, for predictions to be put back in the dataset order
        self.last_order = [index for batch in batches for index in batch]
        yield from batches

    def __len__(self) -> int:
        if self._planned is None:
            self._planned = self._plan()
        return len(self._planned)

    def subset(self, indices: Sequence[int]) -> "LengthBucketBatchSampler":
        """
        The same batching over the sequences at indices, e.g. of a torch.utils.data.Subset: the batches hold
        positions in indices, i.e. indices of the Subset.
        """
        return LengthBucketBatchSampler(
            self.widths[np.asarray(indices, dtype=np.int64)], batch_size=self.batch_size, max_tokens=self.max_tokens,
            shuffle=self.shuffle, pool_batches=self.pool_batches, drop_last=self.drop_last, generator=self.generator,
        )


class SequenceDataset(Dataset):
    """
    Unpadded token id sequences and labels. collate_fn pads each batch to its longest sequence, and batch_sampler
    groups sequences of similar length, the PytorchModelTrainer uses both automatically.
    """

    def __init__(
        self,
        sequences: Sequence[np.ndarray],
        labels,
        padding_idx: int = 0,
        max_len: int | None = None,
        padding: str = "post",
        truncating: str = "pre",
        bucket: bool = True,
        max_tokens: int | None = None,
    ):
        """
        :param sequences: token ids of each text, e.g. from SequenceEncoder.encode.
        :param labels: class index of each text.
        :param padding_idx: padding id, SequenceEncoder.padding_idx.
        :param max_len: maximum sequence length, None for no truncation.
        :param padding: "post" (right) or "pre" (left) padding. The models read their mask from the padding id, so
            the side only matters to models that are not mask aware.
        :param truncating: "pre" keeps the end of longer sequences, "post" keeps their beginning.
        :param bucket: batch sequences of similar length together, see LengthBucketBatchSampler.
        :param max_tokens: token budget per batch instead of the trainer batch size (needs bucket).
        """
        if len(sequences) != len(labels):
            raise ValueError("sequences and labels must have the same length")
        if padding not in ("pre", "post") or truncating not in ("pre", "post"):
            raise ValueError("padding and truncating must be 'pre' or 'post'")
        if max_tokens is not None and not bucket:
            raise ValueError("max_tokens needs bucket=True")
        self.sequences = sequences = _truncate_sequences(sequences, max_len, truncating)
        self.labels = torch.tensor(np.asarray(labels), dtype=torch.long)
        self.lengths = np.fromiter((len(s) for s in sequences), dtype=np.int64, count=len(sequences))
        self.padding_idx = padding_idx
        self.padding = padding
        self.bucket = bucket
        self.max_tokens = max_tokens

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        return self.sequences[idx], self.labels[idx]

    def collate_fn(self, batch):
        """
        :param batch: list of (token ids, label).
        :returns: (token ids of shape (batch, longest sequence), labels), at least one position wide.
        """
        # strict=False: an item may carry extra trailing fields (e.g. a weight) that zip truncates, as before
        sequences, labels = zip(*batch, strict=False)
        width = max(1, max(len(s) for s in sequences))
        x = torch.full((len(sequences), width), self.padding_idx, dtype=torch.long)
        for i, s in enumerate(sequences):
            if len(s):
                ids = torch.as_tensor(s, dtype=torch.long)
                if self.padding == "post":
                    x[i, : len(s)] = ids
                else:
                    x[i, width - len(s):] = ids
        return x, torch.stack(labels)

    def batch_sampler(self, batch_size: int, shuffle: bool) -> LengthBucketBatchSampler | None:
        """
        :returns: the batch sampler the trainer uses, None for plain batches of batch_size in dataset order.
        """
        if not self.bucket:
            return None
        if self.max_tokens is not None:
            return LengthBucketBatchSampler(self.lengths, max_tokens=self.max_tokens, shuffle=shuffle)
        return LengthBucketBatchSampler(self.lengths, batch_size=batch_size, shuffle=shuffle)


class PairSequenceDataset(Dataset):
    """
    Unpadded token id pairs, e.g. (premise, hypothesis) for ESIM. collate_fn pads each sentence of the pair
    to the longest one in its batch on its own side, and returns ((premise ids, hypothesis ids), labels), the
    tuple inputs the trainer passes to the model as separate arguments. Bucketing uses the combined length.
    """

    def __init__(
        self,
        premise_sequences: Sequence[Sequence],
        hypothesis_sequences: Sequence[Sequence],
        labels,
        padding_idx: int = 0,
        max_len: int | tuple[int, int] | None = None,
        padding: str = "post",
        truncating: str = "pre",
        bucket: bool = True,
        max_tokens: int | None = None,
    ):
        """
        :param max_len: truncation length of each sentence, or a (premise, hypothesis) pair of them.
        :param max_tokens: token budget per batch over the combined lengths, see SequenceDataset.
        """
        if not (len(premise_sequences) == len(hypothesis_sequences) == len(labels)):
            raise ValueError("premise, hypothesis and label sequences have to be the same length")
        if padding not in ("pre", "post") or truncating not in ("pre", "post"):
            raise ValueError("padding and truncating must be 'pre' or 'post'")
        if max_tokens is not None and not bucket:
            raise ValueError("max_tokens needs bucket=True")
        if isinstance(max_len, tuple):
            if len(max_len) != 2:
                raise ValueError("max_len must be an int or a (premise, hypothesis) pair")
            max_premise_len, max_hypothesis_len = max_len
        else:
            max_premise_len = max_hypothesis_len = max_len

        self.premise_sequences = _truncate_sequences(premise_sequences, max_premise_len, truncating)
        self.hypothesis_sequences = _truncate_sequences(hypothesis_sequences, max_hypothesis_len, truncating)
        self.labels = torch.tensor(np.asarray(labels), dtype=torch.long)
        self.premise_lengths = np.fromiter(
            (len(s) for s in self.premise_sequences), dtype=np.int64, count=len(self.premise_sequences)
        )
        self.hypothesis_lengths = np.fromiter(
            (len(s) for s in self.hypothesis_sequences), dtype=np.int64, count=len(self.hypothesis_sequences)
        )
        # The bucket sampler sees the combined length of a pair
        self.lengths = self.premise_lengths + self.hypothesis_lengths
        self.padding_idx = padding_idx
        self.padding = padding
        self.bucket = bucket
        self.max_tokens = max_tokens

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return (self.premise_sequences[idx], self.hypothesis_sequences[idx]), self.labels[idx]

    def _pad(self, sequences):
        width = max(1, max(len(s) for s in sequences))
        x = torch.full((len(sequences), width), self.padding_idx, dtype=torch.long)
        for i, s in enumerate(sequences):
            if len(s):
                ids = torch.as_tensor(s, dtype=torch.long)
                if self.padding == "post":
                    x[i, : len(s)] = ids
                else:
                    x[i, width - len(s):] = ids
        return x

    def collate_fn(self, batch):
        """
        :param batch: list of ((premise ids, hypothesis ids), label).
        :returns: ((premise, hypothesis) padded token ids, labels).
        """
        # strict=False: an item (or pair) may carry extra trailing fields (e.g. a weight) that zip truncates
        pairs, labels = zip(*batch, strict=False)
        premises, hypotheses = zip(*pairs, strict=False)
        return (self._pad(premises), self._pad(hypotheses)), torch.stack(labels)

    def batch_sampler(self, batch_size: int, shuffle: bool) -> LengthBucketBatchSampler | None:
        if not self.bucket:
            return None
        if self.max_tokens is not None:
            widths = np.column_stack((self.premise_lengths, self.hypothesis_lengths))
            return LengthBucketBatchSampler(widths, max_tokens=self.max_tokens, shuffle=shuffle)
        return LengthBucketBatchSampler(self.lengths, batch_size=batch_size, shuffle=shuffle)


class SequenceDatasetGenerator(object):
    """
    SequenceDatasets from csv files for any SequenceEncoder, fitted on the train partition only.
    """

    def __init__(self, encoder: SequenceEncoder, seed: int = 123):
        self.encoder = encoder
        self.seed = seed
        self.num_classes = None
        self.class_counts = None
        self.params = {}

    @property
    def vocab_size(self) -> int:
        return self.encoder.vocab_size

    @property
    def vocab(self) -> dict[str, int]:
        return self.encoder.vocab

    @property
    def padding_idx(self) -> int:
        return self.encoder.padding_idx

    @staticmethod
    def _read_csv(file, text_col_idx, label_col_idx, sep, encoding, header, preprocess_func, preprocess_ncore):
        df = pd.read_csv(file, sep=sep, encoding=encoding, header=header)
        texts = df[df.columns[text_col_idx]].fillna("")
        if preprocess_func is not None:
            texts = parallelApply(texts, preprocess_func, preprocess_ncore)
        X = [str(t) for t in texts]
        y = df[df.columns[label_col_idx]].to_numpy(copy=True)
        del df
        return X, y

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
        fit_encoder: bool = True,
        **dataset_kwargs,
    ):
        """
        :param val_size: share of the train file kept for validation (stratified) when val_file is None.
        :param fit_encoder: fit the encoder on the train texts, False to reuse an already fitted encoder.
        :param dataset_kwargs: SequenceDataset parameters (max_len, padding, truncating, bucket, max_tokens).
        :returns: Partitions(train, val, test) of SequenceDatasets, val None without val_file or val_size, test
            None without test_file.
        """
        logger.info("Starting Data Preparation ...")
        start_time = time.time()
        read_args = (text_col_idx, label_col_idx, sep, encoding, header, preprocess_func, preprocess_ncore)

        X, y = self._read_csv(train_file, *read_args)
        X_val, y_val = None, None
        if val_size > 0.0 and val_file is None:
            # create valid partition from train partition, keeping class distribution
            X, X_val, y, y_val = train_test_split(X, y, stratify=y, test_size=val_size, random_state=self.seed)

        if fit_encoder:
            logger.info("  Fitting the encoder ...")
            self.encoder.fit(X)

        self.classes_ = label_classes(y)

        def to_dataset(texts, labels):
            return SequenceDataset(self.encoder.encode(texts), encode_labels(labels, self.classes_),
                                   self.encoder.padding_idx, **dataset_kwargs)

        logger.info("  Training Data ...")
        train_ds = to_dataset(X, y)
        del X, y
        gc.collect()
        val_ds = test_ds = None

        if test_file is not None:
            logger.info("  Test Data ...")
            test_ds = to_dataset(*self._read_csv(test_file, *read_args))

        if val_file is not None:
            X_val, y_val = self._read_csv(val_file, *read_args)
        if X_val is not None:
            logger.info("  Validation Data ...")
            val_ds = to_dataset(X_val, y_val)
            del X_val, y_val
            gc.collect()

        self.num_classes = len(self.classes_)
        self.class_counts = train_ds.labels.bincount(minlength=self.num_classes).tolist()

        logger.info("Data Preparation Completed - Time elapsed: " + get_elapsed_time(start_time))

        self.params = {
            "seed": self.seed,
            "train_file": train_file,
            "test_file": test_file,
            "val_file": val_file,
            "val_size": val_size,
            "encoder": self.encoder.name,
            "vocabulary_size": self.vocab_size,
            "preprocess_func": getattr(preprocess_func, "__name__", type(preprocess_func).__name__)
            if preprocess_func is not None else None,
            "num_classes": self.num_classes,
            **dataset_kwargs,
        }

        return Partitions(train_ds, val_ds, test_ds)
