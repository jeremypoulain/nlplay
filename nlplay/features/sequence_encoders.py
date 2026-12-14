"""
Text → token id sequences, the same interface for every tokenizer so that models and datasets do not depend on it.
The texts are expected to be cleaned already (e.g. by the DSManager preprocessed cache), the encoders apply no
normalization of their own, so that every tokenizer sees the same text.
"""
import json
from collections import Counter
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    # Type only: tokenizers is optional (nlplay-ml[hf] extra) and imported lazily in _tokenizers().
    from tokenizers import Tokenizer

PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"


def _tokenizers():
    # tokenizers is optional (nlplay-ml[hf] extra): WordEncoder must import and run without it, only
    # ByteBPEEncoder needs it (see nlplay.experiments.tuning._optuna for the same pattern).
    try:
        import tokenizers
    except ImportError as error:
        raise ImportError('ByteBPEEncoder requires tokenizers: pip install "nlplay-ml[hf]"') from error
    return tokenizers


def _without_pad_added_token(tokenizer):
    # The BPE vocabulary holds <pad> at id 0, but registering it as an added (special) token makes
    # encode produce id 0 for the literal text "<pad>", although padding must never come from content.
    # Drop only that added-token entry (the vocabulary id stays), so the literal string is encoded
    # as ordinary byte-level text by both the trained and a loaded tokenizer.
    serialized = json.loads(tokenizer.to_str())
    added = serialized.get("added_tokens") or []
    kept = [token for token in added if token.get("content") != PAD_TOKEN]
    if len(kept) == len(added):
        return tokenizer
    serialized["added_tokens"] = kept
    return _tokenizers().Tokenizer.from_str(json.dumps(serialized))


class SequenceEncoder:
    """
    Base interface: fit on the train texts only, then encode any text into unpadded int32 id arrays.
    The padding id is always 0 and is never produced by encode.
    """

    padding_idx = 0

    def fit(self, texts: Iterable[str]) -> "SequenceEncoder":
        raise NotImplementedError

    def encode(self, texts: Sequence[str]) -> list[np.ndarray]:
        raise NotImplementedError

    def fit_encode(self, texts: Sequence[str]) -> list[np.ndarray]:
        return self.fit(texts).encode(texts)

    @property
    def vocab_size(self) -> int:
        """Number of ids, padding included, i.e. the embedding table size."""
        raise NotImplementedError

    @property
    def vocab(self) -> dict[str, int]:
        """Token → id, e.g. for get_pretrained_vecs."""
        raise NotImplementedError

    @property
    def name(self) -> str:
        """Short description for logs and benchmark reports, e.g. bytebpe-16000."""
        raise NotImplementedError


class WordEncoder(SequenceEncoder):
    """
    Word level ids from a whitespace split of the cleaned text, ids by decreasing train frequency.
    Unknown words map to <unk> (id 1).
    """

    unk_idx = 1

    def __init__(self, max_vocab: int | None = None, min_freq: int = 1):
        """
        :param max_vocab: maximum number of ids, <pad> and <unk> included, None for no limit.
        :param min_freq: minimum train frequency of a word.
        """
        if max_vocab is not None and max_vocab < 3:
            raise ValueError("max_vocab must leave room for at least one word besides <pad> and <unk>")
        self.max_vocab = max_vocab
        self.min_freq = min_freq
        self._vocab = None

    def fit(self, texts: Iterable[str]) -> "WordEncoder":
        counts = Counter(word for text in texts for word in text.split())
        # Ties are broken alphabetically so that the ids do not depend on the text order.
        # The reserved tokens keep ids 0 and 1 even when they occur in the texts, so they are
        # excluded here and literal occurrences encode as <unk> rather than padding.
        words = sorted(
            (w for w, c in counts.items() if c >= self.min_freq and w not in (PAD_TOKEN, UNK_TOKEN)),
            key=lambda w: (-counts[w], w),
        )
        if self.max_vocab is not None:
            words = words[: self.max_vocab - 2]
        self._vocab = {PAD_TOKEN: 0, UNK_TOKEN: 1, **{w: i for i, w in enumerate(words, start=2)}}
        return self

    def encode(self, texts: Sequence[str]) -> list[np.ndarray]:
        vocab = self._fitted_vocab()
        # Literal reserved tokens are content like any unknown word: ids 0 and 1 are never emitted
        # for <pad> (only <unk> text itself maps to 1, through the unknown-word path).
        return [
            np.fromiter(
                (self.unk_idx if w in (PAD_TOKEN, UNK_TOKEN) else vocab.get(w, self.unk_idx) for w in text.split()),
                dtype=np.int32,
            )
            for text in texts
        ]

    @property
    def vocab_size(self) -> int:
        return len(self._fitted_vocab())

    @property
    def vocab(self) -> dict[str, int]:
        return self._fitted_vocab()

    @property
    def name(self) -> str:
        return f"word-{self.vocab_size}"

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf8") as f:
            json.dump({"max_vocab": self.max_vocab, "min_freq": self.min_freq, "vocab": self._fitted_vocab()}, f)

    @classmethod
    def load(cls, path: str) -> "WordEncoder":
        with open(path, encoding="utf8") as f:
            state = json.load(f)
        encoder = cls(state["max_vocab"], state["min_freq"])
        encoder._vocab = state["vocab"]
        return encoder

    def _fitted_vocab(self) -> dict[str, int]:
        if self._vocab is None:
            raise RuntimeError("the encoder must be fitted first")
        return self._vocab


class ByteBPEEncoder(SequenceEncoder):
    """
    Byte level BPE (GPT-2 style pre-tokenization) trained with HF tokenizers, no unknown tokens.
    Saved in the tokenizer.json format, so that any compatible tokenizer (e.g. SuperBPE) can be loaded the same way.
    """

    def __init__(self, vocab_size: int = 16000, min_frequency: int = 2):
        """
        :param vocab_size: number of ids, <pad> and the 256 byte tokens included.
        :param min_frequency: minimum train frequency of a merge.
        """
        self.target_vocab_size = vocab_size
        self.min_frequency = min_frequency
        self.tokenizer = None

    def fit(self, texts: Iterable[str]) -> "ByteBPEEncoder":
        tokenizers = _tokenizers()
        tokenizer = tokenizers.Tokenizer(tokenizers.models.BPE())
        tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.ByteLevel(add_prefix_space=True)
        tokenizer.decoder = tokenizers.decoders.ByteLevel()
        trainer = tokenizers.trainers.BpeTrainer(
            vocab_size=self.target_vocab_size,
            min_frequency=self.min_frequency,
            special_tokens=[PAD_TOKEN],
            initial_alphabet=tokenizers.pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
        )
        tokenizer.train_from_iterator(texts, trainer)
        self.tokenizer = _without_pad_added_token(tokenizer)
        return self

    def encode(self, texts: Sequence[str]) -> list[np.ndarray]:
        encodings = self._fitted_tokenizer().encode_batch(list(texts), add_special_tokens=False)
        return [np.asarray(e.ids, dtype=np.int32) for e in encodings]

    def decode(self, ids: Sequence[int]) -> str:
        return self._fitted_tokenizer().decode(list(ids))

    @property
    def vocab_size(self) -> int:
        return self._fitted_tokenizer().get_vocab_size()

    @property
    def vocab(self) -> dict[str, int]:
        return self._fitted_tokenizer().get_vocab()

    @property
    def name(self) -> str:
        return f"bytebpe-{self.vocab_size}"

    def save(self, path: str) -> None:
        self._fitted_tokenizer().save(path)

    @classmethod
    def load(cls, path: str) -> "ByteBPEEncoder":
        tokenizer = _tokenizers().Tokenizer.from_file(path)
        if tokenizer.token_to_id(PAD_TOKEN) != cls.padding_idx:
            raise ValueError(f"{path} must map {PAD_TOKEN} to id {cls.padding_idx}")
        encoder = cls(tokenizer.get_vocab_size())
        encoder.tokenizer = _without_pad_added_token(tokenizer)
        return encoder

    def _fitted_tokenizer(self) -> "Tokenizer":
        if self.tokenizer is None:
            raise RuntimeError("the encoder must be fitted first")
        return self.tokenizer
