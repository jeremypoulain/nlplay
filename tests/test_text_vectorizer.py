import os
import subprocess
import sys
from collections import Counter

import numpy as np
import pandas as pd
import pytest

from nlplay.features.text_cleaner import base_cleaner, replace_en_contracted_forms_quick
from nlplay.features.text_vectorizer import DataVectorizer
from nlplay.models.pytorch.utils import char_vectorizer

texts = [
    "This movie is NOT good. Well-made, but I didn't like it!",
    "A very good movie, a well-made film (really).",
    "Not a bad film; I liked it: 10/10",
] * 3


@pytest.mark.parametrize("preprocess_func", [None, base_cleaner])
@pytest.mark.parametrize("stop_words", [None, "english"])
@pytest.mark.parametrize("ngram_range", [(1, 1), (1, 2), (1, 3), (2, 2)])
def test_encoding_keeps_every_vocabulary_term(preprocess_func, stop_words, ngram_range):
    vectorizer = DataVectorizer(preprocess_func, preprocess_ncore=1, ngram_range=ngram_range, min_df=1, max_df=1.0,
                                stop_words=stop_words)
    sequences = vectorizer.fit_transform(texts)
    analyzer = vectorizer.vectorizer.build_analyzer()
    cleaned = [preprocess_func(t) for t in texts] if preprocess_func else texts
    for text, ids in zip(cleaned, sequences):
        # every term the CountVectorizer counted, no more, whatever the tokenizer, case and n-grams
        assert Counter(vectorizer.index2w[i] for i in ids) == Counter(analyzer(text))


def test_ngrams_follow_the_text_order():
    vectorizer = DataVectorizer(ngram_range=(1, 2), min_df=1, max_df=1.0, stop_words=None)
    vectorizer.fit_transform(["a b c", "c b a"])
    assert vectorizer.analyze("A b, c") == ["a", "a b", "b", "b ,", ",", ", c", "c"]
    ids = vectorizer.transform(["a b c"])[0]
    assert vectorizer.sequences_to_texts([ids])[0] == ["a", "a b", "b", "b c", "c"]


def test_unknown_terms():
    vectorizer = DataVectorizer(ngram_range=(1, 1), min_df=1, max_df=1.0, stop_words=None, use_unk_tok=True)
    vectorizer.fit_transform(["a b c"])
    ids = vectorizer.transform(["a z c"])[0]
    assert vectorizer.sequences_to_texts([ids])[0] == ["a", "<unk>", "c"]


def test_contractions_and_html_order():
    assert replace_en_contracted_forms_quick("we're. i don't") == "we are. i do not"
    assert replace_en_contracted_forms_quick("john's book") == "john's book"
    assert base_cleaner("don&rsquo;t go") == base_cleaner("don't go")
    assert base_cleaner(None) == base_cleaner(np.nan) == base_cleaner(pd.NA) == ""


def test_character_vectorizer_preserves_spaces_and_reverse_order():
    result = char_vectorizer(["ab c"], {"a": 0, "b": 1, "c": 2}, 4)
    assert result.dtype == np.float32
    np.testing.assert_array_equal(result[0].argmax(axis=1), [2, 0, 1, 0])
    assert not result[0, 1].any()
    assert char_vectorizer(["a"], {"a": 0}, 0).shape == (1, 0, 1)


@pytest.mark.parametrize("method", ["load", "save"])
def test_persistence_is_not_silently_skipped(method):
    with pytest.raises(NotImplementedError, match="load_exam_checkpoint"):
        getattr(DataVectorizer(), method)()


def test_vocabulary_ids_do_not_depend_on_the_string_hash_seed():
    script = (
        "from nlplay.features.text_vectorizer import DataVectorizer\n"
        "v = DataVectorizer(min_df=1, ngram_range=(1, 1), stop_words=None)\n"
        "print(v.fit_transform(['the cat sat on the mat', 'a dog sat', 'zebra yak ox']), v.index2w)\n"
    )
    outputs = {
        subprocess.run(
            [sys.executable, "-c", script], env={**os.environ, "PYTHONHASHSEED": seed},
            capture_output=True, text=True, check=True,
        ).stdout
        for seed in ("1", "2", "3")
    }
    assert len(outputs) == 1


def test_refit_replaces_the_vocabulary_and_keeps_the_reserved_tokens():
    vectorizer = DataVectorizer(min_df=1, ngram_range=(1, 1), stop_words=None)
    vectorizer.fit_transform(["the cat sat", "a dog"])
    vectorizer.fit_transform(["zebra x", "yak"])
    assert vectorizer.index2w == ["<pad>", "<unk>", "</s>", "<s>", "x", "yak", "zebra"]
    assert vectorizer.w2index == {token: i for i, token in enumerate(vectorizer.index2w)}
    assert vectorizer.reserved_tokens == ["<pad>", "<unk>", "</s>", "<s>"]
    assert vectorizer.vocab_size == 7
