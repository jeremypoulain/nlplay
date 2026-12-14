import logging
import re
import string
import time
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import LabelEncoder
from nlplay.utils.parlib import parallelApply
from nlplay.utils.utils import get_elapsed_time

logger = logging.getLogger(__name__)


class DataVectorizer(object):
    def __init__(self, preprocessing_function=None, preprocess_ncore=4,
                 ngram_range=(1, 2), min_df=5, max_df=0.95, stop_words='english', max_features=200000,
                 use_unk_tok=False, encode_label=False, punctuation_tokenizer=None):
        """

        :param preprocessing_function:
        :param preprocess_ncore:
        :param ngram_range:
        :param min_df:
        :param max_df:
        :param stop_words:
        :param max_features:
        :param use_unk_tok:
        :param encode_label:
        :param punctuation_tokenizer: split punctuation into its own tokens instead of the CountVectorizer
            default tokenizer (which drops one-character tokens). None keeps the historical coupling: the
            punctuation tokenizer without a preprocessing function, the default tokenizer with one. Pass
            True or False to choose the tokenizer independently of the preprocessing, so that enabling a
            preprocessed cache changes the stored texts but not the tokens.
        """
        if punctuation_tokenizer is not None and not isinstance(punctuation_tokenizer, bool):
            raise ValueError("punctuation_tokenizer must be True, False or None")
        self.punctuation_tokenizer = punctuation_tokenizer
        self.vectorizer = None
        self.ngram_range = ngram_range
        self.max_features = max_features
        self.min_df = min_df
        self.max_df = max_df
        self.stop_words = stop_words

        self.labels = None
        self.label_encoder = None
        self.encode_label = encode_label

        self.preprocess_func = preprocessing_function
        self.preprocess_ncore = preprocess_ncore

        self.vocab_size = None
        self.use_unk_tok = use_unk_tok

        self.padding_token = '<pad>'
        self.unknown_token = '<unk>'
        self.eos_token = '</s>'
        self.sos_token = '<s>'
        self.reserved_tokens = [self.padding_token, self.unknown_token, self.eos_token, self.sos_token]
        self._reset_vocabulary()
        self.unknown_index = self.w2index['<unk>']
        self.padding_index = self.w2index['<pad>']

    def _reset_vocabulary(self, tokens=()):
        # A copy: index2w grows with the fitted tokens, reserved_tokens must not
        self.index2w = [*self.reserved_tokens, *tokens]
        self.w2index = {token: index for index, token in enumerate(self.index2w)}


    def _build_vectorizer(self):
        # The tokenizer is chosen independently of the preprocessing unless punctuation_tokenizer is None,
        # which keeps the historical coupling (see __init__). getattr: an unpickled vectorizer from before
        # the attribute existed keeps the historical behaviour too.
        punctuation_tokenizer = getattr(self, "punctuation_tokenizer", None)
        use_punctuation = (self.preprocess_func is None if punctuation_tokenizer is None
                           else punctuation_tokenizer)
        if use_punctuation:
            re_tok = re.compile('([%s“”¨«»®´·º½¾¿¡§£₤‘’])' % string.punctuation)
            tokenizer = lambda x: re_tok.sub(r' \1 ', x).split()
            self.vectorizer = CountVectorizer(tokenizer=tokenizer, token_pattern=None,
                                              ngram_range=self.ngram_range, min_df=self.min_df, max_df=self.max_df,
                                              max_features=self.max_features, stop_words=self.stop_words,
                                              lowercase=True)
        else:
            self.vectorizer = CountVectorizer(tokenizer=None,
                                              ngram_range=self.ngram_range, min_df=self.min_df, max_df=self.max_df,
                                              max_features=self.max_features, stop_words=self.stop_words)

    def _set_analyzer(self):
        self._preprocess = self.vectorizer.build_preprocessor()
        self._tokenize = self.vectorizer.build_tokenizer()
        self._stop_words = self.vectorizer.get_stop_words()

    def load(self):
        raise NotImplementedError(
            "DataVectorizer has no standalone persistence, save its fitted vocabulary alongside the model as "
            "nlplay.models.pytorch.classifiers.exam does (load_exam_checkpoint)"
        )

    def save(self):
        raise NotImplementedError(
            "DataVectorizer has no standalone persistence, save its fitted vocabulary alongside the model as "
            "nlplay.models.pytorch.classifiers.exam does (load_exam_checkpoint)"
        )

    def fit_transform(self, X, y=None):
        logger.info("DataVectorizer.fit_transform running...")
        start_time = time.time()

        # Apply pre-processing function
        if self.preprocess_func:
            _X = parallelApply(X, self.preprocess_func, self.preprocess_ncore)
        else:
            _X = X
        if y is not None:
            if self.encode_label:
                self.label_encoder = LabelEncoder()
                _y = self.label_encoder.fit_transform(y)
                self.labels = self.label_encoder.classes_
            else:
                _y = np.asarray(y)

        self._build_vectorizer()
        self.vectorizer.fit_transform(_X)
        self._set_analyzer()
        # In the CountVectorizer's (sorted) order: the ids must not depend on the process' string hash seed,
        # and a refit replaces the previous vocabulary
        vocabulary = self.vectorizer.vocabulary_
        self._reset_vocabulary(sorted(vocabulary, key=vocabulary.get))
        self.vocab_size = len(self.index2w)

        # transform sentences into list of word indexes
        _X = self.texts_to_sequences(_X)

        logger.info("   DataVectorizer.fit_transform completed - Time elapsed: " + get_elapsed_time(start_time))

        if y is not None:
            return _X, _y
        else:
            return _X

    def transform(self, X, y=None):

        logger.info("   DataVectorizer.transform running...")
        start_time = time.time()

        # Apply pre-processing function
        if self.preprocess_func:
            _X = parallelApply(X, self.preprocess_func, self.preprocess_ncore)
        else:
            _X = X
        if y is not None and self.encode_label:
            _y = self.label_encoder.transform(y)
        else:
            _y = np.asarray(y)

        # transform sentences into list of word indexes
        _X = self.texts_to_sequences(_X)

        logger.info("   DataVectorizer.transform completed - Time elapsed: " + get_elapsed_time(start_time))

        if y is not None:
            return _X, _y
        else:
            return _X

    def texts_to_sequences(self, texts):
        """Transforms each text in texts to a sequence of integers.
        # Arguments
            texts: A list of texts (strings).

        # Returns
            A list of sequences.
        """
        return list(self.texts_to_sequences_generator(texts))

    def texts_to_sequences_generator(self, texts):
        for text in texts:
            if self.use_unk_tok:
                yield [self.w2index.get(word, self.unknown_index) for word in self.analyze(text)]
            else:
                yield [self.w2index[word] for word in self.analyze(text) if word in self.w2index]

    def analyze(self, text):
        """
        Terms of a text as the fitted CountVectorizer builds its vocabulary: same preprocessing, tokenizer,
        stop words and n-grams, so that no vocabulary term is missed when encoding.
        :param text: raw text.
        :returns: the n-grams starting at each token, in text order, so that truncating a sequence cuts the
            text rather than all the n-grams of one size.
        """
        tokens = self._tokenize(self._preprocess(text))
        if self._stop_words:
            tokens = [token for token in tokens if token not in self._stop_words]
        min_n, max_n = self.ngram_range
        return [
            " ".join(tokens[i:i + n])
            for i in range(len(tokens))
            for n in range(min_n, min(max_n, len(tokens) - i) + 1)
        ]

    def sequences_to_texts(self, sequences):
        """Transforms each sequence into a list of text.

        # Arguments
            sequences: A list of sequences (list of integers).

        # Returns
            A list of texts (strings)
        """
        return list(self.sequences_to_texts_generator(sequences))

    def sequences_to_texts_generator(self, sequences):
        for seq in sequences:
            yield [self.index2w[idx] for idx in seq]
