import logging
import time

import numpy as np

from nlplay.data.cache import load_word_vectors
from nlplay.utils.utils import get_elapsed_time

logger = logging.getLogger(__name__)


def get_pretrained_vecs(
    input_vec_file: str, target_vocab: dict, dim: int = 300, output_file=None
):

    start_time = time.time()

    # binary copy of the text vectors file, built on first use then memory-mapped
    words, np_w_vecs, meta = load_word_vectors(input_vec_file)
    if meta["dim"] != dim:
        raise ValueError(
            "{} holds vectors of dimension {}, not {}".format(input_vec_file, meta["dim"], dim)
        )

    # create word index dict from pretrained vectors, the last duplicate wins
    w_index = dict(zip(words, range(len(words)), strict=True))

    # initialize embedding matrix weights
    embedding_matrix = np.random.normal(meta["mean"], meta["std"], (len(target_vocab), dim))
    embedding_matrix[0] = np.zeros(dim)

    # recopy pretrained vect weights into embedding_matrix
    matches = [(v, w_index[k]) for k, v in target_vocab.items() if k in w_index]
    found_words = len(matches)
    if matches:
        target_idx, source_idx = map(np.asarray, zip(*matches, strict=True))
        embedding_matrix[target_idx] = np_w_vecs[source_idx]

    if output_file is not None:
        np.save(output_file, embedding_matrix)

    logger.info(
        "Matching words: {} - input vocab: {} - coverage: {}".format(
            found_words, len(target_vocab), found_words / len(target_vocab)
        )
    )
    logger.info(
        "Pretrained Vectors Preparation - Completed - Time elapsed: "
        + get_elapsed_time(start_time)
    )

    return embedding_matrix
