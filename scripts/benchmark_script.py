"""
Benchmark on IMDB: NBSVM and fastText as the floor, then the recurrent models for each tokenizer, several seeds each.
Every model uses the same split: the best epoch is selected on a validation part of the train partition, and the
scores are reported on the test partition. Results are appended to results.csv as the runs finish.
"""
import argparse
import logging
import math
import os
import re
import string
import time

import pandas as pd
import torch
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

from nlplay.data.cache import DS, WV, DSManager, WordVectorsManager
from nlplay.experiments.benchmark import (
    run_sklearn,
    run_torch,
    summarize,
    tokenizer_report,
)
from nlplay.features.leaf_mt import HARRIER_270M, IMDB_SENTIMENT_PROMPT, LeafMTEncoder
from nlplay.features.model2vec import Model2VecEncoder
from nlplay.features.sequence_encoders import ByteBPEEncoder, WordEncoder
from nlplay.features.text_cleaner import base_cleaner
from nlplay.models.pytorch.classifiers.ettin import ETTIN_17M
from nlplay.models.pytorch.classifiers.mingru import (
    MinGRUBlockClassifier,
    MinGRUClassifier,
)
from nlplay.models.pytorch.classifiers.minlstm import (
    MinLSTMBlockClassifier,
    MinLSTMClassifier,
)
from nlplay.models.pytorch.classifiers.modern_encoder import ModernEncoderClassifier
from nlplay.models.pytorch.classifiers.qrnn import QRNN
from nlplay.models.pytorch.classifiers.sru.sru_model import SRUClassifier
from nlplay.models.pytorch.classifiers.sru.srupp_model import SRUppClassifier
from nlplay.models.pytorch.optimizer.schedules import cosine_decay
from nlplay.models.pytorch.pretrained import get_pretrained_vecs
from nlplay.models.pytorch.sequence_dataset import SequenceDataset
from nlplay.models.pytorch.utils import weight_decay_param_groups
from nlplay.models.sklearn.classifiers.skl_fasttext import FastTextClassifier
from nlplay.models.sklearn.classifiers.skl_nbsvm import NBSVM

logging.basicConfig(format='%(asctime)s %(message)s', level=logging.INFO, datefmt="%Y-%m-%d %H:%M:%S")

# Benchmark settings
seeds = (0, 1, 2)
val_size = 0.1
max_len = 400
num_epochs = 5
early_stopping_patience = 2
batch_size = 32
lr = 1e-3
# "adamw-cosine" recipe: AdamW without decay on embeddings, norms and biases, linear warmup then cosine decay to 0
weight_decay = 0.01
warmup_ratio = 0.05
embedding_size = 100
target_accuracy = 0.85
output_folder = os.path.join(os.path.expanduser("~"), "nlplay_benchmarks", time.strftime("%Y%m%d_%H%M%S"))

# Tokenizer conditions: the encoder and the word vectors its embeddings start from, random if None.
# GloVe is a separate condition so that the tokenizer comparison does not mix in the pretraining.
encoders = {
    "word-20k": (lambda: WordEncoder(max_vocab=20000), None),
    "word-20k-glove": (lambda: WordEncoder(max_vocab=20000), WV.GLOVE_EN6B_100.value),
    "bytebpe-16k": (lambda: ByteBPEEncoder(vocab_size=16000), None),
    "bytebpe-8k": (lambda: ByteBPEEncoder(vocab_size=8000), None),
}


# --mixed-precision choices as PytorchModelTrainer use_mixed_precision values
MIXED_PRECISION = {"off": False, "auto": True, "bf16": "bf16", "fp16": "fp16"}

def sru(vocab_size, num_classes, vecs):
    return SRUClassifier(num_classes, vocab_size, embedding_size, hidden_size=128, num_layers=2, dropout=0.2,
                         pretrained_vec=vecs)


def srupp(vocab_size, num_classes, vecs):
    return SRUppClassifier(num_classes, vocab_size, embedding_size, hidden_size=128, proj_size=64, num_layers=2,
                           dropout=0.2, attn_dropout=0.1, pretrained_vec=vecs)


def qrnn(vocab_size, num_classes, vecs):
    return QRNN(num_classes, vocab_size, embedding_size, drop_out=0.2, pooling="fo", kernel_size=3, num_layers=2,
                hidden_size=96, dense=False, pretrained_vec=vecs)


def mingru(vocab_size, num_classes, vecs):
    return MinGRUClassifier(num_classes, vocab_size, embedding_size, hidden_size=120, num_layers=2, bidirectional=True,
                            dropout=0.2, pretrained_vec=vecs)


def mingru_block(vocab_size, num_classes, vecs):
    # Step 4 block at the 5M-10M parameter budget: the 100d embeddings are projected to d_model
    return MinGRUBlockClassifier(num_classes, vocab_size, embedding_size, d_model=256, num_layers=4, dropout=0.1,
                                 embedding_dropout=0.1, pretrained_vec=vecs)


def minlstm(vocab_size, num_classes, vecs):
    return MinLSTMClassifier(num_classes, vocab_size, embedding_size, hidden_size=120, num_layers=2, bidirectional=True,
                             dropout=0.2, pretrained_vec=vecs)


def minlstm_block(vocab_size, num_classes, vecs):
    return MinLSTMBlockClassifier(num_classes, vocab_size, embedding_size, d_model=256, num_layers=4, dropout=0.1,
                                  embedding_dropout=0.1, pretrained_vec=vecs)


def modern_encoder(vocab_size, num_classes, vecs):
    # NeoBERT layout at the block budget: every layer global, SwiGLU feed forward
    return ModernEncoderClassifier(num_classes, vocab_size, embedding_size, d_model=256, num_layers=6, num_heads=8,
                                   dropout=0.1, embedding_dropout=0.1, pretrained_vec=vecs)


def modern_encoder_alt(vocab_size, num_classes, vecs):
    # ModernBERT layout: alternating local/global attention with their RoPE thetas, GeGLU feed forward
    return ModernEncoderClassifier(num_classes, vocab_size, embedding_size, d_model=256, num_layers=6, num_heads=8,
                                   ffn_type="geglu", attention_pattern="alternating", local_window=128,
                                   rope_theta=160000.0, local_rope_theta=10000.0,
                                   dropout=0.1, embedding_dropout=0.1, pretrained_vec=vecs)


models = {"QRNN": qrnn, "MinGRU": mingru, "MinLSTM": minlstm, "SRU": sru, "SRU++": srupp,
          "MinGRU-Block": mingru_block, "MinLSTM-Block": minlstm_block,
          "ModernEncoder": modern_encoder, "ModernEncoder-Alt": modern_encoder_alt}

re_tok = re.compile("([%s“”¨«»®´·º½¾¿¡§£₤‘’])" % string.punctuation)


def make_optimizer(model, recipe, total_steps):
    """
    :param recipe: "adam", constant learning rate, or "adamw-cosine".
    :param total_steps: optimizer steps of the whole training, for the schedule.
    :returns: (optimizer,) or (optimizer, per step lr scheduler).
    """
    if recipe == "adam":
        return (torch.optim.Adam(model.parameters(), lr=lr),)
    optimizer = torch.optim.AdamW(weight_decay_param_groups(model, weight_decay), lr=lr)
    schedule = cosine_decay(total_steps, warmup_steps=math.ceil(warmup_ratio * total_steps))
    return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)


def nbsvm_tokenizer(text):
    # Punctuation kept as tokens, as in the NBSVM paper
    return re_tok.sub(r" \1 ", text).split()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=["NBSVM", "fastText", "LEAF-MT", "Harrier-270M", "Ettin-17M", "Potion-8M", *models],
                        default=None, help="models to run, excluding pretrained encoders by default")
    parser.add_argument("--leaf-dim", type=int, default=None, help="embedding dimensions to retain for LEAF-MT")
    parser.add_argument("--leaf-device", default=None, help="device for LEAF-MT embedding inference")
    parser.add_argument("--harrier-device", default=None, help="device for Harrier embedding inference")
    parser.add_argument("--harrier-batch-size", type=int, default=8, help="Harrier embedding batch size")
    parser.add_argument("--harrier-max-length", type=int, default=1024, help="Harrier token cap, including prompt")
    parser.add_argument("--ettin-device", default=None, help="device for Ettin-17M embedding inference")
    parser.add_argument("--ettin-max-length", type=int, default=None,
                        help="Ettin-17M token cap, the checkpoint limit (7999) by default")
    parser.add_argument("--tokenizers", nargs="+", choices=list(encoders), default=None,
                        help="tokenizer conditions of the recurrent models, all of them by default")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(seeds), help="seeds of every model")
    parser.add_argument("--epochs", type=int, default=num_epochs, help="maximum epochs, the schedule length")
    parser.add_argument("--patience", type=int, default=early_stopping_patience, help="early stopping patience")
    parser.add_argument("--mixed-precision", choices=["off", "auto", "bf16", "fp16"], default="off",
                        help="trainer mixed precision: auto is bfloat16 on Ampere and newer, float16 on Turing and "
                             "Volta, float32 on older GPUs such as Pascal")
    parser.add_argument("--recipe", choices=["adam", "adamw-cosine"], default="adam",
                        help="optimizer and learning rate schedule of the recurrent models")
    args = parser.parse_args()
    # TF32 matrix products on Ampere and newer GPUs, no effect on older GPUs and on CPU
    torch.set_float32_matmul_precision("high")
    seeds = tuple(args.seeds)
    num_epochs, early_stopping_patience = args.epochs, args.patience
    selected = args.models or ["NBSVM", "fastText", *models]
    selected_encoders = args.tokenizers or list(encoders)

    os.makedirs(output_folder, exist_ok=True)
    logging.info("Recipe %s, %d epochs, patience %d, seeds %s", args.recipe, num_epochs, early_stopping_patience,
                 seeds)
    results_file = os.path.join(output_folder, "results.csv")

    # Same cleaned text for every model and tokenizer
    train_csv, _, test_csv = DSManager(DS.IMDB.value).get_partition_paths(base_cleaner)
    df_train, df_test = pd.read_csv(train_csv), pd.read_csv(test_csv)
    X, y = df_train.iloc[:, 0].fillna("").astype(str).tolist(), df_train.iloc[:, 1].to_numpy()
    X_test, y_test = df_test.iloc[:, 0].fillna("").astype(str).tolist(), df_test.iloc[:, 1].to_numpy()
    X_train, X_val, y_train, y_val = train_test_split(X, y, stratify=y, test_size=val_size, random_state=123)
    num_classes = int(y.max()) + 1

    # Floor: linear models on word n-grams, trained on the same train part
    if "NBSVM" in selected:
        run_sklearn("NBSVM", lambda seed: make_pipeline(
            CountVectorizer(tokenizer=nbsvm_tokenizer, token_pattern=None, ngram_range=(1, 3)),
            NBSVM(random_state=seed)),
            X_train, y_train, X_test, y_test, seeds=seeds, results_file=results_file)
    if "fastText" in selected:
        run_sklearn("fastText", lambda seed: FastTextClassifier(wordNgrams=2, epoch=5, verbose=0),
                    X_train, y_train, X_test, y_test, seeds=seeds, results_file=results_file)
    pretrained = {
        "LEAF-MT": lambda: LeafMTEncoder(truncate_dim=args.leaf_dim, device=args.leaf_device),
        "Harrier-270M": lambda: LeafMTEncoder(
            model_name=HARRIER_270M, prompt=IMDB_SENTIMENT_PROMPT, device=args.harrier_device,
            # The checkpoint declares BF16. Use FP32 for CPU and Pascal compatibility.
            model_dtype="float32",
            batch_size=args.harrier_batch_size, max_seq_length=args.harrier_max_length,
        ),
        # No sentence-transformers config in the checkpoint: Transformer + mean pooling over all the tokens,
        # [CLS]/[SEP] included, built by SentenceTransformer
        "Ettin-17M": lambda: LeafMTEncoder(
            model_name=ETTIN_17M, device=args.ettin_device, max_seq_length=args.ettin_max_length,
        ),
        "Potion-8M": lambda: Model2VecEncoder(),
    }
    for name, make_encoder in pretrained.items():
        if name not in selected:
            continue
        encoder = make_encoder()
        start = time.perf_counter()
        train_vectors = encoder.fit_transform(X_train)
        test_vectors = encoder.transform(X_test)
        logging.info("%s loaded and encoded train and test in %.2fs", name, time.perf_counter() - start)
        label = f"{name} ({encoder.embedding_dim_}d, pretrained)"
        if name in ("Harrier-270M", "Ettin-17M"):
            label = f"{label} max_len={encoder.model_.max_seq_length}"
        del encoder
        run_sklearn(
            label,
            lambda seed: LogisticRegression(max_iter=1000, random_state=seed),
            train_vectors, y_train, test_vectors, y_test, seeds=seeds, results_file=results_file,
        )

    tokenizer_rows = []
    if not any(name in models for name in selected):
        selected_encoders = []
    for encoder_name in selected_encoders:
        make_encoder, word_vectors = encoders[encoder_name]
        encoder = make_encoder()
        start = time.time()
        encoder.fit(X_train)
        fit_seconds = time.time() - start
        train_ids = encoder.encode(X_train)
        tokenizer_rows.append(tokenizer_report(encoder, X_train, train_ids, fit_seconds, embedding_size))
        pd.DataFrame(tokenizer_rows).to_csv(os.path.join(output_folder, "tokenizers.csv"), index=False)

        train_ds = SequenceDataset(train_ids, y_train, max_len=max_len)
        val_ds = SequenceDataset(encoder.encode(X_val), y_val, max_len=max_len)
        test_ds = SequenceDataset(encoder.encode(X_test), y_test, max_len=max_len)
        vecs = None
        if word_vectors is not None:
            vecs = get_pretrained_vecs(WordVectorsManager(word_vectors).get_wv_path(), encoder.vocab,
                                       dim=embedding_size)

        for model_name, make_model in models.items():
            if model_name not in selected:
                continue
            def build(make_model=make_model, encoder=encoder, vecs=vecs, train_ds=train_ds):
                model = make_model(encoder.vocab_size, num_classes, vecs)
                # about one step per batch_size samples, the schedule holds its floor if an epoch runs a few more
                total_steps = num_epochs * math.ceil(len(train_ds) / batch_size)
                return model, *make_optimizer(model, args.recipe, total_steps)

            run_torch(model_name, build, train_ds, val_ds, test_ds, seeds=seeds, tokenizer=encoder_name,
                      target=target_accuracy, results_file=results_file, batch_size=batch_size, epochs=num_epochs,
                      early_stopping_patience=early_stopping_patience,
                      use_mixed_precision=MIXED_PRECISION[args.mixed_precision],
                      # One folder per tokenizer condition: checkpoint names hold only the model and seed,
                      # so a shared folder would let a later condition overwrite an earlier one's models.
                      model_output_folder=os.path.join(output_folder, "models", encoder_name))

    summary = summarize(pd.read_csv(results_file))
    summary.to_csv(os.path.join(output_folder, "summary.csv"), index=False)
    with pd.option_context("display.width", 250, "display.max_columns", None, "display.precision", 4):
        if tokenizer_rows:
            print(pd.DataFrame(tokenizer_rows))
        print(summary)
    print("Results in", output_folder)
