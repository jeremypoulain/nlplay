"""
Optuna hyperparameter search of a sequence model (recurrent, block or encoder) on IMDB, with the split and
tokenizers of benchmark_script.py.
The trials train on the train part and are ranked on the validation part, with one fixed seed so that they differ
by their values only, and the pruner stops unpromising trials after an epoch. The test partition is only used at
the end: the best values are retrained with several seeds and reported on it, as in the benchmark.
The study is stored in SQLite, the same command with the same --study-name resumes an interrupted search.

Parallel search: small models leave most of a recent GPU idle, so several workers can share one study. Start them
with the same --study-name and a journal storage (safe for concurrent processes), a distinct --worker-id each (it
offsets the sampler seed, so the workers do not suggest the same trials) and no final seeds, then run the final
seeds once with --n-trials 0:

    for w in 0 1 2 3; do python optuna_search_script.py --model SRU --storage journal:sru.log --worker-id $w \
        --final-seeds & done; wait
    python optuna_search_script.py --model SRU --storage journal:sru.log --n-trials 0

On Ampere and newer GPUs the float32 matrix products use TF32, which is faster and does not change the ranking
of the trials. Requires optuna (pip install optuna).
"""
import argparse
import logging
import math
import os
import time

import optuna
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

from nlplay.data.cache import DS, WV, DSManager, WordVectorsManager
from nlplay.experiments.benchmark import run_torch, summarize
from nlplay.experiments.tuning import PRUNERS, SAMPLERS, create_study, make_objective
from nlplay.features.sequence_encoders import ByteBPEEncoder, WordEncoder
from nlplay.features.text_cleaner import base_cleaner
from nlplay.models.pytorch.classifiers.mingru import MinGRUBlockClassifier, MinGRUClassifier
from nlplay.models.pytorch.classifiers.minlstm import MinLSTMBlockClassifier, MinLSTMClassifier
from nlplay.models.pytorch.classifiers.modern_encoder import ModernEncoderClassifier
from nlplay.models.pytorch.classifiers.qrnn import QRNN
from nlplay.models.pytorch.classifiers.sru.sru_model import SRUClassifier
from nlplay.models.pytorch.optimizer.schedules import cosine_decay
from nlplay.models.pytorch.pretrained import get_pretrained_vecs
from nlplay.models.pytorch.sequence_dataset import SequenceDataset
from nlplay.models.pytorch.utils import weight_decay_param_groups

logging.basicConfig(format='%(asctime)s %(message)s', level=logging.INFO, datefmt="%Y-%m-%d %H:%M:%S")

val_size = 0.1
max_len = 400
batch_size = 32
output_root = os.path.join(os.path.expanduser("~"), "nlplay_benchmarks", "optuna")

# Tokenizer conditions: the encoder and the pretrained word vectors its embeddings start from, random if None.
# With vectors, the embedding size is theirs instead of a searched value.
encoders = {
    "word-20k": (lambda: WordEncoder(max_vocab=20000), None),
    "word-20k-glove100": (lambda: WordEncoder(max_vocab=20000), WV.GLOVE_EN6B_100.value),
    "word-20k-glove300": (lambda: WordEncoder(max_vocab=20000), WV.GLOVE_EN6B_300.value),
    "bytebpe-16k": (lambda: ByteBPEEncoder(vocab_size=16000), None),
}


# --mixed-precision choices as PytorchModelTrainer use_mixed_precision values
MIXED_PRECISION = {"off": False, "auto": True, "bf16": "bf16", "fp16": "fp16"}


def suggest_embedding(trial, vecs):
    """Embedding size: that of the pretrained vectors, or a searched value for random embeddings."""
    if vecs is not None:
        return vecs.shape[1]
    return trial.suggest_categorical("embedding_size", [64, 100, 128, 192])


def suggest_recurrent(trial):
    return dict(
        hidden_size=trial.suggest_categorical("hidden_size", [64, 96, 128, 192, 256]),
        num_layers=trial.suggest_int("num_layers", 1, 3),
        dropout=trial.suggest_float("dropout", 0.0, 0.5),
    )


def suggest_block(trial):
    return dict(
        d_model=trial.suggest_categorical("d_model", [128, 192, 256, 384]),
        num_layers=trial.suggest_int("num_layers", 2, 6),
        dropout=trial.suggest_float("dropout", 0.0, 0.3),
        embedding_dropout=trial.suggest_float("embedding_dropout", 0.0, 0.3),
    )


def mingru(trial, vocab_size, num_classes, vecs=None):
    return MinGRUClassifier(num_classes, vocab_size, suggest_embedding(trial, vecs), bidirectional=True,
                            pretrained_vec=vecs, **suggest_recurrent(trial))


def minlstm(trial, vocab_size, num_classes, vecs=None):
    return MinLSTMClassifier(num_classes, vocab_size, suggest_embedding(trial, vecs), bidirectional=True,
                             pretrained_vec=vecs, **suggest_recurrent(trial))


def qrnn(trial, vocab_size, num_classes, vecs=None):
    space = suggest_recurrent(trial)
    return QRNN(num_classes, vocab_size, suggest_embedding(trial, vecs), drop_out=space["dropout"], pooling="fo",
                kernel_size=trial.suggest_categorical("kernel_size", [2, 3]), num_layers=space["num_layers"],
                hidden_size=space["hidden_size"], dense=False, pretrained_vec=vecs)


def sru(trial, vocab_size, num_classes, vecs=None):
    return SRUClassifier(num_classes, vocab_size, suggest_embedding(trial, vecs), pretrained_vec=vecs,
                         **suggest_recurrent(trial))


def mingru_block(trial, vocab_size, num_classes, vecs=None):
    return MinGRUBlockClassifier(num_classes, vocab_size, suggest_embedding(trial, vecs), pretrained_vec=vecs,
                                 **suggest_block(trial))


def minlstm_block(trial, vocab_size, num_classes, vecs=None):
    return MinLSTMBlockClassifier(num_classes, vocab_size, suggest_embedding(trial, vecs), pretrained_vec=vecs,
                                  **suggest_block(trial))


def modern_encoder(trial, vocab_size, num_classes, vecs=None):
    return ModernEncoderClassifier(num_classes, vocab_size, suggest_embedding(trial, vecs), pretrained_vec=vecs,
                                   num_heads=trial.suggest_categorical("num_heads", [4, 8]), **suggest_block(trial))


models = {"MinGRU": mingru, "MinLSTM": minlstm, "QRNN": qrnn, "SRU": sru, "MinGRU-Block": mingru_block,
          "MinLSTM-Block": minlstm_block, "ModernEncoder": modern_encoder}


def make_build(make_model, vocab_size, num_classes, epochs, steps_per_epoch, vecs=None):
    """build(trial) of make_objective and run_torch: the model and the AdamW + warmup cosine recipe."""
    def build(trial):
        model = make_model(trial, vocab_size, num_classes, vecs)
        lr = trial.suggest_float("lr", 1e-4, 1e-2, log=True)
        weight_decay = trial.suggest_float("weight_decay", 1e-5, 1e-1, log=True)
        warmup_ratio = trial.suggest_float("warmup_ratio", 0.0, 0.1)
        optimizer = torch.optim.AdamW(weight_decay_param_groups(model, weight_decay), lr=lr)
        # The schedule spans the configured epochs, a pruned or early stopped trial ends before its floor
        total_steps = epochs * steps_per_epoch
        schedule = cosine_decay(total_steps, warmup_steps=math.ceil(warmup_ratio * total_steps))
        return model, optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)

    return build


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=list(models), default="MinGRU")
    parser.add_argument("--tokenizer", choices=list(encoders), default="word-20k")
    parser.add_argument("--n-trials", type=int, default=30, help="trials of this run, added to a resumed study")
    parser.add_argument("--timeout", type=float, default=None, help="stop starting trials after these seconds")
    parser.add_argument("--epochs", type=int, default=5, help="maximum epochs of a trial")
    parser.add_argument("--patience", type=int, default=2, help="early stopping patience of a trial")
    parser.add_argument("--monitor", default="accuracy", help="validation metric of the trials")
    parser.add_argument("--pruner", choices=PRUNERS, default="hyperband")
    parser.add_argument("--sampler", choices=SAMPLERS, default="tpe",
                        help="tpe: multivariate TPE, gp: Gaussian process (few numeric parameters)")
    parser.add_argument("--train-fraction", type=float, default=1.0,
                        help="stratified share of the train part the trials train on, the final seeds use all of it")
    parser.add_argument("--seed", type=int, default=0, help="seed of every trial and of the sampler")
    parser.add_argument("--final-seeds", nargs="*", type=int, default=[0, 1, 2],
                        help="seeds of the final runs of the best values on test, none to skip them")
    parser.add_argument("--study-name", default=None,
                        help="name of the study, <model>_<tokenizer>_<monitor> by default")
    parser.add_argument("--storage", default=None,
                        help="Optuna storage URL, or journal:<file> for a journal file shared by parallel workers, "
                             "a SQLite file in the output folder by default")
    parser.add_argument("--mixed-precision", choices=["off", "auto", "bf16", "fp16"], default="off",
                        help="trainer mixed precision: auto is bfloat16 on Ampere and newer, float16 on Turing and "
                             "Volta, float32 on older GPUs such as Pascal")
    parser.add_argument("--worker-id", type=int, default=0,
                        help="index of a parallel worker, offsets the sampler seed (not the training seed)")
    args = parser.parse_args()
    # TF32 matrix products on Ampere and newer GPUs, no effect on older GPUs and on CPU
    torch.set_float32_matmul_precision("high")

    # The monitor is part of the default identity: scores of two metrics must not mix in one study.
    # An explicit name is checked against the monitor recorded on the stored study by create_study.
    study_name = args.study_name or f"{args.model}_{args.tokenizer}_{args.monitor}"
    output_folder = os.path.join(output_root, study_name)
    os.makedirs(output_folder, exist_ok=True)
    storage = args.storage or "sqlite:///" + os.path.join(output_folder, "study.db")
    if storage.startswith("journal:"):
        storage = optuna.storages.JournalStorage(
            optuna.storages.journal.JournalFileBackend(os.path.abspath(storage[len("journal:"):]))
        )

    # Same cleaned IMDB partitions and split as benchmark_script.py, the tokenizer is fitted once on train
    train_csv, _, test_csv = DSManager(DS.IMDB.value).get_partition_paths(base_cleaner)
    df_train, df_test = pd.read_csv(train_csv), pd.read_csv(test_csv)
    X, y = df_train.iloc[:, 0].fillna("").astype(str).tolist(), df_train.iloc[:, 1].to_numpy()
    X_test, y_test = df_test.iloc[:, 0].fillna("").astype(str).tolist(), df_test.iloc[:, 1].to_numpy()
    X_train, X_val, y_train, y_val = train_test_split(X, y, stratify=y, test_size=val_size, random_state=123)
    num_classes = int(y.max()) + 1
    make_encoder, word_vectors = encoders[args.tokenizer]
    encoder = make_encoder()
    encoder.fit(X_train)
    vecs = None
    if word_vectors is not None:
        dim = int(word_vectors.rsplit("_", 1)[1])
        vecs = get_pretrained_vecs(WordVectorsManager(word_vectors).get_wv_path(), encoder.vocab, dim=dim)
    train_ds = SequenceDataset(encoder.encode(X_train), y_train, max_len=max_len)
    val_ds = SequenceDataset(encoder.encode(X_val), y_val, max_len=max_len)
    if not 0 < args.train_fraction <= 1:
        parser.error("--train-fraction must be in (0, 1]")
    if args.train_fraction < 1:
        # Cheaper trials: a stratified subset of train, the validation part and the final runs are unchanged
        X_search, _, y_search, _ = train_test_split(X_train, y_train, stratify=y_train, train_size=args.train_fraction,
                                                    random_state=123)
        search_ds = SequenceDataset(encoder.encode(X_search), y_search, max_len=max_len)
    else:
        search_ds = train_ds

    # The schedule length of a build follows the dataset it trains on, the search subset or the full train part
    search_build = make_build(models[args.model], encoder.vocab_size, num_classes, args.epochs,
                              math.ceil(len(search_ds) / batch_size), vecs)
    build = make_build(models[args.model], encoder.vocab_size, num_classes, args.epochs,
                       math.ceil(len(train_ds) / batch_size), vecs)
    trainer_kwargs = dict(batch_size=batch_size, epochs=args.epochs, early_stopping_patience=args.patience,
                          use_mixed_precision=MIXED_PRECISION[args.mixed_precision],
                          report_train_accuracy=False)
    study = create_study(args.monitor, study_name=study_name, storage=storage, seed=args.seed + args.worker_id,
                         pruner=args.pruner, sampler=args.sampler, max_epochs=args.epochs)
    objective = make_objective(search_build, search_ds, val_ds, seed=args.seed, monitor=args.monitor,
                               model_output_folder=os.path.join(output_folder, "trials"), **trainer_kwargs)
    # A trial running out of GPU memory (large model, GPU shared by parallel workers) is recorded as failed
    # instead of stopping the worker, and its cached blocks are released for the next trials
    study.optimize(objective, n_trials=args.n_trials, timeout=args.timeout, gc_after_trial=True,
                   catch=(torch.OutOfMemoryError,),
                   callbacks=[lambda study, trial: torch.cuda.empty_cache()])

    trials = study.trials_dataframe()
    trials.to_csv(os.path.join(output_folder, "trials.csv"), index=False)
    states = trials["state"].value_counts().to_dict()
    logging.info("Study %s: %d trials %s, best value %.4f with %s", study_name, len(trials), states,
                 study.best_value, study.best_params)

    if args.final_seeds:
        # The best values with several seeds, scored on the test partition that the search did not see
        test_ds = SequenceDataset(encoder.encode(X_test), y_test, max_len=max_len)
        fixed = optuna.trial.FixedTrial(study.best_params)
        results_file = os.path.join(output_folder, "final_results.csv")
        run_torch(f"{args.model}-tuned", lambda: build(fixed), train_ds, val_ds, test_ds, seeds=args.final_seeds,
                  tokenizer=args.tokenizer, results_file=results_file, monitor=args.monitor,
                  model_output_folder=os.path.join(output_folder, "final"), **trainer_kwargs)
        with pd.option_context("display.width", 250, "display.max_columns", None, "display.precision", 4):
            print(summarize(pd.read_csv(results_file)))
    print("Results in", output_folder)


if __name__ == "__main__":
    start = time.perf_counter()
    main()
    logging.info("Done in %.0fs", time.perf_counter() - start)
