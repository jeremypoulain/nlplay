"""
ESIM on SNLI (entailment / neutral / contradiction): shared embedding and BiLSTM encoding of the premise
and hypothesis, dot-product alignment, local inference enhancement, BiLSTM composition, avg+max pooling
and an MLP head, see nlplay.models.pytorch.classifiers.esim. Use --model to select a ModernEncoder
cross-encoder or bi-encoder on the same splits. The best epoch is selected on the dev split
and the scores are reported on the test split.

SNLI is downloaded from the Hugging Face Hub by the DSManager cache (stanfordnlp/snli, the pairs without a
gold label dropped). To use the original Stanford release instead, unzip
https://nlp.stanford.edu/projects/snli/snli_1.0.zip and pass --data-dir to the folder holding
snli_1.0_train.tsv, snli_1.0_dev.tsv and snli_1.0_test.tsv. With --synthetic a small generated pair dataset is
trained on instead, to smoke-test the whole pipeline (data, pair batches, trainer) in seconds.
"""
import argparse
import logging
import math
import os

import numpy as np
import pandas as pd
import torch
from torch import nn

from nlplay.data.cache import DS, DSManager
from nlplay.features.sequence_encoders import WordEncoder
from nlplay.models.pytorch.classifiers.esim import ESIM
from nlplay.models.pytorch.classifiers.pair_encoder import BiEncoder, CrossEncoder
from nlplay.models.pytorch.optimizer.schedules import cosine_decay
from nlplay.models.pytorch.sequence_dataset import PairSequenceDataset
from nlplay.models.pytorch.trainer import PytorchModelTrainer
from nlplay.models.pytorch.utils import set_seed, weight_decay_param_groups

logging.basicConfig(format='%(asctime)s %(message)s', level=logging.INFO, datefmt="%Y-%m-%d %H:%M:%S")

LABELS = ["entailment", "neutral", "contradiction"]

# Model and training at repo scale (the paper uses 300d everywhere, Adam at 4e-4 and dropout 0.5 on
# 550k SNLI pairs with GloVe; the recipe below is the benchmark's AdamW + warmup cosine instead)
max_vocab = 30000
max_len = 100
embedding_size = 100
hidden_size = 128
dropout = 0.3
batch_size = 32
lr = 1e-3
weight_decay = 0.01
warmup_ratio = 0.05
early_stopping_patience = 3


def read_snli(path):
    df = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    df = df[df["gold_label"].isin(LABELS)]
    labels = df["gold_label"].map({label: i for i, label in enumerate(LABELS)}).to_numpy()
    return df["sentence1"].str.lower().tolist(), df["sentence2"].str.lower().tolist(), labels


def read_snli_cache(path):
    """A DSManager SNLI partition: label (0 entailment, 1 neutral, 2 contradiction), premise, hypothesis."""
    df = pd.read_csv(path, keep_default_na=False)
    df = df[df["label"].isin(range(len(LABELS)))]
    return (df["premise"].astype(str).str.lower().tolist(), df["hypothesis"].astype(str).str.lower().tolist(),
            df["label"].to_numpy(dtype="int64"))


def make_synthetic(n_train=600, n_val=150, n_test=150, seed=0):
    """Toy pairs with a learnable overlap logic: entailment keeps the premise animal and action,
    neutral keeps the animal with another action, contradiction changes the animal."""
    animals = ["dog", "cat", "bird", "fish", "horse", "duck"]
    actions = ["runs fast", "sleeps soundly", "sings loudly", "swims upstream", "jumps high", "walks slowly"]

    def pairs(n, rng):
        premises, hypotheses, labels = [], [], []
        for i in range(n):
            label = i % 3
            animal, action = animals[rng.integers(len(animals))], actions[rng.integers(len(actions))]
            other_animal = animals[(animals.index(animal) + 1 + rng.integers(len(animals) - 1)) % len(animals)]
            other_action = actions[(actions.index(action) + 1 + rng.integers(len(actions) - 1)) % len(actions)]
            premises.append(f"the {animal} {action} in the garden")
            hypotheses.append(
                f"the {animal} {action}" if label == 0
                else f"the {animal} {other_action} in the garden" if label == 1
                else f"the {other_animal} {action} in the garden"
            )
            labels.append(label)
        order = rng.permutation(n)
        return ([premises[i] for i in order], [hypotheses[i] for i in order], np.asarray(labels)[order])

    rng = np.random.default_rng(seed)
    return pairs(n_train, rng), pairs(n_val, rng), pairs(n_test, rng)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["esim", "cross-encoder", "bi-encoder"], default="esim")
    parser.add_argument("--calibration", choices=["temperature", "smart"],
                        help="post-hoc calibration fitted on the dev split")
    parser.add_argument("--synthetic", action="store_true", help="train on a small generated pair dataset")
    parser.add_argument("--data-dir", default=None,
                        help="folder of the Stanford snli_1.0_*.tsv files, the DSManager cache by default")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", default=os.path.expanduser("~/nlplay_benchmarks"),
                        help="parent output folder for the selected model")
    args = parser.parse_args()

    if args.synthetic:
        (p_train, h_train, y_train), (p_val, h_val, y_val), (p_test, h_test, y_test) = make_synthetic(seed=args.seed)
    elif args.data_dir is None:
        train_csv, val_csv, test_csv = DSManager(DS.SNLI.value).get_partition_paths()
        (p_train, h_train, y_train), (p_val, h_val, y_val), (p_test, h_test, y_test) = (
            read_snli_cache(train_csv), read_snli_cache(val_csv), read_snli_cache(test_csv)
        )
    else:
        p_train, h_train, y_train = read_snli(os.path.join(args.data_dir, "snli_1.0_train.tsv"))
        p_val, h_val, y_val = read_snli(os.path.join(args.data_dir, "snli_1.0_dev.tsv"))
        p_test, h_test, y_test = read_snli(os.path.join(args.data_dir, "snli_1.0_test.tsv"))

    # One vocabulary for both sentences, fitted on the train split only
    encoder = WordEncoder(max_vocab=max_vocab)
    encoder.fit(p_train + h_train)

    def to_dataset(premises, hypotheses, labels):
        return PairSequenceDataset(encoder.encode(premises), encoder.encode(hypotheses), labels, max_len=max_len)

    train_ds, val_ds, test_ds = to_dataset(p_train, h_train, y_train), to_dataset(p_val, h_val, y_val), \
        to_dataset(p_test, h_test, y_test)

    set_seed(args.seed)
    if args.model == "esim":
        model = ESIM(len(LABELS), encoder.vocab_size, embedding_size, hidden_size=hidden_size, dropout=dropout)
    else:
        model_cls = CrossEncoder if args.model == "cross-encoder" else BiEncoder
        model = model_cls(len(LABELS), encoder.vocab_size, embedding_size,
                          d_model=hidden_size, num_layers=2, num_heads=4, dropout=dropout)
    optimizer = torch.optim.AdamW(weight_decay_param_groups(model, weight_decay), lr=lr)
    total_steps = args.epochs * math.ceil(len(train_ds) / batch_size)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, cosine_decay(total_steps, warmup_steps=math.ceil(warmup_ratio * total_steps))
    )
    trainer = PytorchModelTrainer(
        model, nn.CrossEntropyLoss(), optimizer, lr_scheduler=scheduler,
        train_ds=train_ds, val_ds=val_ds, test_ds=test_ds,
        batch_size=batch_size, epochs=args.epochs, early_stopping_patience=early_stopping_patience,
        class_names=LABELS,
        calibrate=args.calibration or False,
        model_output_folder=os.path.join(args.output_dir, args.model),
    )
    trainer.train_evaluate(seed=args.seed)


if __name__ == "__main__":
    main()
# max_vocab = 30000
# max_len = 100
# embedding_size = 100
# hidden_size = 128
# dropout = 0.3
# batch_size = 32
# lr = 0.001
# weight_decay = 0.01
# warmup_ratio = 0.05
# early_stopping_patience = 3
# 2026-12-14 17:53:54 Test metrics :
# 2026-12-14 17:53:54    accuracy          : 0.800081
# 2026-12-14 17:53:54    f1_macro          : 0.799933
# 2026-12-14 17:53:54    roc_auc           : 0.933745
# 2026-12-14 17:53:54    log_loss          : 0.497924
# Val accuracy 0.808575 of the same checkpoint. Training stopped after epoch 6 of 10 (3h 25m) with the val
# accuracy still rising (0.7833, 0.7928, 0.7984, 0.8086 at epochs 3-6); the epoch 6 checkpoint was evaluated.
# Measured on an RTX 4080 SUPER
