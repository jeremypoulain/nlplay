import json
import logging
import string
from pathlib import Path

import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import TensorDataset
from nlplay.data.cache import DSManager, DS
from nlplay.features.text_cleaner import base_cleaner
from nlplay.models.pytorch.classifiers.charcnn import CharCNN_Zhang
from nlplay.models.pytorch.trainer import PytorchModelTrainer
from nlplay.models.pytorch.utils import char_token_ids
from nlplay.utils.parlib import parallelApply

logging.basicConfig(
    format="%(asctime)s %(message)s", level=logging.DEBUG, datefmt="%Y-%m-%d %H:%M:%S"
)

# Text cleaning, when use_preprocessed_cache is True the cleaned csv files are
# cached on disk after the first run and loaded directly on the next ones
use_preprocessed_cache = True

# Keep the channel mapping stable across runs and save it alongside checkpoints.
vocab = string.ascii_lowercase + string.digits + string.punctuation + "\n"
char2idx = {char: index for index, char in enumerate(vocab)}

# Experiment parameters
max_seq = 1014
vocabulary_size = len(vocab)
num_epochs = 100
lr = 0.0001
batch_size = 128
num_classes = 2
model_mode = "small"
dropout = 0.1
num_workers = 4


def read_partition(path):
    frame = pd.read_csv(path, header=0)
    frame["sentence"] = frame["sentence"].fillna("")
    if not use_preprocessed_cache:
        frame["sentence"] = parallelApply(frame["sentence"], base_cleaner, 3)
    return frame


def to_dataset(frame):
    ids = char_token_ids(frame["sentence"].tolist(), char2idx, max_seq)
    labels = frame["label"].to_numpy(dtype="int64", copy=True)
    return TensorDataset(torch.from_numpy(ids), torch.from_numpy(labels))


def main():
    # Input data files
    ds = DSManager(DS.IMDB.value)
    train_csv, val_csv, test_csv = ds.get_partition_paths(
        base_cleaner if use_preprocessed_cache else None
    )

    df_train = read_partition(train_csv)
    if val_csv is None:
        df_train, df_val = train_test_split(
            df_train, test_size=0.1, stratify=df_train["label"], random_state=123,
        )
    else:
        df_val = read_partition(val_csv)

    train_ds = to_dataset(df_train)
    val_ds = to_dataset(df_val)
    test_ds = to_dataset(read_partition(test_csv))

    model = CharCNN_Zhang(
        num_classes=num_classes,
        vocabulary_size=vocabulary_size,
        model_mode=model_mode,
        max_seq_len=max_seq,
        dropout=dropout
    )

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = None

    trainer = PytorchModelTrainer(
        model,
        criterion,
        optimizer,
        lr_scheduler=scheduler,
        train_ds=train_ds,
        val_ds=val_ds,
        test_ds=test_ds,
        batch_size=batch_size,
        n_workers=num_workers,
        epochs=num_epochs,
        early_stopping_patience=5,
    )
    trainer.train_evaluate()
    checkpoint = Path(trainer.checkpoint_path)
    if checkpoint.is_file():
        checkpoint.with_suffix(".vocab.json").write_text(json.dumps(char2idx), encoding="utf-8")


if __name__ == "__main__":
    main()
# max_seq = 1014
# num_epochs = 100
# lr = 0.0001
# batch_size = 128
# num_classes = 2
# model_mode = 'small'
# dropout = 0.1
# scheduler = None
# 2026-12-14 18:40:32 ------------------------------------------
# 2026-12-14 18:40:32 ---              SUMMARY               ---
# 2026-12-14 18:40:32 ------------------------------------------
# 2026-12-14 18:40:32 Number of model parameters : 11335938
# 2026-12-14 18:40:32 Total Training Time: 5m 17s
# 2026-12-14 18:40:32 Total Time: 5m 17s
# 2026-12-14 18:40:32 Best Epoch: 17 - Val accuracy: 0.844800
# 2026-12-14 18:40:32 ------------------------------------------
# 2026-12-14 18:40:36 Test metrics :
# 2026-12-14 18:40:36    accuracy          : 0.831680
# 2026-12-14 18:40:36    f1_macro          : 0.831405
# 2026-12-14 18:40:36    roc_auc           : 0.916397
# 2026-12-14 18:40:36    log_loss          : 0.380500
# Previous result (2020-12-30): best val accuracy 0.833160 at epoch 17, 11m 35s
# Measured on a GTX 1080
