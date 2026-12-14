"""
Ettin encoder on IMDB as an externally pretrained condition, separate from the from-scratch models of
benchmark_script.py: the same cleaned IMDB split (best epoch on 10% of train, scores on test), but the
texts are tokenized by the Ettin tokenizer and read by the pretrained encoder instead of learned embeddings.
Frozen by default (pooled features under no_grad, only the linear head trains, AdamW at 1e-3); with
--train-encoder the encoder is fine-tuned end to end at 2e-5. The weights (MIT, jhu-clsp/ettin-encoder-150m
by default) and tokenizer are downloaded from the Hugging Face Hub on first use and need
transformers >= 4.48, see nlplay.models.pytorch.classifiers.ettin.
"""
import argparse
import logging
import math
import os

import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch import nn

from nlplay.data.cache import DS, DSManager
from nlplay.features.text_cleaner import base_cleaner
from nlplay.models.pytorch.classifiers.ettin import DEFAULT_MODEL, EttinClassifier, encode_texts, load_pretrained_encoder
from nlplay.models.pytorch.optimizer.schedules import cosine_decay
from nlplay.models.pytorch.sequence_dataset import SequenceDataset
from nlplay.models.pytorch.trainer import PytorchModelTrainer
from nlplay.models.pytorch.utils import set_seed, weight_decay_param_groups

logging.basicConfig(format='%(asctime)s %(message)s', level=logging.INFO, datefmt="%Y-%m-%d %H:%M:%S")

val_size = 0.1
early_stopping_patience = 3
batch_size = 32
weight_decay = 0.01
warmup_ratio = 0.05


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Hugging Face Ettin encoder, dozens of sizes exist")
    parser.add_argument("--pooling", default="mean", choices=["mean", "cls", "mean_max"])
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--max-len", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--train-encoder", action="store_true", help="fine-tune the encoder instead of freezing it")
    args = parser.parse_args()

    # Same cleaned IMDB partitions and split as benchmark_script.py
    train_csv, _, test_csv = DSManager(DS.IMDB.value).get_partition_paths(base_cleaner)
    df_train, df_test = pd.read_csv(train_csv), pd.read_csv(test_csv)
    X, y = df_train.iloc[:, 0].fillna("").astype(str).tolist(), df_train.iloc[:, 1].to_numpy()
    X_test, y_test = df_test.iloc[:, 0].fillna("").astype(str).tolist(), df_test.iloc[:, 1].to_numpy()
    X_train, X_val, y_train, y_val = train_test_split(X, y, stratify=y, test_size=val_size, random_state=123)
    num_classes = int(y.max()) + 1

    encoder, tokenizer = load_pretrained_encoder(args.model)

    # The encoder's own tokenizer, [CLS] first, beginning kept on truncation like BERT fine-tuning
    def to_dataset(texts, labels):
        return SequenceDataset(encode_texts(tokenizer, texts), labels, padding_idx=tokenizer.pad_token_id,
                               max_len=args.max_len, truncating="post")

    train_ds, val_ds, test_ds = to_dataset(X_train, y_train), to_dataset(X_val, y_val), to_dataset(X_test, y_test)

    # Seed before the classifier head is built; the trainer reseeds with the same seed for training.
    set_seed(args.seed)
    model = EttinClassifier(num_classes, pooling=args.pooling, train_encoder=args.train_encoder,
                            encoder=encoder, tokenizer=tokenizer)
    # A linear probe tolerates 1e-3; fine-tuning a pretrained encoder does not
    lr = 2e-5 if args.train_encoder else 1e-3
    optimizer = torch.optim.AdamW(weight_decay_param_groups(model, weight_decay), lr=lr)
    total_steps = args.epochs * math.ceil(len(train_ds) / batch_size)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, cosine_decay(total_steps, warmup_steps=math.ceil(warmup_ratio * total_steps))
    )
    trainer = PytorchModelTrainer(
        model, nn.CrossEntropyLoss(), optimizer, lr_scheduler=scheduler,
        train_ds=train_ds, val_ds=val_ds, test_ds=test_ds,
        batch_size=batch_size, epochs=args.epochs, early_stopping_patience=early_stopping_patience,
        model_output_folder=os.path.join(os.path.expanduser("~"), "nlplay_benchmarks", "ettin"),
    )
    trainer.train_evaluate(seed=args.seed)


if __name__ == "__main__":
    main()
# val_size = 0.1
# early_stopping_patience = 3
# batch_size = 32
# weight_decay = 0.01
# warmup_ratio = 0.05
# 2026-12-14 15:37:42 ------------------------------------------
# 2026-12-14 15:37:42 ---              SUMMARY               ---
# 2026-12-14 15:37:42 ------------------------------------------
# 2026-12-14 15:37:42 Number of model parameters : 1538
# 2026-12-14 15:37:42 Total Training Time: 58m 31s
# 2026-12-14 15:37:42 Total Time: 58m 31s
# 2026-12-14 15:37:42 Best Epoch: 5 - Val accuracy: 0.826800
# 2026-12-14 15:37:42 ------------------------------------------
# 2026-12-14 15:44:17 Test metrics :
# 2026-12-14 15:44:17    accuracy          : 0.817880
# 2026-12-14 15:44:17    f1_macro          : 0.817864
# 2026-12-14 15:44:17    roc_auc           : 0.899649
# 2026-12-14 15:44:17    log_loss          : 0.408559
# Defaults: --model jhu-clsp/ettin-encoder-150m --pooling mean --epochs 5 --max-len 512 --seed 0, encoder frozen
# Measured on a GTX 1080
