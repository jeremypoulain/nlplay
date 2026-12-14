"""
QRNN on IMDB with the best settings of a 40-trial Optuna search (optuna_search_script.py --model QRNN --tokenizer
word-20k): word tokens with random embeddings of 100, 3 layers of 96 with fo-pooling and width-3 convolutions, AdamW
with warmup and cosine decay over 5 epochs. The best epoch is selected on 10% of the train partition, the scores are
reported on the test partition.
"""
import logging
import math

import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch import nn

from nlplay.data.cache import DS, DSManager
from nlplay.features.sequence_encoders import WordEncoder
from nlplay.features.text_cleaner import base_cleaner
from nlplay.models.pytorch.classifiers.qrnn import QRNN
from nlplay.models.pytorch.optimizer.schedules import cosine_decay
from nlplay.models.pytorch.sequence_dataset import SequenceDataset
from nlplay.models.pytorch.trainer import PytorchModelTrainer
from nlplay.models.pytorch.utils import set_seed, weight_decay_param_groups

logging.basicConfig(format='%(asctime)s %(message)s', level=logging.INFO, datefmt="%Y-%m-%d %H:%M:%S")

# Data
max_vocab = 20000
max_len = 400
val_size = 0.1
seed = 0

# Model: random embeddings, GloVe 100d did not help in the search (88.72 vs 89.27%)
embedding_size = 100
hidden_size = 96
num_layers = 3
kernel_size = 3
dropout = 0.057

# Training (searched: lr, weight decay, warmup ratio, dropout, embedding and hidden sizes, layers, kernel size)
num_epochs = 5
early_stopping_patience = 2
batch_size = 32
lr = 4.4e-3
weight_decay = 0.09
warmup_ratio = 0.09
num_workers = 1

# Cleaned IMDB partitions, cached on disk after the first run
train_csv, _, test_csv = DSManager(DS.IMDB.value).get_partition_paths(base_cleaner)
df_train, df_test = pd.read_csv(train_csv), pd.read_csv(test_csv)
X, y = df_train.iloc[:, 0].fillna("").astype(str).tolist(), df_train.iloc[:, 1].to_numpy()
X_test, y_test = df_test.iloc[:, 0].fillna("").astype(str).tolist(), df_test.iloc[:, 1].to_numpy()
X_train, X_val, y_train, y_val = train_test_split(X, y, stratify=y, test_size=val_size, random_state=123)
num_classes = int(y.max()) + 1

# Word tokens, stop words kept, batches of similar lengths
encoder = WordEncoder(max_vocab=max_vocab)
encoder.fit(X_train)
train_ds = SequenceDataset(encoder.encode(X_train), y_train, max_len=max_len)
val_ds = SequenceDataset(encoder.encode(X_val), y_val, max_len=max_len)
test_ds = SequenceDataset(encoder.encode(X_test), y_test, max_len=max_len)

# Seed before the embedding and linear layers are built; the trainer reseeds for training.
set_seed(seed)
model = QRNN(num_classes, encoder.vocab_size, embedding_size, drop_out=dropout, pooling="fo",
             kernel_size=kernel_size, num_layers=num_layers, hidden_size=hidden_size, dense=False)

# AdamW without decay on the embeddings and biases, linear warmup then cosine decay to 0, stepped every batch
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(weight_decay_param_groups(model, weight_decay), lr=lr)
total_steps = num_epochs * math.ceil(len(train_ds) / batch_size)
scheduler = torch.optim.lr_scheduler.LambdaLR(
    optimizer, cosine_decay(total_steps, warmup_steps=math.ceil(warmup_ratio * total_steps))
)

trainer = PytorchModelTrainer(model, criterion, optimizer, lr_scheduler=scheduler,
                              train_ds=train_ds, val_ds=val_ds, test_ds=test_ds,
                              batch_size=batch_size, n_workers=num_workers, epochs=num_epochs,
                              early_stopping_patience=early_stopping_patience)
trainer.train_evaluate(seed=seed)
# max_vocab = 20000
# max_len = 400
# val_size = 0.1
# seed = 0
# embedding_size = 100
# hidden_size = 96
# num_layers = 3
# kernel_size = 3
# dropout = 0.057
# num_epochs = 5
# early_stopping_patience = 2
# batch_size = 32
# lr = 0.0044
# weight_decay = 0.09
# warmup_ratio = 0.09
# 2026-12-14 17:27:52 ------------------------------------------
# 2026-12-14 17:27:52 ---              SUMMARY               ---
# 2026-12-14 17:27:52 ------------------------------------------
# 2026-12-14 17:27:52 Number of model parameters : 2253346
# 2026-12-14 17:27:52 Total Training Time: 1m 10s
# 2026-12-14 17:27:52 Total Time: 1m 10s
# 2026-12-14 17:27:52 Best Epoch: 5 - Val accuracy: 0.920800
# 2026-12-14 17:27:52 ------------------------------------------
# 2026-12-14 17:27:57 Test metrics :
# 2026-12-14 17:27:57    accuracy          : 0.893840
# 2026-12-14 17:27:57    f1_macro          : 0.893839
# 2026-12-14 17:27:57    roc_auc           : 0.961195
# 2026-12-14 17:27:57    log_loss          : 0.348724
# Test accuracy over seeds 0, 1, 2 in optuna_search_script.py: 0.8927 +- 0.0008, RTX 4080 SUPER
# Measured on a GTX 1080
# Previous settings, DSGenerator vocabulary, GloVe 100d, default QRNN (3 dense layers of 300), Adam without schedule:
# num_epochs = 10
# batch_size = 64
# max_features = 20000
# max_seq = 80
# embedding_size = 100
# dropout = 0.3
# lr = 0.001
# Test accuracy 0.8492, GTX 1080 (0.8356 in 2020)
