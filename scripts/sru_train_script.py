"""
SRU on IMDB with the best settings of a 40-trial Optuna search (optuna_search_script.py --model SRU --tokenizer
word-20k-glove100): word tokens starting from GloVe 100d, 3 layers of 192, AdamW with warmup and cosine decay over
5 epochs. The best epoch is selected on 10% of the train partition, the scores are reported on the test partition.
Needs the SRU extension, compiled on first use (pip install "nlplay-ml[sru]", see docs/installation.md).
"""
import logging
import math

import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch import nn

from nlplay.data.cache import DS, DSManager, WV, WordVectorsManager
from nlplay.features.sequence_encoders import WordEncoder
from nlplay.features.text_cleaner import base_cleaner
from nlplay.models.pytorch.classifiers.sru.sru_model import SRUClassifier
from nlplay.models.pytorch.optimizer.schedules import cosine_decay
from nlplay.models.pytorch.pretrained import get_pretrained_vecs
from nlplay.models.pytorch.sequence_dataset import SequenceDataset
from nlplay.models.pytorch.trainer import PytorchModelTrainer
from nlplay.models.pytorch.utils import weight_decay_param_groups

logging.basicConfig(format='%(asctime)s %(message)s', level=logging.INFO, datefmt="%Y-%m-%d %H:%M:%S")

# Data
max_vocab = 20000
max_len = 400
val_size = 0.1
seed = 0

# Model: the embeddings start from GloVe 6B 100d, 2 points above random ones in the search (89.30 vs 87.47%)
embedding_size = 100
hidden_size = 192
num_layers = 3
dropout = 0.29

# Training (searched: lr, weight decay, warmup ratio, dropout, hidden size, layers)
num_epochs = 5
early_stopping_patience = 2
batch_size = 32
lr = 1.4e-3
weight_decay = 3.4e-5
warmup_ratio = 0.004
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
vecs = get_pretrained_vecs(WordVectorsManager(WV.GLOVE_EN6B_100.value).get_wv_path(), encoder.vocab,
                           dim=embedding_size)

model = SRUClassifier(num_classes, encoder.vocab_size, embedding_size, hidden_size=hidden_size,
                      num_layers=num_layers, dropout=dropout, pretrained_vec=vecs)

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
# hidden_size = 192
# num_layers = 3
# dropout = 0.29
# num_epochs = 5
# early_stopping_patience = 2
# batch_size = 32
# lr = 0.0014
# weight_decay = 3.4e-05
# warmup_ratio = 0.004
# 2026-12-14 17:28:34 ------------------------------------------
# 2026-12-14 17:28:34 ---              SUMMARY               ---
# 2026-12-14 17:28:34 ------------------------------------------
# 2026-12-14 17:28:34 Number of model parameters : 2300674
# 2026-12-14 17:28:34 Total Training Time: 0m 31s
# 2026-12-14 17:28:34 Total Time: 0m 31s
# 2026-12-14 17:28:34 Best Epoch: 4 - Val accuracy: 0.917200
# 2026-12-14 17:28:34 ------------------------------------------
# 2026-12-14 17:28:36 Test metrics :
# 2026-12-14 17:28:36    accuracy          : 0.894600
# 2026-12-14 17:28:36    f1_macro          : 0.894579
# 2026-12-14 17:28:36    roc_auc           : 0.959549
# 2026-12-14 17:28:36    log_loss          : 0.290180
# Test accuracy over seeds 0, 1, 2 in optuna_search_script.py: 0.8930 +- 0.0008, RTX 4080 SUPER
# Same script on an RTX 4080 SUPER: test accuracy 0.8955 (best epoch 4, val 0.9116)
# Measured on a GTX 1080
# Previous settings, DSGenerator vocabulary, random embeddings, Adam without schedule:
# num_epochs = 20
# batch_size = 32
# max_features = 20000
# max_seq = 400
# embedding_size = 100
# hidden_size = 128
# num_layers = 2
# dropout = 0.2
# lr = 0.001
# Test accuracy 0.8222, GTX 1080
