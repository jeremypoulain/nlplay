import logging
import torch
from torch import nn
from nlplay.data.cache import DSManager, DS
from nlplay.features.text_cleaner import *
from nlplay.models.pytorch.classifiers.sru.srupp_model import SRUppClassifier
from nlplay.models.pytorch.dataset import DSGenerator
from nlplay.models.pytorch.trainer import PytorchModelTrainer

logging.basicConfig(format='%(asctime)s %(message)s', level=logging.DEBUG, datefmt="%Y-%m-%d %H:%M:%S")

# Text cleaning, when use_preprocessed_cache is True the cleaned csv files are
# cached on disk after the first run and loaded directly on the next ones
preprocess_func = base_cleaner
use_preprocessed_cache = True

# Input data files
ds = DSManager(DS.IMDB.value)
train_csv, val_csv, test_csv = ds.get_partition_paths(
    preprocess_func if use_preprocessed_cache else None
)

# Inputs & Model Parameters
num_epochs = 20
batch_size = 32
ngram_range = (1, 1)
stop_words = None  # kept: a sequence model reads word order and negations ("not", "no", "never")
max_features = 20000
max_seq = 400
embedding_size = 100
hidden_size = 128
proj_size = 64
num_layers = 2
num_heads = 1
dropout = 0.2
attn_dropout = 0.1
lr = 0.001
num_workers = 1

# Data preparation
ds = DSGenerator()
train_ds, val_ds, test_ds = ds.from_csv(train_file=train_csv, val_file=val_csv, test_file=test_csv, val_size=0.1, ngram_range=ngram_range, stop_words=stop_words,
                               max_features=max_features, preprocess_func=None if use_preprocessed_cache else preprocess_func, preprocess_ncore=3, punctuation_tokenizer=True,
                               ds_max_seq=max_seq)

model = SRUppClassifier(num_classes=ds.num_classes, vocabulary_size=ds.vocab_size,
                        embedding_size=embedding_size, hidden_size=hidden_size, proj_size=proj_size,
                        num_layers=num_layers, num_heads=num_heads, dropout=dropout,
                        attn_dropout=attn_dropout)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=lr)
scheduler = None

trainer = PytorchModelTrainer(model, criterion, optimizer, lr_scheduler=scheduler,
                              train_ds=train_ds, val_ds=val_ds, test_ds=test_ds,
                              batch_size=batch_size, n_workers=num_workers, epochs=num_epochs)
trainer.train_evaluate()
# num_epochs = 20
# batch_size = 32
# ngram_range = (1, 1)
# stop_words = None
# max_features = 20000
# max_seq = 400
# embedding_size = 100
# hidden_size = 128
# proj_size = 64
# num_layers = 2
# num_heads = 1
# dropout = 0.2
# attn_dropout = 0.1
# lr = 0.001
# scheduler = None
# 2026-12-14 17:29:49 ------------------------------------------
# 2026-12-14 17:29:49 ---              SUMMARY               ---
# 2026-12-14 17:29:49 ------------------------------------------
# 2026-12-14 17:29:49 Number of model parameters : 2157588
# 2026-12-14 17:29:49 Total Training Time: 1m 4s
# 2026-12-14 17:29:49 Total Time: 1m 4s
# 2026-12-14 17:29:49 Best Epoch: 1 - Val accuracy: 0.899200
# 2026-12-14 17:29:49 ------------------------------------------
# 2026-12-14 17:29:52 Test metrics :
# 2026-12-14 17:29:52    accuracy          : 0.876120
# 2026-12-14 17:29:52    f1_macro          : 0.876112
# 2026-12-14 17:29:52    roc_auc           : 0.946589
# 2026-12-14 17:29:52    log_loss          : 0.297205
# Same script on an RTX 4080 SUPER: test accuracy 0.8530 (best epoch 3, val 0.8928)
# Measured on a GTX 1080
