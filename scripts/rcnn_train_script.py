import logging
import torch
from torch import nn
from nlplay.data.cache import DSManager, DS, WordVectorsManager, WV
from nlplay.features.text_cleaner import *
from nlplay.models.pytorch.classifiers.rcnn import TextRCNN
from nlplay.models.pytorch.dataset import DSGenerator
from nlplay.models.pytorch.pretrained import get_pretrained_vecs
from nlplay.models.pytorch.trainer import PytorchModelTrainer

logging.basicConfig(
    format="%(asctime)s %(message)s", level=logging.DEBUG, datefmt="%Y-%m-%d %H:%M:%S"
)

# Text cleaning, when use_preprocessed_cache is True the cleaned csv files are
# cached on disk after the first run and loaded directly on the next ones
preprocess_func = base_cleaner
use_preprocessed_cache = True

# Input data files
ds = DSManager(DS.IMDB.value)
train_csv, val_csv, test_csv = ds.get_partition_paths(
    preprocess_func if use_preprocessed_cache else None
)
lm = WordVectorsManager(WV.GLOVE_EN6B_300.value)
pretrained_vec = lm.get_wv_path()

# Inputs & Model Parameters
num_epochs = 4
batch_size = 64
ngram_range = (1, 1)
stop_words = None  # kept: a sequence model reads word order and negations ("not", "no", "never")
max_seq = 150
max_features = 20000
embedding_size = 300
rnn_type = "lstm"
activation_function = "tanh"
hidden_size = 100
rnn_dropout = 0.1
dropout = 0.2
num_layers = 2
bidirectional = True
update_embedding = False
lr = 0.00075
num_workers = 1

# Data preparation
ds = DSGenerator()
train_ds, val_ds, test_ds = ds.from_csv(
    train_file=train_csv,
    val_file=val_csv, test_file=test_csv, val_size=0.1,
    ngram_range=ngram_range, stop_words=stop_words,
    max_features=max_features,
    preprocess_func=None if use_preprocessed_cache else preprocess_func,
    # The cache toggle changes storage, not tokenization: punctuation tokens in both paths.
    punctuation_tokenizer=True,
    preprocess_ncore=3,
    ds_max_seq=max_seq,
)

vecs = get_pretrained_vecs(
    input_vec_file=pretrained_vec,
    target_vocab=ds.vocab,
    dim=embedding_size,
    output_file=None,
)

model = TextRCNN(
    num_classes=ds.num_classes,
    vocabulary_size=ds.vocab_size,
    embedding_size=embedding_size,
    activation_function=activation_function,
    hidden_size=hidden_size,
    rnn_type=rnn_type,
    rnn_num_layers=num_layers,
    rnn_bidirectional=bidirectional,
    rnn_dropout=rnn_dropout,
    drop_out=dropout,
    update_embedding=update_embedding,
    pretrained_vec=vecs,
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
    val_ds=val_ds, test_ds=test_ds,
    batch_size=batch_size,
    n_workers=num_workers,
    epochs=num_epochs,
)
trainer.train_evaluate()
# num_epochs = 4
# batch_size = 64
# ngram_range = (1, 1)
# stop_words = None
# max_seq = 150
# max_features = 20000
# embedding_size = 300
# rnn_type = 'lstm'
# activation_function = 'tanh'
# hidden_size = 100
# rnn_dropout = 0.1
# dropout = 0.2
# num_layers = 2
# bidirectional = True
# update_embedding = False
# lr = 0.00075
# scheduler = None
# 2026-12-14 17:19:20 ------------------------------------------
# 2026-12-14 17:19:20 ---              SUMMARY               ---
# 2026-12-14 17:19:20 ------------------------------------------
# 2026-12-14 17:19:20 Number of model parameters : 663802
# 2026-12-14 17:19:20 Total Training Time: 1m 7s
# 2026-12-14 17:19:20 Total Time: 1m 7s
# 2026-12-14 17:19:20 Best Epoch: 4 - Val accuracy: 0.895600
# 2026-12-14 17:19:20 ------------------------------------------
# 2026-12-14 17:19:26 Test metrics :
# 2026-12-14 17:19:26    accuracy          : 0.884040
# 2026-12-14 17:19:26    f1_macro          : 0.883954
# 2026-12-14 17:19:26    roc_auc           : 0.957630
# 2026-12-14 17:19:26    log_loss          : 0.270373
# Measured on a GTX 1080
