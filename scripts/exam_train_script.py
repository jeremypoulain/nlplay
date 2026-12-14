import logging
import torch
from torch import nn
from nlplay.data.cache import DSManager, DS
from nlplay.features.text_cleaner import *
from nlplay.models.pytorch.classifiers.exam import EXAM, save_exam_checkpoint
from nlplay.models.pytorch.dataset import DSGenerator
from nlplay.models.pytorch.trainer import PytorchModelTrainer

logging.basicConfig(
    format="%(asctime)s %(message)s", level=logging.DEBUG, datefmt="%Y-%m-%d %H:%M:%S"
)

# Text cleaning, when use_preprocessed_cache is True the cleaned csv files are
# cached on disk after the first run and loaded directly on the next ones
preprocess_func = base_cleaner
use_preprocessed_cache = True

# Input data files
ds = DSManager(DS.AG_NEWS.value)
train_csv, val_csv, test_csv = ds.get_partition_paths(
    preprocess_func if use_preprocessed_cache else None
)

# Inputs & Model Parameters
num_epochs = 3
batch_size = 16
ngram_range = (1, 1)
stop_words = None  # kept: a sequence model reads word order and negations ("not", "no", "never")
region_size = 7
max_features = 100000
max_seq = 256
embedding_size = 128
dropout = 0.2
lr = 0.0001
num_workers = 1

# Data preparation
ds = DSGenerator()
train_ds, val_ds, test_ds = ds.from_csv(
    # AG News files are headerless; header=None keeps the first row of train/test/val
    header=None,
    text_col_idx=1,
    label_col_idx=0,
    train_file=train_csv,
    val_file=val_csv, test_file=test_csv, val_size=0.1,
    ngram_range=ngram_range, stop_words=stop_words,
    max_features=max_features,
    preprocess_func=None if use_preprocessed_cache else preprocess_func,
    # The cache toggle changes storage, not tokenization: punctuation tokens in both paths.
    punctuation_tokenizer=True,
    preprocess_ncore=3,
    ds_max_seq=max_seq,
    ds_type="SequenceDataset",
)

model = EXAM(
    num_classes=ds.num_classes,
    vocabulary_size=ds.vocab_size,
    embedding_size=embedding_size,
    region_size=region_size,
    max_sent_len=max_seq,
    activation_function="relu",
    drop_out=dropout,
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

# The trainer checkpoint carries only model weights, but DataVectorizer ids depend on
# hash order, so persist the fitted vocabulary and model/tokenization config alongside
# them (same path; "model" stays a plain state_dict). Reload raw-text scoring with
# load_exam_checkpoint(..., raw_preprocess_func=base_cleaner) when the cache is used.
save_exam_checkpoint(
    trainer.checkpoint_path,
    model,
    ds.vectorizer,
    ds_max_seq=max_seq,
    raw_preprocess_func=preprocess_func if use_preprocessed_cache else None,
)
# num_epochs = 3
# batch_size = 16
# ngram_range = (1, 1)
# stop_words = None
# region_size = 7
# max_features = 100000
# max_seq = 256
# embedding_size = 128
# dropout = 0.2
# lr = 0.0001
# scheduler = None
# 2026-12-14 17:17:59 ------------------------------------------
# 2026-12-14 17:17:59 ---              SUMMARY               ---
# 2026-12-14 17:17:59 ------------------------------------------
# 2026-12-14 17:17:59 Number of model parameters : 64279045
# 2026-12-14 17:17:59 Total Training Time: 7m 27s
# 2026-12-14 17:17:59 Total Time: 7m 27s
# 2026-12-14 17:17:59 Best Epoch: 1 - Val accuracy: 0.925917
# 2026-12-14 17:17:59 ------------------------------------------
# 2026-12-14 17:18:01 Test metrics :
# 2026-12-14 17:18:01    accuracy          : 0.924868
# 2026-12-14 17:18:01    f1_macro          : 0.924865
# 2026-12-14 17:18:01    roc_auc           : 0.988817
# 2026-12-14 17:18:01    log_loss          : 0.223462
# Measured on a GTX 1080
