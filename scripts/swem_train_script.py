import logging
import torch
from torch import nn
from nlplay.data.cache import DSManager, DS
from nlplay.features.text_cleaner import *
from nlplay.models.pytorch.classifiers.swem import SWEM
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

# Model Parameters
num_epochs = 20
batch_size = 128
ngram_range = (1, 2)
stop_words = "english"  # removed: a bag of words model, as in the earlier runs
hidden_size = 100
swem_mode = "concat"
max_features = 20000
max_seq = 400
embedding_size = 300
dropout = 0.2
lr = 0.0025
num_workers = 1

# Data preparation
ds = DSGenerator()
train_ds, val_ds, test_ds = ds.from_csv(train_file=train_csv, val_file=val_csv, test_file=test_csv, val_size=0.1, ngram_range=ngram_range, stop_words=stop_words,
                               max_features=max_features, preprocess_func=None if use_preprocessed_cache else preprocess_func, preprocess_ncore=3, punctuation_tokenizer=True,
                               ds_max_seq=max_seq)

model = SWEM(num_classes=ds.num_classes, vocabulary_size=ds.vocab_size, swem_mode=swem_mode,
             hidden_size=hidden_size, embedding_size=embedding_size, drop_out=dropout)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=lr)
trainer = PytorchModelTrainer(model, criterion, optimizer,
                              train_ds=train_ds, val_ds=val_ds, test_ds=test_ds,
                              batch_size=batch_size, n_workers=num_workers, epochs=num_epochs)
trainer.train_evaluate()

# Reference result, 2026-12-15, GTX 1080, with the defaults above (best epoch chosen on a validation
# split of the training data, test set scored once):
# 2026-12-15 05:54:33 Number of model parameters : 6061502
# 2026-12-15 05:54:33 Total Training Time: 0m 7s
# 2026-12-15 05:54:33 Best Epoch: 1 - Val accuracy: 0.915600
# 2026-12-15 05:54:34 Test metrics :
# 2026-12-15 05:54:34    accuracy          : 0.888640
# 2026-12-15 05:54:34    f1_macro          : 0.888630
# 2026-12-15 05:54:34    roc_auc           : 0.955270
# 2026-12-15 05:54:34    log_loss          : 0.271405
# Previous reference (2020-04-12, recipe: num_epochs = 5, batch_size = 128, ngram_range = (1, 2), max_features =
#   20000, max_seq = 400, embedding_size = 50, dropout = 0.25, lr = 0.0025, num_workers = 1): training time 0m 7s;
#   test accuracy 0.8836 at the last epoch.
