import logging
import torch
from torch import nn
from nlplay.data.cache import WordVectorsManager, WV, DSManager, DS
from nlplay.features.text_cleaner import *
from nlplay.models.pytorch.classifiers.dan import DAN3L
from nlplay.models.pytorch.dataset import DSGenerator
from nlplay.models.pytorch.pretrained import get_pretrained_vecs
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
lm = WordVectorsManager(WV.GLOVE_EN6B_300.value)
pretrained_vec = lm.get_wv_path()

# Model Parameters
num_epochs = 10
batch_size = 64
ngram_range = (1, 1)
stop_words = "english"  # removed: a bag of words model, as in the earlier runs
max_features = 25000
max_seq = 600
embedding_size = 300
hidden_size = 256
dropout = 0.3
lr = 0.00025
num_workers = 1

# Data preparation
ds = DSGenerator()
train_ds, val_ds, test_ds = ds.from_csv(train_file=train_csv, val_file=val_csv, test_file=test_csv, val_size=0.1, ngram_range=ngram_range, stop_words=stop_words,
                               max_features=max_features, preprocess_func=None if use_preprocessed_cache else preprocess_func, preprocess_ncore=3, punctuation_tokenizer=True,
                               ds_max_seq=max_seq)

vecs = get_pretrained_vecs(input_vec_file=pretrained_vec, target_vocab=ds.vocab,
                           dim=embedding_size, output_file=None,)

model = DAN3L(num_classes=ds.num_classes, vocabulary_size=ds.vocab_size,
              embedding_size=embedding_size, drop_out=dropout,) # pretrained_vec=vecs)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=lr)
trainer = PytorchModelTrainer(model, criterion, optimizer,
                              train_ds=train_ds, val_ds=val_ds, test_ds=test_ds,
                              batch_size=batch_size, n_workers=num_workers, epochs=num_epochs)
trainer.train_evaluate()

# Reference result, 2026-12-15, GTX 1080, with the defaults above (best epoch chosen on a validation
# split of the training data, test set scored once):
# 2026-12-15 05:54:11 Number of model parameters : 7644562
# 2026-12-15 05:54:11 Total Training Time: 0m 12s
# 2026-12-15 05:54:11 Best Epoch: 2 - Val accuracy: 0.901200
# 2026-12-15 05:54:12 Test metrics :
# 2026-12-15 05:54:12    accuracy          : 0.880680
# 2026-12-15 05:54:12    f1_macro          : 0.880669
# 2026-12-15 05:54:12    roc_auc           : 0.948454
# 2026-12-15 05:54:12    log_loss          : 0.297778
# Previous reference (2020-04-12, recipe: num_epochs = 3, batch_size = 64, ngram_range = (1, 2), max_features =
#   25000, max_seq = 600, embedding_size = 100, hidden_size = 128, dropout = 0.1, lr = 0.00045, num_workers = 1):
#   training time 0m 8s; test accuracy 0.8854 at the last epoch.
