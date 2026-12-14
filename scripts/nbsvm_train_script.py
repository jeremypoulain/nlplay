import logging
import torch
from torch import nn
from nlplay.data.cache import DSManager, DS
from nlplay.features.text_cleaner import base_cleaner
from nlplay.models.pytorch.classifiers.nbsvm import NBSVM
from nlplay.models.pytorch.dataset import NBSVMDatasetGenerator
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
num_epochs = 3
batch_size = 256
ngram_range = (1, 3)
max_features = 200000
lr = 0.02
weight_decay = 1e-6
ds_max_seq = 2000
num_workers = 1


# Data preparation
ds = NBSVMDatasetGenerator()
train_ds, val_ds, test_ds = ds.from_csv(train_file=train_csv, val_file=val_csv, test_file=test_csv, val_size=0.1, ngram_range=ngram_range,
                                  max_features=max_features, stop_words=None,
                                  preprocess_func=None if use_preprocessed_cache else preprocess_func, preprocess_ncore=3, ds_max_seq=ds_max_seq)
# ds.to_numpy(input_folder + "/IMDB/")
# train_ds, val_ds, test_ds = ds.from_numpy(
#     input_folder + "/IMDB/train_data_nbsvm.npz",
#     val_data_file=input_folder + "/IMDB/val_data_nbsvm.npz",
#     test_data_file=input_folder + "/IMDB/test_data_nbsvm.npz",
# )

# Model
# Naive Bayes log-count ratios of the training partition
model = NBSVM(ds.vocab_size, ds.num_classes, ds.r)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
trainer = PytorchModelTrainer(model, criterion, optimizer,
                              train_ds=train_ds, val_ds=val_ds, test_ds=test_ds,
                              batch_size=batch_size, n_workers=num_workers, epochs=num_epochs)
trainer.train_evaluate()
# num_epochs = 3
# batch_size = 256
# ngram_range = (1, 3)
# max_features = 200000
# lr = 0.02
# weight_decay = 1e-6
# ds_max_seq = 2000
# num_workers = 1
# 2020-05-02 11:58:52 ----------------------------------
# 2020-05-02 11:58:52 ---          SUMMARY           ---
# 2020-05-02 11:58:52 ----------------------------------
# 2020-05-02 11:58:52 Number of model parameters : 200001
# 2020-05-02 11:58:52 Total Training Time: 0m 5s
# 2020-05-02 11:58:52 Total Time: 0m 5s
# 2020-05-02 11:58:52 Best Epoch: 3 - Accuracy Score: 0.922400
# 2020-05-02 11:58:52 ----------------------------------
