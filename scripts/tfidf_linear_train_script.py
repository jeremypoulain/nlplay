import logging
import torch
from torch import nn
from nlplay.data.cache import DSManager, DS
from nlplay.features.text_cleaner import base_cleaner
from nlplay.models.pytorch.classifiers.linear import SMLinearModel
from nlplay.models.pytorch.dataset import CSRDatasetGenerator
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
batch_size = 512
learning_rate = 0.0075
weight_decay = 0.000005
ngram_range = (1, 2)
min_df = 5
max_df = 0.87
max_features = 50000
sublinear_tf = True
stop_words = None
num_epochs = 8
num_workers = 1

# Data preparation
ds = CSRDatasetGenerator()
train_ds, val_ds, test_ds = ds.from_csv(train_file=train_csv, val_file=val_csv, test_file=test_csv, val_size=0.1, ngram_range=ngram_range,
                               min_df=min_df, max_df=max_df, max_features=max_features,
                               sublinear_tf=sublinear_tf, stop_words=stop_words,
                               preprocess_func=None if use_preprocessed_cache else preprocess_func, preprocess_ncore=3)

model = SMLinearModel(input_size=ds.vocab_size, num_classes=ds.num_classes)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

# Model Training
trainer = PytorchModelTrainer(model, criterion, optimizer,
                              train_ds=train_ds, val_ds=val_ds, test_ds=test_ds,
                              batch_size=batch_size, n_workers=num_workers, epochs=num_epochs)

trainer.train_evaluate()

# Reference result, 2026-12-15, GTX 1080, with the defaults above (best epoch chosen on a validation
# split of the training data, test set scored once):
# 2026-12-15 06:01:16 Number of model parameters : 100002
# 2026-12-15 06:01:16 Total Training Time: 0m 55s
# 2026-12-15 06:01:16 Best Epoch: 8 - Val accuracy: 0.920400
# 2026-12-15 06:01:20 Test metrics :
# 2026-12-15 06:01:20    accuracy          : 0.907680
# 2026-12-15 06:01:20    f1_macro          : 0.907677
# 2026-12-15 06:01:20    roc_auc           : 0.967457
# 2026-12-15 06:01:20    log_loss          : 0.261790
# Previous reference (2020-04-24, older recipe): training time 3m 13s; best epoch 8 chosen on the test set, test
#   accuracy 0.9023.
