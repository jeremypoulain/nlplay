import logging
import torch
from torch import nn
from nlplay.data.cache import WordVectorsManager, WV, DSManager, DS
from nlplay.features.text_cleaner import base_cleaner
from nlplay.models.pytorch.classifiers.textcnn import TextCNN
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
lm = WordVectorsManager(WV.GLOVE_EN6B_100.value)
pretrained_vec = lm.get_wv_path()

# Model Parameters
num_epochs = 20
batch_size = 128
ngram_range = (1, 1)
stop_words = None  # kept: a sequence model reads word order and negations ("not", "no", "never")
max_features = 15000
max_seq = 600
embedding_size = 100
dropout = 0.2
lr = 0.00055
num_workers = 1
kernel_sizes = [100, 100]
filters = [2, 3]

# Data preparation
ds = DSGenerator()
train_ds, val_ds, test_ds = ds.from_csv(train_file=train_csv, val_file=val_csv, test_file=test_csv, val_size=0.1, ngram_range=ngram_range, stop_words=stop_words,
                               max_features=max_features, preprocess_func=None if use_preprocessed_cache else preprocess_func, preprocess_ncore=3, punctuation_tokenizer=True,
                               ds_max_seq=max_seq)
vecs = get_pretrained_vecs(input_vec_file=pretrained_vec, target_vocab=ds.vocab,
                           dim=embedding_size, output_file=None)

model = TextCNN(vocabulary_size=len(ds.vocab), num_classes=ds.num_classes,
                model_type='non-static', max_sent_len=max_seq, kernel_sizes=kernel_sizes, filters=filters,
                embedding_dim=embedding_size, pretrained_vec=vecs)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
trainer = PytorchModelTrainer(model, criterion, optimizer,
                              train_ds=train_ds, val_ds=val_ds, test_ds=test_ds,
                              batch_size=batch_size, n_workers=num_workers, epochs=num_epochs,)
trainer.train_evaluate()

# Reference result, 2026-12-15, GTX 1080, with the defaults above (best epoch chosen on a validation
# split of the training data, test set scored once):
# 2026-12-15 05:55:35 Number of model parameters : 1551002
# 2026-12-15 05:55:35 Total Training Time: 0m 52s
# 2026-12-15 05:55:35 Best Epoch: 8 - Val accuracy: 0.907600
# 2026-12-15 05:55:37 Test metrics :
# 2026-12-15 05:55:37    accuracy          : 0.886880
# 2026-12-15 05:55:37    f1_macro          : 0.886879
# 2026-12-15 05:55:37    roc_auc           : 0.955244
# 2026-12-15 05:55:37    log_loss          : 0.274390
# Previous reference (2020-05-09, older recipe): training time 0m 59s; best epoch 7 chosen on the test set, test
#   accuracy 0.8686.
