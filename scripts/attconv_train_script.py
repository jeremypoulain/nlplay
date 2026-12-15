import logging
import torch
from torch import nn
from nlplay.data.cache import WordVectorsManager, DSManager, DS, WV
from nlplay.features.text_cleaner import *
from nlplay.models.pytorch.classifiers.att_conv_net import AttentiveConvNet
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
lm = WordVectorsManager(WV.GLOVE_EN6B_100.value)
pretrained_vec = lm.get_wv_path()

# Model Parameters
num_epochs = 40
batch_size = 64
ngram_range = (1, 1)
stop_words = None  # kept: a sequence model reads word order and negations ("not", "no", "never")
max_features = 20000
max_seq = 200
embedding_size = 100
hidden_size = 64
margin_size = 3
attention_type = "bilinear"
attentive_conv_net_type = "advanced"
dropout = 0.5
lr = 0.0015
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


model = AttentiveConvNet(
    num_classes=ds.num_classes,
    vocabulary_size=ds.vocab_size,
    embedding_dim=embedding_size,
    hidden_size=hidden_size,
    margin_size=margin_size,
    attentive_conv_net_type=attentive_conv_net_type,
    attention_type=attention_type,
    dropout=dropout,
    pretrained_vec=vecs,
    update_embedding=True,
)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=lr)
trainer = PytorchModelTrainer(
    model,
    criterion,
    optimizer,
    train_ds=train_ds,
    val_ds=val_ds, test_ds=test_ds,
    batch_size=batch_size,
    n_workers=num_workers,
    epochs=num_epochs,
)
trainer.train_evaluate()

# Reference result, 2026-12-15, GTX 1080, with the defaults above (best epoch chosen on a validation
# split of the training data, test set scored once):
# 2026-12-15 05:56:52 Number of model parameters : 2282554
# 2026-12-15 05:56:52 Total Training Time: 1m 7s
# 2026-12-15 05:56:52 Best Epoch: 2 - Val accuracy: 0.878800
# 2026-12-15 05:56:55 Test metrics :
# 2026-12-15 05:56:55    accuracy          : 0.860960
# 2026-12-15 05:56:55    f1_macro          : 0.860805
# 2026-12-15 05:56:55    roc_auc           : 0.938475
# 2026-12-15 05:56:55    log_loss          : 0.325153
# Previous reference (2021-01-02, older recipe): training time 1m 6s; best epoch 2 chosen on the test set, test
#   accuracy 0.8708.
