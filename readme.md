<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/jeremypoulain/nlplay/master/assets/logo/nlplay-logo-dark.svg" />
    <img src="https://raw.githubusercontent.com/jeremypoulain/nlplay/master/assets/logo/nlplay-logo-light.svg" width="460" alt="NLPlay logo" />
  </picture>
</div>

<p align="center">
  <a href="https://pypi.org/project/nlplay-ml/"><img src="https://img.shields.io/pypi/v/nlplay-ml?logo=pypi&amp;logoColor=white" alt="PyPI version"/></a>
  <a href="https://github.com/jeremypoulain/nlplay/actions/workflows/tests.yml"><img src="https://github.com/jeremypoulain/nlplay/actions/workflows/tests.yml/badge.svg?branch=master" alt="Tests"/></a>
  <a href="https://github.com/jeremypoulain/nlplay/actions/workflows/audit.yml"><img src="https://github.com/jeremypoulain/nlplay/actions/workflows/audit.yml/badge.svg?branch=master" alt="Dependency audit"/></a>
  <a href="https://github.com/jeremypoulain/nlplay/blob/master/LICENSE"><img src="https://img.shields.io/badge/License-MIT-green" alt="License: MIT"/></a>
  <a href="https://github.com/astral-sh/ruff"><img src="https://img.shields.io/badge/code%20style-ruff-D7FF64?logo=ruff&amp;logoColor=black" alt="Ruff"/></a>
</p>

<p align="center">
  <a href="#installation"><img src="https://img.shields.io/badge/Python-%3E%3D3.10-3776AB?logo=python&amp;logoColor=white" alt="Python ≥ 3.10"/></a>
  <a href="#installation"><img src="https://img.shields.io/badge/PyTorch-%3E%3D2.4-EE4C2C?logo=pytorch&amp;logoColor=white" alt="PyTorch ≥ 2.4"/></a>
  <a href="https://github.com/jeremypoulain/nlplay/stargazers"><img src="https://img.shields.io/github/stars/jeremypoulain/nlplay?logo=github" alt="Stars"/></a>
  <a href="https://github.com/jeremypoulain/nlplay/commits"><img src="https://img.shields.io/github/last-commit/jeremypoulain/nlplay?logo=git" alt="Last commit"/></a>
</p>

<p align="center">
  <a href="#installation">🚀 <strong>Installation</strong></a> |
  <a href="#quickstart">⚡ <strong>Quickstart</strong></a> |
  <a href="https://github.com/jeremypoulain/nlplay/blob/master/docs/models.md">🧩 <strong>Models</strong></a> |
  <a href="https://github.com/jeremypoulain/nlplay/blob/master/docs/datasets.md">🗂️ <strong>Datasets</strong></a> |
  <a href="https://github.com/jeremypoulain/nlplay/blob/master/docs/architecture.md">🏗️ <strong>Architecture</strong></a>
</p>

**NLPlay** is an open-source toolbox that gathers key NLP algorithms in one place: text classification, sentiment analysis, sentence embeddings and question answering. Each model follows its original paper closely, ready to benchmark and adapt on standard datasets or on your own data.

## What's inside

**Text classification with scikit-learn**
- TF-IDF n-grams + SGD linear model (logistic regression, linear SVM, modified Huber)
- NB-SVM (Naive Bayes features + SVM, Wang & Manning 2012)
- fastText supervised classifier (scikit-learn wrapper of Meta's fastText)
- LEAF-MT sentence embeddings + logistic regression (frozen MongoDB encoder, CPU or GPU)

**Text classification with PyTorch**, all trained by one shared `PytorchModelTrainer`
- Bag-of-words and linear: fastText, HashedFastText (hashed n-grams, hierarchical softmax), NBSVM++, linear softmax
  and linear SVM on sparse TF-IDF (averaged SGD, the counterpart of scikit-learn's `SGDClassifier`)
- Word-embedding models: DAN (Deep Averaging Network), SWEM, MLP with configurable pooling
- Convolutional networks: TextCNN (Kim 2014), CharCNN (character-level, Zhang et al. 2015), DPCNN, TextRCNN,
  AttentiveConvNet
- Label-attention and interaction models: LEAM, EXAM
- Recurrent networks: LSTM / BiLSTM, GRU / BiGRU, QRNN, SRU and SRU++ (C++ and CUDA kernels), minGRU and minLSTM
  (parallel scan, plus pre-norm residual block variants)
- Transformer encoders trained from scratch: ModernEncoder (NeoBERT and ModernBERT recipes)
- Pretrained encoders: Ettin (ModernBERT-recipe encoders, 17M to 1B parameters), frozen or fine-tuned
- Sentence pairs (natural language inference, paraphrase, answer selection): ESIM, cross-encoder and bi-encoder

**Sentence embeddings**
- LEAF-MT (MongoDB mdbr-leaf-mt) with dimension truncation and binary export
- Sentence-Transformers presets: Harrier-270M, E5-base-v2, multilingual E5-large-instruct, BGE-base-en-v1.5,
  BGE-M3, GTE-ModernBERT-base
- Model2Vec static embeddings (POTION), SIF and uSIF

**Training tools**
- Early stopping, best-epoch checkpoints, LR range test (learning rate finder), mixed precision (float16,
  bfloat16), gradient accumulation, length-bucketed batching
- Probability calibration: temperature scaling and SMART, with reliability diagrams and ECE
- Optimizers: AdaBelief, AdaBound, DiffGrad, Lookahead, Prodigy, QHAdam, RAdam, Ranger, Schedule-Free AdamW and
  SGD, linear and cosine schedules
- Losses: focal loss, label smoothing, multiclass hinge, modified Huber, one-vs-rest, supervised contrastive loss
- Activations: Mish, Swish / SiLU, HardSwish, Squared ReLU, FTSwishPlus, LiSHT, TRelu

**Datasets and word vectors**, downloaded and cached, datasets from pinned Hugging Face revisions
- Sentiment analysis: IMDB, SST-2, MR (movie reviews), Yelp Review Polarity and Full, Amazon Review Polarity and Full
- Topic and question classification: AG News, DBpedia, Yahoo Answers, Sogou News, 20 Newsgroups, TREC-6, TREC-50
- Sentence pairs: SNLI, Quora Question Pairs, SciTail, WikiQA
- Pretrained word vectors: GloVe (6B 50d to 300d, 840B 300d), fastText (English wiki-news and Common Crawl, with
  and without subwords, and the Wikipedia vectors of any language), checked against pinned sha256 hashes except
  the per-language Wikipedia vectors

**Experiment tools**
- Dataset report (EDA for text classification): class balance, token lengths, out-of-vocabulary rate, train/test
  leakage, suggested `max_len`
- Stratified k-fold cross-validation with out-of-fold predictions
- Error analysis: confusion pairs, accuracy by length, cleanlab label-quality scores, Embedding Atlas exploration
- Benchmark runners and Optuna hyperparameter search (TPE, Gaussian process, Hyperband pruning)

The full list, with the paper and source of every model, is in [docs/models.md](https://github.com/jeremypoulain/nlplay/blob/master/docs/models.md).

## Installation

The package is published on PyPI as `nlplay-ml` and imported as `nlplay`:

```bash
pip install nlplay-ml              # core: sklearn + PyTorch classifiers, datasets, features
pip install "nlplay-ml[hf]"        # transformers / sentence-transformers / tokenizers / Hugging Face Hub downloads
pip install "nlplay-ml[tuning]"    # Optuna hyperparameter search
pip install "nlplay-ml[explore]"   # cleanlab label-quality scoring and Embedding Atlas error exploration
pip install "nlplay-ml[sru]"       # ninja, for the SRU / SRU++ kernels compiled on first use
```

Requires Python >= 3.10, PyTorch >= 2.4 and scikit-learn >= 1.6. Install the PyTorch build that matches your GPU
first: the default CUDA build does not support older GPUs such as the GTX 10xx. The
[installation guide](https://github.com/jeremypoulain/nlplay/blob/master/docs/installation.md) covers the GPU builds, the SRU kernels, the test suite and installing from
a clone; [fastText](https://github.com/jeremypoulain/nlplay/blob/master/docs/fasttext.md) has its own build notes.

## Quickstart

scikit-learn: NB-SVM on tf-idf n-grams, in a regular scikit-learn pipeline.

```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline

from nlplay.models.sklearn.classifiers import NBSVM

texts = ["a great and fun movie", "boring and far too long", "superb acting", "awful plot and bad acting"] * 25
labels = [1, 0, 1, 0] * 25
clf = make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), NBSVM(random_state=0)).fit(texts, labels)
print(clf.predict(["a fun movie with superb acting"]))  # [1]
```

PyTorch: a word-level minGRU trained by `PytorchModelTrainer`, with early stopping on the validation set and
temperature calibration of its probabilities.

```python
import torch
from torch import nn

from nlplay.features import WordEncoder
from nlplay.models.pytorch import PytorchModelTrainer, SequenceDataset
from nlplay.models.pytorch.classifiers import MinGRUClassifier

encoder = WordEncoder(max_vocab=20_000).fit(texts)
train_ds = SequenceDataset(encoder.encode(texts), labels, padding_idx=encoder.padding_idx, max_len=400)
# Held-out validation texts, for early stopping and calibration (the encoder is fitted on the training texts only)
val_texts = ["a fun movie", "far too long", "great acting", "a bad plot"] * 5
val_ds = SequenceDataset(encoder.encode(val_texts), [1, 0, 1, 0] * 5, padding_idx=encoder.padding_idx, max_len=400)

model = MinGRUClassifier(num_classes=2, vocabulary_size=encoder.vocab_size, embedding_size=64)
trainer = PytorchModelTrainer(
    model, nn.CrossEntropyLoss(), torch.optim.AdamW(model.parameters(), lr=3e-3),
    train_ds=train_ds, val_ds=val_ds, batch_size=16, epochs=5,
    model_output_folder="models", calibrate=True,
)
trainer.train_evaluate()
y_true, y_pred, y_prob = trainer.predict(trainer.val_dl)  # calibrated class probabilities
```

`use_mixed_precision=True` trains in bfloat16 or float16 on GPUs that support it, and
`gradient_accumulation_steps` simulates larger batches. The [training scripts](https://github.com/jeremypoulain/nlplay/blob/master/docs/training-scripts.md)
show every model on real datasets.

## Documentation

| Page | Content |
|---|---|
| [Installation](https://github.com/jeremypoulain/nlplay/blob/master/docs/installation.md) | PyTorch builds per GPU generation, SRU kernels, running the tests |
| [Models](https://github.com/jeremypoulain/nlplay/blob/master/docs/models.md) | every classifier, embedding, optimizer, activation and loss, with its paper and source |
| [Datasets](https://github.com/jeremypoulain/nlplay/blob/master/docs/datasets.md) | the datasets, word vectors and the cache |
| [Tools](https://github.com/jeremypoulain/nlplay/blob/master/docs/tools.md) | dataset report, cross-validation, error analysis, tuning |
| [Training scripts](https://github.com/jeremypoulain/nlplay/blob/master/docs/training-scripts.md) | one script per model, the benchmark and their reference results |
| [fastText](https://github.com/jeremypoulain/nlplay/blob/master/docs/fasttext.md) | building fastText and making smaller vector files |
| [Architecture](https://github.com/jeremypoulain/nlplay/blob/master/docs/architecture.md) | how the package fits together, for contributors |

Contributions are welcome, see [CONTRIBUTING.md](https://github.com/jeremypoulain/nlplay/blob/master/CONTRIBUTING.md).
nlplay is released under the MIT license; bundled third-party code keeps its own license, see
[NOTICE](https://github.com/jeremypoulain/nlplay/blob/master/NOTICE).
