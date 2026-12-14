<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/jeremypoulain/nlplay/master/assets/logo/nlplay-logo-dark.svg" />
    <img src="https://raw.githubusercontent.com/jeremypoulain/nlplay/master/assets/logo/nlplay-logo-light.svg" width="460" alt="NLPlay logo" />
  </picture>
</div>

<p align="center">
  <a href="https://pypi.org/project/nlplay/"><img src="https://img.shields.io/pypi/v/nlplay?logo=pypi&amp;logoColor=white" alt="PyPI version"/></a>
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
  <a href="#supported-models--features">🧩 <strong>Models</strong></a> |
  <a href="#datasets">🗂️ <strong>Datasets</strong></a>
</p>

**NLPlay** is an open-source toolbox that gathers key NLP algorithms in one place: text classification, sentiment analysis, sentence embeddings and question answering. Each model follows its original paper closely, ready to benchmark and adapt on standard datasets or on your own data.

## Supported models & features

### Python/Sklearn
-  **TFIDF Ngrams + SGD linear Model** : [A statistical interpretation of term specificity and its application in retrieval - 1972](http://citeseerx.ist.psu.edu/viewdoc/download?doi=10.1.1.115.8343&rep=rep1&type=pdf)
-  **FastText**   : [Bag of Tricks for Efficient Text Classification - 2016](https://arxiv.org/abs/1607.01759)
-  **NBSVM**      : [Baselines and Bigrams: Simple, Good Sentiment and Topic Classification - 2012](https://www.aclweb.org/anthology/P12-2018.pdf)
-  **MongoDB LEAF-MT** : [mdbr-leaf-mt](https://huggingface.co/MongoDB/mdbr-leaf-mt) - frozen pretrained encoder on CPU or GPU with a scikit-learn logistic regression classifier (binary & multiclass)

### Pytorch (CPU/GPU)
-  **FastText**   : [Bag of Tricks for Efficient Text Classification - 2016](https://arxiv.org/abs/1607.01759) - Source : [facebookresearch](https://github.com/facebookresearch/fastText)
-  **HashedFastText** : FastText closer to the original C++ implementation (hashed n-grams, hierarchical softmax, same feature ids) - Source : [facebookresearch](https://github.com/facebookresearch/fastText), [InseeFrLab](https://github.com/InseeFrLab/torchTextClassifiers)
-  **DAN**        : [Deep Unordered Composition Rivals Syntactic Methods for Text Classification - 2015](https://aclanthology.org/P15-1162/) - Source : [miyyer](https://github.com/miyyer/dan)
-  **MLP**        : A model based on an embedding layer and a configurable pooling & feed-forward neural network on top
-  **NBSVM++**    : [Baselines and Bigrams: Simple, Good Sentiment and Topic Classification - 2012](https://www.aclweb.org/anthology/P12-2018.pdf) - Source : [FastAI](https://github.com/fastai/fastai/blob/release-1.0.61/old/fastai/nlp.py) 
-  **CharCNN**    : [Character-level Convolutional Networks for Text Classification - 2015](https://arxiv.org/pdf/1509.01626.pdf) - Source : [zhangxiangxiao](https://github.com/zhangxiangxiao/Crepe)
-  **TextCNN**    : [Convolutional Neural Networks for Sentence Classification - 2014](https://arxiv.org/pdf/1408.5882.pdf) - Source : [Galsang](https://github.com/galsang/CNN-sentence-classification-pytorch)
-  **TextRCNN**   : [Recurrent Convolutional Neural Networks for Text Classification - 2015](http://www.nlpr.ia.ac.cn/cip/~liukang/liukangPageFile/Recurrent%20Convolutional%20Neural%20Networks%20for%20Text%20Classification.pdf) - Source : [jungwhank](https://github.com/jungwhank/rcnn-text-classification-pytorch)
-  **AttentiveConvNet** : [Attentive Convolution: Equipping CNNs with RNN-style Attention Mechanisms - 2017](https://arxiv.org/pdf/1710.00519.pdf) - Source : [Tencent](https://github.com/Tencent/NeuralNLP-NeuralClassifier)
-  **LEAM**       : [Joint Embedding of Words and Labels for Text Classification - 2018](https://arxiv.org/pdf/1805.04174.pdf) - Source : [guoyinwang](https://github.com/guoyinwang/LEAM), [yzye](https://github.com/yzye/leam)
-  **EXAM**       : [Explicit Interaction Model towards Text Classification - 2018](https://arxiv.org/pdf/1811.09386.pdf) - Source : [NonvolatileMemory](https://github.com/NonvolatileMemory/AAAI_2019_EXAM)
-  **DPCNN**      : [Deep Pyramid Convolutional Neural Networks for Text Categorization - 2017](https://ai.tencent.com/ailab/media/publications/ACL3-Brady.pdf) - Source : [Cheneng](https://github.com/Cheneng/DPCNN/blob/master/model/DPCNN.py)
-  **QRNN**       : [Quasi-Recurrent Neural Networks - 2016](https://arxiv.org/pdf/1611.01576) - Source : [Dreamgonfly](https://github.com/dreamgonfly/deep-text-classification-pytorch)
-  **SWEM**       : [Baseline Needs More Love: On Simple Word-Embedding-Based Models and Associated Pooling Mechanisms - 2018](https://arxiv.org/pdf/1805.09843.pdf) - Source : [dinghanshen](https://github.com/dinghanshen/SWEM)
-  **SRU**        : [Simple Recurrent Units for Highly Parallelizable Recurrence - 2017](https://arxiv.org/pdf/1709.02755.pdf) - Source : [Asappresearch](https://github.com/asappresearch/sru)
-  **SRU++**      : [When Attention Meets Fast Recurrence: Training Language Models with Reduced Compute - 2021](https://arxiv.org/abs/2102.12459) - Source : [Asappresearch](https://github.com/asappresearch/sru/tree/3.0.0-dev)
-  **minGRU**     : [Were RNNs All We Needed? - 2024](https://arxiv.org/abs/2410.01201) - bidirectional, computed for every step at once by a masked log-space scan, with masked mean & max pooling - Source : [BorealisAI](https://github.com/BorealisAI/minRNNs), [lucidrains](https://github.com/lucidrains/minGRU-pytorch)
-  **minGRU block**: pre-norm residual blocks, RMSNorm → BiMinGRU → RMSNorm → [SwiGLU](https://arxiv.org/abs/2002.05202), the layout of the modern recurrent models - Source : [BorealisAI](https://github.com/BorealisAI/minRNNs), [lucidrains](https://github.com/lucidrains/minGRU-pytorch)
-  **minLSTM**    : [Were RNNs All We Needed? - 2024](https://arxiv.org/abs/2410.01201) - the LSTM variant from the same paper, bidirectional with masked mean & max pooling - Source : [BorealisAI](https://github.com/BorealisAI/minRNNs), [lucidrains](https://github.com/lucidrains/minGRU-pytorch)
-  **ESIM**       : [Enhanced LSTM for Natural Language Inference - 2016](https://arxiv.org/abs/1609.06038) - sentence-pair classification (premise / hypothesis) via bidirectional dot-product attention - Source : [coetaur0](https://github.com/coetaur0/ESIM)
-  **ModernEncoder** : [NeoBERT: A Next-Generation BERT - 2025](https://arxiv.org/abs/2502.19587), [Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder - 2024](https://arxiv.org/abs/2412.13663) - bidirectional encoder trained from scratch on task tokens - Source : [chandar-lab](https://github.com/chandar-lab/NeoBERT)
-  **ModernEncoder-Alt** : [Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder - 2024](https://arxiv.org/abs/2412.13663) - the ModernBERT pattern of ModernEncoder - Source : [AnswerDotAI](https://github.com/AnswerDotAI/ModernBERT)
-  **Ettin**      : [Seq vs Seq: An Open Suite of Paired Encoders and Decoders - 2025](https://arxiv.org/abs/2507.11412) - pretrained ModernBERT-recipe encoder (MIT, open data & checkpoints, 17M-1B), frozen with a linear head by default or fine-tuned end to end - Source : [jhu-clsp](https://github.com/jhu-clsp/ettin-encoder-vs-decoder)
-  **LSTM/BiLSTM**: [Long Short Term Memory - 1997](https://www.bioinf.jku.at/publications/older/2604.pdf),
                    [Neural architectures for named entity recognition - 2016](https://arxiv.org/pdf/1603.01360.pdf)
-  **GRU/BiGRU**  : [Neural Machine Translation by Jointly Learning to Align and Translate - 2014](https://arxiv.org/pdf/1409.0473)

## Sentence Embeddings (Sklearn & Pytorch)
-  **MongoDB LEAF-MT** : [mdbr-leaf-mt](https://huggingface.co/MongoDB/mdbr-leaf-mt) - pretrained text encoder producing dense embeddings, with optional dimension truncation and packed binary export
-  **Other Sentence-Transformers models** : presets with their recommended classification prompt, `LeafMTEncoder.from_preset(name, task=...)`: Harrier-270M, E5-base-v2, multilingual E5-large-instruct, BGE-base-en-v1.5, BGE-M3, GTE-ModernBERT-base
-  **Model2Vec (POTION)** : [Model2Vec: Fast State-of-the-Art Static Embeddings - 2024](https://github.com/MinishLab/model2vec) - static embeddings distilled from a sentence transformer (potion-base-8M, blink-8M, MIT), token lookup + mean pooling
-  **SIF**  : [A Simple but Tough-to-Beat Baseline for Sentence Embeddings - 2017](https://openreview.net/forum?id=SyK00v5xx) - Source : [PrincetonML](https://github.com/PrincetonML/SIF)
-  **uSIF** : [Unsupervised Random Walk Sentence Embeddings: A Strong but Simple Baseline - 2018](https://www.aclweb.org/anthology/W18-3012.pdf) - Source : [kawine](https://github.com/kawine/usif)

## Calibration (Sklearn & Pytorch)
-  **Temperature scaling** : [On Calibration of Modern Neural Networks - 2017](https://arxiv.org/abs/1706.04599) - single temperature fitted on held-out logits by NLL, predicted classes unchanged - Source : [gpleiss](https://github.com/gpleiss/temperature_scaling)
-  **SMART** : [Sample Margin-Aware Recalibration of Temperature - 2026](https://proceedings.mlr.press/v306/guo26s.html) - one positive temperature per example from the top-two logit margin, Charbonnier-SoftECE objective - Source : [Misakaaaaaz](https://github.com/Misakaaaaaz/ICML2026-SMART)

## Additional Pytorch Optimizers
-  **AdaBelief** : [AdaBelief Optimizer: Adapting Stepsizes by the Belief in Observed Gradients - 2020](https://arxiv.org/pdf/2010.07468.pdf) - Source : [juntang-zhuang](https://github.com/juntang-zhuang/Adabelief-Optimizer)
-  **AdaBound**  : [Adaptive Gradient Methods with Dynamic Bound of Learning Rate - 2019](https://arxiv.org/pdf/1902.09843) - Source : [Luolc](https://github.com/Luolc/AdaBound)
-  **DiffGrad**  : [diffGrad: An Optimization Method for Convolutional Neural Networks - 2019](https://arxiv.org/pdf/1909.11015) - Source : [Less Wright](https://github.com/lessw2020/Best-Deep-Learning-Optimizers/tree/master/diffgrad)
-  **Lookahead** : [Lookahead Optimizer: k steps forward, 1 step back - 2019](https://arxiv.org/pdf/1907.08610) - Source : [lonePatient](https://github.com/lonePatient/lookahead_pytorch)
-  **Prodigy**   : [Prodigy: An Expeditiously Adaptive Parameter-Free Learner - 2024](https://arxiv.org/abs/2306.06101) - Source : [konstmish](https://github.com/konstmish/prodigy)
-  **QHAdam**    : [Quasi-hyperbolic momentum and Adam for deep learning - 2019](https://arxiv.org/pdf/1810.06801.pdf) - Source : [FacebookResearch](https://github.com/facebookresearch/qhoptim)
-  **RAdam**     : [On the Variance of the Adaptive Learning Rate and Beyond - 2020](https://arxiv.org/pdf/1908.03265) - Source : [LiyuanLucasLiu](https://github.com/LiyuanLucasLiu/RAdam)
-  **Ranger**    : [An Adaptive Remote Stochastic Gradient Method for Training Neural Networks - 2019](https://arxiv.org/pdf/1905.01422) - Source : [Less Wright](https://github.com/lessw2020/Ranger-Deep-Learning-Optimizer)
-  **Schedule-Free AdamW / SGD** : [The Road Less Scheduled - 2024](https://arxiv.org/abs/2405.15682) - Source : [facebookresearch](https://github.com/facebookresearch/schedule_free)
## Additional Pytorch Activation Functions
-  **Mish**           : [Mish: A Self Regularized Non-Monotonic Neural Activation Function - 2019](https://arxiv.org/pdf/1908.08681) - Source : [Diganta Misra](https://github.com/digantamisra98/Mish)
-  **Swish/SiLU**     : [Searching for Activation Functions - 2017](https://arxiv.org/abs/1710.05941) - Source : native PyTorch `F.silu`
-  **HardSwish**      : [Searching for MobileNetV3 - 2019](https://arxiv.org/abs/1905.02244) - Source : native PyTorch `F.hardswish`
-  **Squared ReLU**   : [Primer: Searching for Efficient Transformers for Language Modeling - 2021](https://arxiv.org/abs/2109.08668)
-  **FTSwishPlus**    : [Flatten-T Swish: a thresholded ReLU-Swish-like activation function for deep learning - 2018](https://arxiv.org/abs/1812.06247) - Source : [Less Wright](https://github.com/lessw2020/FTSwishPlus)
-  **LiSHT/LightRelu**: [LiSHT: Non-Parametric Linearly Scaled Hyperbolic Tangent Activation Function for Neural Networks - 2019](https://arxiv.org/abs/1901.05894) - Source : [Less Wright](https://github.com/lessw2020/LightRelu)
-  **Threshold Relu** : [An improved activation function for deep learning - Threshold Relu, or TRelu - 2019](https://github.com/lessw2020/TRelu) - Source : [Less Wright](https://github.com/lessw2020/TRelu)
## Additional Pytorch loss
-  **ModifiedHuberLoss**  : PyTorch equivalent of the scikit-learn SGDClassifier `modified_huber` loss, binary & multiclass (One-vs-Rest), with `predict_proba`
-  **FocalLoss**          : [Focal Loss for Dense Object Detection - 2017](https://arxiv.org/pdf/1708.02002) - Source : [mbsariyildiz](https://github.com/mbsariyildiz/focal-loss.pytorch)
-  **LabelSmoothingLoss** : [Rethinking the Inception Architecture for Computer Vision - 2015](https://arxiv.org/pdf/1512.00567.pdf) - Source : [OpenNMT](https://github.com/OpenNMT/OpenNMT-py/blob/master/onmt/utils/loss.py)
-  **MultiClassHingeLoss**  : Weston and Watkins multiclass hinge loss (optional squared hinge p=2, per-class weights) - Source : [Hinge loss](https://en.wikipedia.org/wiki/Hinge_loss)
-  **Supervised Contrastive Loss**: [Supervised Contrastive Learning - 2020](https://arxiv.org/pdf/2004.11362.pdf) - Source : [Yonglong Tian](https://github.com/HobbitLong/SupContrast)

## Datasets
Downloaded from the [Hugging Face Hub](https://huggingface.co/datasets) by `DSManager` and cached as csv files, see `nlplay/config/cache_config.yml` for the source repo of each dataset.

-  **Sentiment analysis**      : [IMDB](http://ai.stanford.edu/~amaas/data/sentiment/), [SST-2](https://nlp.stanford.edu/sentiment/), [MR](http://www.cs.cornell.edu/people/pabo/movie-review-data/)
-  **Question classification** : [TREC6, TREC50](https://trec.nist.gov/data/qa.html)
-  **Text classification**     : [20 newsgroups](http://qwone.com/~jason/20Newsgroups/), [AGNews](http://groups.di.unipi.it/~gulli/AG_corpus_of_news_articles.html), [Amazon Review Polarity, Amazon Review Full](https://s3.amazonaws.com/amazon-reviews-pds/readme.html) , [DBpedia](https://wiki.dbpedia.org/Datasets), [Yelp Review Polarity, Yelp Review Full](https://www.yelp.com/dataset), [Sogou News](http://wwwconference.org/www2008/papers/pdf/p457-wang.pdf), [Yahoo Answers](https://webscope.sandbox.yahoo.com/catalog.php?datatype=l) 
-  **Sentence pairs**          : [SNLI](https://nlp.stanford.edu/projects/snli/), [Quora question pairs](https://www.kaggle.com/c/quora-question-pairs) (GLUE QQP, its labelled validation split as test set), [SciTail](https://allenai.org/data/scitail), [WikiQA](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/YangYihMeek_EMNLP-15_WikiQA.pdf)
## Others
- [**tuning**](https://github.com/jeremypoulain/nlplay/blob/master/nlplay/experiments/tuning.py) : [Optuna](https://optuna.org/) hyperparameter search of PytorchModelTrainer models and scikit-learn estimators (multivariate TPE or Gaussian process sampling, Hyperband or median pruning on the epoch or fold scores, SQLite storage to resume a study). The trials share one seed and are ranked on the validation split only, the best values are then retrained with several seeds and reported on test, see `scripts/optuna_search_script.py`
- [**parlib**](https://github.com/jeremypoulain/nlplay/blob/master/nlplay/utils/parlib.py)    : Parallel Processing for large lists (ie corpus pre-processing), Pandas DataFrames or Series, using [joblib](https://joblib.readthedocs.io/en/latest/)
- [**DSManager / WordVectorsManager**](https://github.com/jeremypoulain/nlplay/blob/master/nlplay/data/cache.py) : Automatic reference and download of key datasets & pretrained vectors (Glove, FastText...), with cached text cleaning, binary pretrained vectors and a CacheManager to inspect / clear the cache

### Dataset report

`dataset_report` is a focused EDA check for text classification: class balance and length statistics per partition,
train vocabulary and out-of-vocabulary rates, texts shared between train and the other partitions (leakage),
labels absent from train, common data problems as warnings, and a suggested `max_len` from the train lengths.
Partitions are DataFrames or csv paths, and a `Partitions` unpacks into it:

```python
from nlplay.data import DSManager, dataset_report

report = dataset_report(*DSManager("IMDB").get_partition_paths(), plot_path="eda_token_lengths.png")
print(report.to_frame())
print(report.suggested_max_len, report.truncated_share)  # train p95 token length, and the share it truncates
for warning in report.warnings:
    print(warning)
```

### Cross-validation

`cross_validate_torch` trains one model per stratified fold with the same `build` as the benchmark `run_torch`:
early stopping uses a validation split of each fold's training part, the held-out fold is scored once with the
restored best model, and every item gets one out-of-fold prediction.

```python
from nlplay.experiments import cross_validate_torch

result = cross_validate_torch(build, dataset, labels, cv=5, epochs=10, batch_size=32, results_file="cv_folds.csv")
print(result.summary().loc["accuracy"])  # mean +- std over the folds
print((result.oof_pred == labels).mean())  # out-of-fold accuracy
```

### Error analysis

With `pip install "nlplay[explore]"`, the out-of-fold predictions become a per-example table (add one embedding
per text first — the model's pooled representation, or `LeafMTEncoder` embeddings — for the interactive step).
An encoder passed to `prediction_table_from_cv` fills the token lengths and unknown counts that expose
truncation and unseen-token effects:

```python
from nlplay.experiments import accuracy_by_length, confused_pairs, explore, label_issues, prediction_table_from_cv

table = prediction_table_from_cv(
    result, texts, labels, encoder=encoder, max_len=400, embeddings=embeddings
)
print(confused_pairs(table))      # which classes are confused, in both directions
print(accuracy_by_length(table))  # accuracy and loss by token-length quantile
table = label_issues(table)       # cleanlab label quality, from the out-of-fold probabilities
explore(table, path="errors.parquet")  # Embedding Atlas: filter and color the errors
```

## Installation

Requirements: Python >= 3.10, PyTorch >= 2.4 and scikit-learn >= 1.6, see `pyproject.toml` / `requirements.txt` for the other lower bounds.

From PyPI (the core install pulls in PyTorch and scikit-learn; pick your PyTorch CUDA build first, see below):

```bash
pip install nlplay             # core: sklearn + PyTorch classifiers, datasets, features
pip install "nlplay[hf]"       # transformers / sentence-transformers / tokenizers / Hugging Face Hub downloads
pip install "nlplay[tuning]"   # Optuna hyperparameter search (nlplay.experiments.tuning)
pip install "nlplay[explore]"  # cleanlab label-quality scoring and Embedding Atlas error exploration
pip install "nlplay[fasttext]" # scikit-learn FastText wrapper (source build, see the fastText section below)
pip install "nlplay[sru]"      # ninja, for the SRU / SRU++ kernels compiled on first use
pip install "nlplay[dev]"      # pytest, pytest-cov and ruff, for the test suite and the lint
```

From a clone (development: every dependency, the test suite and the training scripts):

```bash
git clone https://github.com/jeremypoulain/nlplay.git
cd nlplay
pip install -r requirements.txt
pip install -e . --no-deps   # nlplay itself, editable, its dependencies came with requirements.txt
```

The wheel is pure Python: the SRU native kernels (`sru_cpu_impl.cpp`, `sru_cuda_kernel.cu`) are compiled on first
use, which needs `ninja` (`pip install "nlplay[sru]"`, and its executable on the `PATH`) and a C++ compiler, plus the CUDA toolkit matching your PyTorch
build for GPU execution. Without them SRU still runs, on a pure-PyTorch loop over the time steps: silently for CPU
inference, with one warning on GPU, where that loop is about 100x slower than the kernel (see the SRU
[README](https://github.com/jeremypoulain/nlplay/blob/master/nlplay/models/pytorch/classifiers/sru/README.md)).

`pip install torch` installs the default CUDA build of PyTorch, which may not support your GPU. Pick the wheel matching
your GPU generation from the [PyTorch install page](https://pytorch.org/get-started/locally/), for example:

| GPU generation | Compute capability | PyTorch build |
| -------------- | ------------------ | ------------- |
| Turing, Ampere, Ada, Hopper, Blackwell (RTX 20xx and newer) | >= 7.5 | default CUDA 13 build |
| Maxwell, Pascal, Volta (e.g. GTX 9xx / 10xx, Titan V) | 5.x - 7.0 | CUDA 12.6 build, 2.14 is the last official release with it |
| No GPU | - | CPU build |

For a Pascal GPU such as a GTX 1080, install PyTorch before the other requirements:

```bash
pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cu126
```

Check that the installed build supports the GPU, `get_arch_list()` must contain its architecture or an earlier one of
the same major version (`sm_60` or `sm_61` for a GTX 1080, compute capability 6.1):

```python
import torch

print(torch.__version__, torch.version.cuda)       # e.g. 2.14.0+cu126 12.6
print(torch.cuda.is_available(), torch.cuda.get_device_name(), torch.cuda.get_device_capability())
print(torch.cuda.get_arch_list())
```

GPUs without Tensor Cores (Pascal and older) gain little from mixed precision, FP32 (the default) is the sensible choice.

The test suite is in the repository and the source distribution, not in the wheel. Run the unit tests with `pip install pytest pytest-xdist` then `python -m pytest` (about 20 s on CPU). Tests that need a CUDA GPU are marked `gpu` and those that compile a C++ extension `native_build`: `python -m pytest -m "not gpu and not native_build"` leaves them out. To run in parallel, limit the PyTorch threads, otherwise the workers fight over the cores and the run gets slower: `OMP_NUM_THREADS=1 python -m pytest -n 4`.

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
val_ds = SequenceDataset(encoder.encode(texts[:20]), labels[:20], padding_idx=encoder.padding_idx, max_len=400)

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
`gradient_accumulation_steps` simulates larger batches. The [training scripts](#training-scripts--benchmark)
show every model on real datasets.

## Training scripts & benchmark

The `scripts/` folder is **not** shipped in the PyPI package: it lives only in the repository. It holds one
training script per model (`scripts/<model>_train_script.py`), the IMDB benchmark of the recurrent models and
pretrained encoders (`benchmark_script.py`) and the Optuna search (`optuna_search_script.py`). To run them,
clone the repository and install it as shown in the Installation section above, then from its root:

```bash
python scripts/textcnn_train_script.py
python scripts/benchmark_script.py --help
```

- The datasets (IMDB, AG News, SNLI...) and word vectors are downloaded and cached on first use by
  `DSManager` / `WordVectorsManager`, under `~/nlplay_data_cache` (set `NLPLAY_CACHE_DIR` to use another folder).
- `skl_nbsvm_train_script.py` and `skl_sgdlinear_train_script.py` also need `hyperopt`, which is in
  `requirements.txt` but in none of the published extras.
- The end of each script records the output of a reference run (accuracy, best epoch, training time, hardware),
  to compare a run against.

## fastText

### Installing fastText

`FastTextClassifier` (scikit-learn) and the fastText vector tools need the `fasttext` package, which is not part of
the core install. `fasttext==0.9.2` is only published as a source package and its build fails on recent setups:
`setup.py` imports pybind11 before installing it, and GCC 13 or newer rejects `src/args.cc`
(`'uint64_t' was not declared`). It needs a C++ compiler and the Python headers (`python3.x-dev` for the system
Python); build it first, then install the extra or the other requirements:

```bash
pip install pybind11 setuptools wheel numpy
CXXFLAGS="-include cstdint" pip install --no-build-isolation fasttext==0.9.2
pip install "nlplay[fasttext]"   # or: pip install -r requirements.txt from a clone
```

With [uv](https://docs.astral.sh/uv/), a uv managed Python ships the headers:

```bash
uv venv --managed-python --python 3.12
uv pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cu126
uv pip install pybind11 setuptools wheel numpy
CXXFLAGS="-include cstdint" uv pip install --no-build-isolation fasttext==0.9.2
uv pip install -r requirements.txt
```

Do not replace it with the `fasttext-wheel` binary package: with NumPy 2 its batch `predict` returns the probability of
the top label for every label, which breaks `FastTextClassifier.predict_proba`. The build from source above works with
NumPy 2 for the batch predictions nlplay uses (fastText's own single string `predict` fails on `np.array(copy=False)`).

### Creating smaller fastText vector files

Meta's pre-trained fastText vectors are distributed with 300 dimensions. To create, for example, a 50-dimensional
`.vec` file, download the binary Common Crawl model and use fastText's PCA-based
[dimension reducer](https://fasttext.cc/docs/en/crawl-vectors.html#adapt-the-dimension):

```python
import fasttext
import fasttext.util

# Downloads and decompresses cc.en.300.bin in the current directory.
fasttext.util.download_model("en", if_exists="ignore")
model = fasttext.load_model("cc.en.300.bin")
fasttext.util.reduce_model(model, 50)
model.save_model("cc.en.50.bin")

# Set this to None to export the complete vocabulary. Keeping only the most
# frequent words makes the text file considerably smaller.
max_words = 100_000
words = model.get_words()
if max_words is not None:
    words = words[:max_words]

with open("cc.en.50.vec", "w", encoding="utf-8") as output:
    output.write(f"{len(words)} {model.get_dimension()}\n")
    for word in words:
        vector = model.get_word_vector(word)
        values = " ".join(f"{value:.7g}" for value in vector)
        output.write(f"{word} {values}\n")
```

Reducing the dimension shrinks every vector but does not reduce the vocabulary; `max_words` controls that second part.
The words returned by `get_words()` are ordered by frequency, so the example retains the 100,000 most frequent words.
When loading the resulting file as pretrained vectors, set the model's embedding dimension to `50` as well.
