# Roadmap

## Models

- **HAN**          : [Hierarchical Attention Networks for Document Classification - 2016](https://www.aclweb.org/anthology/N16-1174.pdf)
- **RE2**          : [Simple and Effective Text Matching with Richer Alignment Features - 2019](https://arxiv.org/pdf/1908.00300)
- **BiMPM**        : [Bilateral Multi-Perspective Matching for Natural Language Sentences - 2017](https://arxiv.org/pdf/1702.03814)
- **MaLSTM/MaGRU** : [Siamese Recurrent Architectures for Learning Sentence Similarity - 2016](https://www.aaai.org/ocs/index.php/AAAI/AAAI16/paper/download/12195/12023)

## Others

- Support for [Google TPU](https://cloud.google.com/tpu/docs/tpus) training & inference via [PyTorch/XLA](https://github.com/pytorch/xla)
- Cross-validation for the PyTorch models (scikit-learn models already support it through `nlplay.experiments.tuning`)
- Automatic [EDA](https://towardsdatascience.com/exploratory-data-analysis-8fc1cb20fd15) reporting
- A [streamlit](https://towardsdatascience.com/coding-ml-tools-like-you-code-ml-models-ddba3357eace) app to explore & debug model prediction errors and identify potential root causes (tokenization, unseen tokens, sentence length, class confusion...)
- [MLflow](https://www.mlflow.org/docs/latest/index.html) for experiment tracking
