# Models

Every model follows its original paper closely; the source each implementation is adapted from is linked
after the paper. Their licenses are listed in [NOTICE](../NOTICE).


## scikit-learn classifiers
-  **TFIDF Ngrams + SGD linear Model** : [A statistical interpretation of term specificity and its application in retrieval - 1972](http://citeseerx.ist.psu.edu/viewdoc/download?doi=10.1.1.115.8343&rep=rep1&type=pdf)
-  **FastText**   : [Bag of Tricks for Efficient Text Classification - 2016](https://arxiv.org/abs/1607.01759)
-  **NBSVM**      : [Baselines and Bigrams: Simple, Good Sentiment and Topic Classification - 2012](https://www.aclweb.org/anthology/P12-2018.pdf)
-  **MongoDB LEAF-MT** : [mdbr-leaf-mt](https://huggingface.co/MongoDB/mdbr-leaf-mt) - frozen pretrained encoder on CPU or GPU with a scikit-learn logistic regression classifier (binary & multiclass)

## PyTorch classifiers (CPU and GPU)
-  **FastText**   : [Bag of Tricks for Efficient Text Classification - 2016](https://arxiv.org/abs/1607.01759) - Source : [facebookresearch](https://github.com/facebookresearch/fastText)
-  **HashedFastText** : FastText closer to the original C++ implementation (hashed n-grams, hierarchical softmax, same feature ids) - Source : [facebookresearch](https://github.com/facebookresearch/fastText), [InseeFrLab](https://github.com/InseeFrLab/torchTextClassifiers)
-  **Linear softmax** (`SMLinearModel`) : linear classifier with input dropout on dense rows or sparse CSR batches (never densified)
-  **Linear SVM** (`LinearSVM` + `LinearSGD`) : [Large-Scale Machine Learning with Stochastic Gradient Descent - 2010](https://leon.bottou.org/publications/pdf/compstat-2010.pdf) - linear classifier on sparse TF-IDF features trained with SGD (averaged SGD with `average=True`) and L1 / L2 / elastic-net, following the scikit-learn `SGDClassifier` update rules - Source : [scikit-learn](https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/linear_model/_sgd_fast.pyx.tp)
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
-  **CrossEncoder / BiEncoder** : ModernEncoder classifiers for ordered sentence pairs: the cross-encoder reads premise, separator and hypothesis as one sequence, the bi-encoder encodes each sentence separately
-  **ModernEncoder** : [NeoBERT: A Next-Generation BERT - 2025](https://arxiv.org/abs/2502.19587), [Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder - 2024](https://arxiv.org/abs/2412.13663) - bidirectional encoder trained from scratch on task tokens - Source : [chandar-lab](https://github.com/chandar-lab/NeoBERT)
-  **ModernEncoder-Alt** : [Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder - 2024](https://arxiv.org/abs/2412.13663) - the ModernBERT pattern of ModernEncoder - Source : [AnswerDotAI](https://github.com/AnswerDotAI/ModernBERT)
-  **Ettin**      : [Seq vs Seq: An Open Suite of Paired Encoders and Decoders - 2025](https://arxiv.org/abs/2507.11412) - pretrained ModernBERT-recipe encoder (MIT, open data & checkpoints, 17M-1B), frozen with a linear head by default or fine-tuned end to end - Source : [jhu-clsp](https://github.com/jhu-clsp/ettin-encoder-vs-decoder)
-  **LSTM/BiLSTM**: [Long Short Term Memory - 1997](https://www.bioinf.jku.at/publications/older/2604.pdf),
                    [Neural architectures for named entity recognition - 2016](https://arxiv.org/pdf/1603.01360.pdf)
-  **GRU/BiGRU**  : [Neural Machine Translation by Jointly Learning to Align and Translate - 2014](https://arxiv.org/pdf/1409.0473)

## Sentence embeddings (scikit-learn and PyTorch)
-  **MongoDB LEAF-MT** : [mdbr-leaf-mt](https://huggingface.co/MongoDB/mdbr-leaf-mt) - pretrained text encoder producing dense embeddings, with optional dimension truncation and packed binary export
-  **Other Sentence-Transformers models** : presets with their recommended classification prompt, `LeafMTEncoder.from_preset(name, task=...)`: Harrier-270M, E5-base-v2, multilingual E5-large-instruct, BGE-base-en-v1.5, BGE-M3, GTE-ModernBERT-base
-  **Model2Vec (POTION)** : [Model2Vec: Fast State-of-the-Art Static Embeddings - 2024](https://github.com/MinishLab/model2vec) - static embeddings distilled from a sentence transformer (potion-base-8M, blink-8M, MIT), token lookup + mean pooling
-  **SIF**  : [A Simple but Tough-to-Beat Baseline for Sentence Embeddings - 2017](https://openreview.net/forum?id=SyK00v5xx) - Source : [PrincetonML](https://github.com/PrincetonML/SIF)
-  **uSIF** : [Unsupervised Random Walk Sentence Embeddings: A Strong but Simple Baseline - 2018](https://www.aclweb.org/anthology/W18-3012.pdf) - Source : [kawine](https://github.com/kawine/usif)

## Calibration (scikit-learn and PyTorch)
-  **Temperature scaling** : [On Calibration of Modern Neural Networks - 2017](https://arxiv.org/abs/1706.04599) - single temperature fitted on held-out logits by NLL, predicted classes unchanged - Source : [gpleiss](https://github.com/gpleiss/temperature_scaling)
-  **SMART** : [Sample Margin-Aware Recalibration of Temperature - 2026](https://proceedings.mlr.press/v306/guo26s.html) - one positive temperature per example from the top-two logit margin, Charbonnier-SoftECE objective - Source : [Misakaaaaaz](https://github.com/Misakaaaaaz/ICML2026-SMART)

## Optimizers
-  **AdaBelief** : [AdaBelief Optimizer: Adapting Stepsizes by the Belief in Observed Gradients - 2020](https://arxiv.org/pdf/2010.07468.pdf) - Source : [juntang-zhuang](https://github.com/juntang-zhuang/Adabelief-Optimizer)
-  **AdaBound**  : [Adaptive Gradient Methods with Dynamic Bound of Learning Rate - 2019](https://arxiv.org/pdf/1902.09843) - Source : [Luolc](https://github.com/Luolc/AdaBound)
-  **DiffGrad**  : [diffGrad: An Optimization Method for Convolutional Neural Networks - 2019](https://arxiv.org/pdf/1909.11015) - Written from the paper; its version 1 and 2 coefficients follow [Less Wright](https://github.com/lessw2020/Best-Deep-Learning-Optimizers/tree/master/diffgrad)
-  **Lookahead** : [Lookahead Optimizer: k steps forward, 1 step back - 2019](https://arxiv.org/pdf/1907.08610) - Source : [lonePatient](https://github.com/lonePatient/lookahead_pytorch)
-  **Prodigy**   : [Prodigy: An Expeditiously Adaptive Parameter-Free Learner - 2024](https://arxiv.org/abs/2306.06101) - Source : [konstmish](https://github.com/konstmish/prodigy)
-  **QHAdam**    : [Quasi-hyperbolic momentum and Adam for deep learning - 2019](https://arxiv.org/pdf/1810.06801.pdf) - Source : [FacebookResearch](https://github.com/facebookresearch/qhoptim)
-  **RAdam**     : [On the Variance of the Adaptive Learning Rate and Beyond - 2020](https://arxiv.org/pdf/1908.03265) - Source : [LiyuanLucasLiu](https://github.com/LiyuanLucasLiu/RAdam)
-  **Ranger**    : [An Adaptive Remote Stochastic Gradient Method for Training Neural Networks - 2019](https://arxiv.org/pdf/1905.01422) - Source : [Less Wright](https://github.com/lessw2020/Ranger-Deep-Learning-Optimizer)
-  **Schedule-Free AdamW / SGD** : [The Road Less Scheduled - 2024](https://arxiv.org/abs/2405.15682) - Source : [facebookresearch](https://github.com/facebookresearch/schedule_free)

## Activation functions
-  **Mish**           : [Mish: A Self Regularized Non-Monotonic Neural Activation Function - 2019](https://arxiv.org/pdf/1908.08681) - Source : [Diganta Misra](https://github.com/digantamisra98/Mish)
-  **Swish/SiLU**     : [Searching for Activation Functions - 2017](https://arxiv.org/abs/1710.05941) - Source : native PyTorch `F.silu`
-  **HardSwish**      : [Searching for MobileNetV3 - 2019](https://arxiv.org/abs/1905.02244) - Source : native PyTorch `F.hardswish`
-  **Squared ReLU**   : [Primer: Searching for Efficient Transformers for Language Modeling - 2021](https://arxiv.org/abs/2109.08668)
-  **FTSwishPlus**    : [Flatten-T Swish: a thresholded ReLU-Swish-like activation function for deep learning - 2018](https://arxiv.org/abs/1812.06247) - Source : [Less Wright](https://github.com/lessw2020/FTSwishPlus)
-  **LiSHT/LightRelu**: [LiSHT: Non-Parametric Linearly Scaled Hyperbolic Tangent Activation Function for Neural Networks - 2019](https://arxiv.org/abs/1901.05894) - Source : [Less Wright](https://github.com/lessw2020/LightRelu)
-  **Threshold Relu** : [An improved activation function for deep learning - Threshold Relu, or TRelu - 2019](https://github.com/lessw2020/TRelu) - Source : [Less Wright](https://github.com/lessw2020/TRelu)

## Losses
-  **ModifiedHuberLoss**  : PyTorch equivalent of the scikit-learn SGDClassifier `modified_huber` loss, binary & multiclass (One-vs-Rest), with `predict_proba`
-  **FocalLoss**          : [Focal Loss for Dense Object Detection - 2017](https://arxiv.org/pdf/1708.02002) - Source : [mbsariyildiz](https://github.com/mbsariyildiz/focal-loss.pytorch)
-  **LabelSmoothingLoss** : [Rethinking the Inception Architecture for Computer Vision - 2015](https://arxiv.org/pdf/1512.00567.pdf) - Source : [OpenNMT](https://github.com/OpenNMT/OpenNMT-py/blob/master/onmt/utils/loss.py)
-  **MultiClassHingeLoss**  : Weston and Watkins multiclass hinge loss (optional squared hinge p=2, per-class weights) - Source : [Hinge loss](https://en.wikipedia.org/wiki/Hinge_loss)
-  **Supervised Contrastive Loss**: [Supervised Contrastive Learning - 2020](https://arxiv.org/pdf/2004.11362.pdf) - Source : [Yonglong Tian](https://github.com/HobbitLong/SupContrast)
