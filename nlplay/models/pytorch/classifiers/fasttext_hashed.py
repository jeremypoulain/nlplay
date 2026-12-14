"""
Title    : Bag of Tricks for Efficient Text Classification - 2017
Authors  : Armand Joulin, Edouard Grave, Piotr Bojanowski, Tomas Mikolov
Papers   : https://aclanthology.org/E17-2068.pdf
Source   : https://github.com/facebookresearch/fastText (C++ reference implementation)
           https://github.com/InseeFrLab/torchTextClassifiers (PyTorch lineage)

Note     : fastText as in the C++ supervised mode rather than a bag of words: the input is the flat bag
           of word ids, hashed word n-grams and hashed character n-grams built by FastTextFeaturizer,
           averaged by a single EmbeddingBag of nwords + bucket rows, followed by a linear layer without
           bias (loss="softmax") or a Huffman tree hierarchical softmax (loss="hs"), initialized like
           fastText (input uniform in +-1 / dim, output zero). Train it with fasttext_optimizer, SGD with
           the linear learning rate decay of fastText by default, sparse=True keeps the updates of the
           large embedding table cheap.
"""
from collections.abc import Sequence

import numpy as np
import torch
import torch.nn as nn

from nlplay.models.pytorch.layers.hierarchical_softmax import HierarchicalSoftmax
from nlplay.models.pytorch.optimizer.combined import CombinedOptimizer, CombinedScheduler
from nlplay.models.pytorch.optimizer.prodigy import Prodigy
from nlplay.models.pytorch.optimizer.schedulefree import AdamWScheduleFree, SGDScheduleFree
from nlplay.models.pytorch.optimizer.schedules import linear_decay
from nlplay.models.sklearn.classifiers.skl_fasttext import _fasttext_pybind


class HashedFastText(nn.Module):
    def __init__(
        self,
        num_features: int,
        num_classes: int,
        embedding_size: int = 100,
        drop_out: float = 0.0,
        bias: bool = False,
        sparse: bool = False,
        fasttext_init: bool = True,
        loss: str = "softmax",
        class_counts: Sequence[int] | None = None,
    ):
        """
        :param num_features: size of the feature space, FastTextFeaturizer.num_features (nwords + bucket).
        :param num_classes: number of classes.
        :param embedding_size: size of the embeddings (fastText -dim).
        :param drop_out: dropout on the averaged features, 0 as in fastText.
        :param bias: output layer bias, fastText has none, softmax only.
        :param sparse: sparse gradients for the embedding table, see fasttext_optimizer.
        :param fasttext_init: input uniform in +-1 / embedding_size and zero output as in fastText,
            PyTorch default init otherwise.
        :param loss: "softmax" → forward returns raw scores for CrossEntropyLoss, "hs" → hierarchical
            softmax, forward returns log probabilities (NLLLoss) and training_loss only computes the target
            paths, which the PytorchModelTrainer uses automatically.
        :param class_counts: number of training samples of each class, required by loss="hs".
        """
        super().__init__()
        if not 0.0 <= drop_out < 1.0:
            raise ValueError("drop_out must be in [0, 1)")
        if loss not in ("softmax", "hs"):
            raise ValueError(f"Unknown loss: {loss}")
        if loss == "hs" and (class_counts is None or len(class_counts) != num_classes):
            raise ValueError("loss='hs' requires class_counts with one count per class")
        self.num_features = num_features
        self.loss_name = loss
        # One extra row used as padding for batches of padded feature ids, never averaged
        self.embedding = nn.EmbeddingBag(
            num_features + 1, embedding_size, mode="mean", sparse=sparse, padding_idx=num_features
        )
        self.dropout = nn.Dropout(drop_out)
        if loss == "hs":
            self.hs = HierarchicalSoftmax(embedding_size, class_counts)
        else:
            self.fc1 = nn.Linear(embedding_size, num_classes, bias=bias)
        if fasttext_init:
            with torch.no_grad():
                nn.init.uniform_(self.embedding.weight, -1.0 / embedding_size, 1.0 / embedding_size)
                self.embedding.weight[num_features].zero_()
                if loss == "softmax":
                    nn.init.zeros_(self.fc1.weight)
                    if bias:
                        nn.init.zeros_(self.fc1.bias)

    @property
    def padding_idx(self) -> int:
        return self.num_features

    def hidden(self, x: torch.Tensor, offsets: torch.Tensor | None = None) -> torch.Tensor:
        """
        :param x: padded feature ids of shape (batch, n_features) padded with padding_idx, or flat
            feature ids of shape (total_features,) with offsets.
        :param offsets: start of each text in x when x is flat.
        :returns: averaged feature embeddings of shape (batch, embedding_size), after dropout.
        """
        if offsets is None and x.dim() == 2 and x.size(1) == 0:
            # A zero-width batch cannot go through EmbeddingBag, treat it as one padded column
            padded = torch.full((x.size(0), 1), self.padding_idx, dtype=x.dtype, device=x.device)
            return self.dropout(self.embedding(padded))
        return self.dropout(self.embedding(x, offsets))

    def forward(self, x: torch.Tensor, offsets: torch.Tensor | None = None) -> torch.Tensor:
        """
        :param x: padded feature ids of shape (batch, n_features) padded with padding_idx, or flat
            feature ids of shape (total_features,) with offsets.
        :param offsets: start of each text in x when x is flat.
        :returns: raw scores (softmax) or log probabilities (hs) of shape (batch, num_classes).
        """
        hidden = self.hidden(x, offsets)
        return self.hs.log_prob(hidden) if self.loss_name == "hs" else self.fc1(hidden)

    def training_loss(self, x: torch.Tensor, targets: torch.Tensor, offsets: torch.Tensor | None = None):
        """
        :param x: feature ids, as in forward.
        :param targets: class indices of shape (batch,).
        :param offsets: start of each text in x when x is flat.
        :returns: the hierarchical softmax loss over the target paths only, None for loss="softmax"
            (the PytorchModelTrainer then uses its criterion).
        """
        if self.loss_name != "hs":
            return None
        return self.hs.loss(self.hidden(x, offsets), targets)

    @torch.no_grad()
    def load_word_vectors(self, featurizer, words: Sequence[str], vectors: np.ndarray) -> int:
        """
        Copy pretrained word vectors into the word rows, n-gram rows keep their init, as fastText
        -pretrainedVectors. Fit the featurizer with pretrained_words=words to keep all of them.
        :param featurizer: fitted FastTextFeaturizer used to build the features.
        :param words: pretrained words, e.g. from read_word_vectors.
        :param vectors: pretrained vectors of shape (len(words), embedding_size).
        :returns: number of vocabulary words initialized from the pretrained vectors.
        """
        vectors = torch.as_tensor(np.asarray(vectors), dtype=self.embedding.weight.dtype)
        if vectors.shape != (len(words), self.embedding.embedding_dim):
            raise ValueError(
                f"vectors must have shape ({len(words)}, {self.embedding.embedding_dim}), got {tuple(vectors.shape)}"
            )
        rows = [(featurizer.word2id_[w], i) for i, w in enumerate(words) if w in featurizer.word2id_]
        if rows:
            ids, src = map(list, zip(*rows))
            self.embedding.weight[ids] = vectors[src].to(self.embedding.weight.device)
        return len(rows)

    @classmethod
    def from_fasttext(cls, native_model, **kwargs) -> "HashedFastText":
        """
        Copy the weights of a native fastText supervised model (fasttext python package), softmax or hs.
        :param native_model: loaded fasttext model, with its input matrix of nwords + bucket rows.
        :param kwargs: extra HashedFastText parameters.
        :returns: a model producing the same predictions as the native model for the same feature ids,
            classes in the native_model.labels order.
        """
        loss_name = _fasttext_pybind().loss_name
        input_matrix = torch.as_tensor(np.asarray(native_model.get_input_matrix()), dtype=torch.float32)
        output_matrix = torch.as_tensor(np.asarray(native_model.get_output_matrix()), dtype=torch.float32)
        num_classes = len(native_model.labels)
        native_loss = native_model.f.getArgs().loss
        if native_loss == loss_name.hs:
            is_hs, expected_loss = True, "hs"
        elif native_loss == loss_name.softmax:
            is_hs, expected_loss = False, "softmax"
        else:
            # e.g. ova scores are independent sigmoids, a softmax head would not preserve them
            raise ValueError(
                f"only native softmax and hs fastText models can be converted, got loss {native_loss!r}"
            )
        if "loss" in kwargs and kwargs["loss"] != expected_loss:
            raise ValueError(
                f"the native model uses loss={expected_loss!r}, got conflicting loss={kwargs['loss']!r}"
            )
        if is_hs:
            class_counts = native_model.get_labels(include_freq=True)[1]
            if kwargs.get("class_counts") is not None and list(kwargs["class_counts"]) != list(class_counts):
                raise ValueError(
                    f"class_counts must match the native label counts {list(class_counts)}, "
                    f"got {list(kwargs['class_counts'])}"
                )
            kwargs.update(loss="hs", class_counts=class_counts)
        elif kwargs.get("class_counts") is not None:
            raise ValueError("class_counts only applies to an hs model, the native model is softmax")
        else:
            kwargs.update(loss="softmax")
        model = cls(input_matrix.size(0), num_classes, input_matrix.size(1), fasttext_init=False, **kwargs)
        with torch.no_grad():
            model.embedding.weight[:-1].copy_(input_matrix)
            model.embedding.weight[-1].zero_()
            if is_hs:
                # The native output matrix has one row per class, the first num_classes - 1 are the nodes
                model.hs.weight.copy_(output_matrix[: num_classes - 1])
            else:
                model.fc1.weight.copy_(output_matrix)
                if model.fc1.bias is not None:
                    model.fc1.bias.zero_()
        return model


def fasttext_optimizer(
    model: nn.Module,
    lr: float,
    total_steps: int | None,
    optimizer: str | type[torch.optim.Optimizer] = "sgd",
    warmup_steps: int = 0,
    sparse_lr: float | None = None,
    **optimizer_kwargs,
):
    """
    Optimizer and per step linear learning rate decay for HashedFastText (or any model), sparse aware:
    parameters receiving sparse gradients (EmbeddingBag(sparse=True)) go to the same optimizer when it
    supports them (SGD, Adagrad), to a SparseAdam otherwise.
    Native fastText behavior: optimizer="sgd", warmup_steps=0, no weight_decay, with a model built with
    sparse=True and drop_out=0. fastText updates after every sample (batch_size=1) with lr=0.1 and decays
    the rate with the share of processed tokens, here the decay follows the optimizer steps, so with
    minibatches raise lr (0.5 to 1 is a usual start) rather than keeping 0.1.
    :param model: model to optimize.
    Schedule-free optimizers ("adamw_schedulefree", "sgd_schedulefree") get no scheduler, their warmup is built
    in and total_steps is not needed (only for the SparseAdam of sparse embeddings), they need
    optimizer.train() / optimizer.eval() calls, which the PytorchModelTrainer does. "prodigy" estimates the
    learning rate itself, keep lr=1.0, its safeguard_warmup is enabled with warmup_steps. For fully learning
    rate free training, use them with dense embeddings (sparse=False), the SparseAdam lr is not estimated.
    Performance: dense embedding gradients update the whole nwords + bucket table at every step, sparse ones only
    the rows of the batch. Measured on CPU (4 threads, dim 50, batch 64, AG News): sparse SGD 2 to 3 ms per step
    whatever the bucket, dense AdamW / schedule-free / Prodigy 73 to 97 ms per step with 200k buckets and 317 to
    522 ms with 1M buckets. With large hash tables, prefer sparse SGD (or sparse Adam) and tune the learning rate
    rather than paying the dense update of the learning rate free optimizers.
    :param lr: peak learning rate, fastText uses 0.1 with SGD on single samples, minibatch SGD usually
        needs 0.5 to 1, Adam / AdamW around 1e-3 to 1e-2, AdamW schedule-free 1 to 10 times AdamW, Prodigy 1.0.
    :param total_steps: total number of optimizer steps, i.e. epochs * batches per epoch, may be None for
        schedule-free optimizers with dense embeddings.
    :param optimizer: "sgd", "adam", "adamw", "adagrad", "rmsprop", "adamw_schedulefree", "sgd_schedulefree",
        "prodigy" or a torch.optim.Optimizer class.
    :param warmup_steps: steps of linear warmup before the decay.
    :param sparse_lr: learning rate of the SparseAdam used for sparse parameters, lr if None.
    :param optimizer_kwargs: extra arguments of the optimizer, e.g. weight_decay (dense parameters only).
    :returns: (optimizer, scheduler), step the scheduler after every optimizer step, as the
        PytorchModelTrainer does, scheduler is None for schedule-free optimizers of dense parameters only.
    """
    optimizers_by_name = {
        "sgd": torch.optim.SGD,
        "adam": torch.optim.Adam,
        "adamw": torch.optim.AdamW,
        "adagrad": torch.optim.Adagrad,
        "rmsprop": torch.optim.RMSprop,
        "adamw_schedulefree": AdamWScheduleFree,
        "sgd_schedulefree": SGDScheduleFree,
        "prodigy": Prodigy,
    }
    # Optimizers without learning rate schedule, their warmup is built in
    schedule_free_cls = (AdamWScheduleFree, SGDScheduleFree)
    # Optimizers accepting sparse gradients, the others get SparseAdam for the sparse parameters
    sparse_ok_cls = (torch.optim.SGD, torch.optim.Adagrad, torch.optim.SparseAdam)

    optimizer_cls = optimizers_by_name[optimizer.lower()] if isinstance(optimizer, str) else optimizer
    schedule_free = issubclass(optimizer_cls, schedule_free_cls)
    if schedule_free:
        optimizer_kwargs.setdefault("warmup_steps", warmup_steps)
    elif issubclass(optimizer_cls, Prodigy) and warmup_steps > 0:
        optimizer_kwargs.setdefault("safeguard_warmup", True)
    sparse_params = [
        m.weight for m in model.modules()
        if isinstance(m, (nn.Embedding, nn.EmbeddingBag)) and m.sparse and m.weight.requires_grad
    ]
    sparse_ids = {id(p) for p in sparse_params}
    dense_params = [p for p in model.parameters() if p.requires_grad and id(p) not in sparse_ids]

    if sparse_params and dense_params and issubclass(optimizer_cls, torch.optim.SparseAdam):
        raise ValueError(
            "SparseAdam only supports sparse gradients, it cannot train the dense parameters of this "
            "model; use it only for a model whose trainable parameters are all sparse, or another optimizer"
        )
    if not sparse_params:
        optimizers = [optimizer_cls(dense_params, lr=lr, **optimizer_kwargs)]
    elif issubclass(optimizer_cls, sparse_ok_cls) and not optimizer_kwargs.get("weight_decay"):
        # One group without weight decay, the layout of existing checkpoints
        optimizers = [optimizer_cls(sparse_params + dense_params, lr=lr, **optimizer_kwargs)]
    elif issubclass(optimizer_cls, sparse_ok_cls):
        # Weight decay is dense only: decay would also try to add the dense decay term to sparse rows
        group_kwargs = dict(optimizer_kwargs)
        dense_weight_decay = group_kwargs.pop("weight_decay", None)
        groups = [{"params": sparse_params, "weight_decay": 0.0}]
        if dense_params:
            dense_group = {"params": dense_params}
            if dense_weight_decay is not None:
                dense_group["weight_decay"] = dense_weight_decay
            groups.append(dense_group)
        optimizers = [optimizer_cls(groups, lr=lr, **group_kwargs)]
    else:
        optimizers = [torch.optim.SparseAdam(sparse_params, lr=lr if sparse_lr is None else sparse_lr)]
        if dense_params:
            optimizers.append(optimizer_cls(dense_params, lr=lr, **optimizer_kwargs))
    decayed = [opt for opt in optimizers if not isinstance(opt, schedule_free_cls)]
    if decayed and total_steps is None:
        raise ValueError("total_steps is required for the learning rate decay")
    schedulers = [torch.optim.lr_scheduler.LambdaLR(opt, linear_decay(total_steps, warmup_steps)) for opt in decayed]
    optimizer = optimizers[0] if len(optimizers) == 1 else CombinedOptimizer(optimizers)
    scheduler = None if not schedulers else schedulers[0] if len(schedulers) == 1 else CombinedScheduler(schedulers)
    return optimizer, scheduler


def fasttext_sgd(model: nn.Module, lr: float, total_steps: int):
    """
    Plain SGD with the linear learning rate decay of fastText, kept for backward compatibility.
    :param model: model to optimize.
    :param lr: initial learning rate.
    :param total_steps: total number of optimizer steps.
    :returns: (optimizer, scheduler).
    """
    return fasttext_optimizer(model, lr, total_steps, optimizer="sgd")
