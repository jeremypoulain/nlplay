import random
import warnings

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from nlplay.models.pytorch.activations import *
from nlplay.utils.utils import human_readable_size


def set_seed(seed: int = 123):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def label_classes(labels):
    """Keep ordered training labels with a portable NumPy dtype."""
    classes = np.unique(labels)
    if not len(classes):
        raise ValueError("The training split must contain at least one label")
    if classes.dtype.kind != "O":
        return classes
    values = classes.tolist()
    converted = np.asarray(values)
    # Keep the object dtype unless the conversion preserves every value and its identity: converting
    # e.g. Python ints beyond int64 to float64 would collapse distinct classes into one
    if converted.dtype.kind == "O" or len(converted) != len(values) or converted.tolist() != values \
            or np.unique(converted).size != len(values):
        return classes
    return converted


def encode_labels(labels, classes):
    """Map labels to consecutive class IDs using only the training classes."""
    if not np.isin(labels, classes).all():
        raise ValueError("Every label must be present in the training split")
    return np.searchsorted(classes, labels)


def class_weights(labels, num_classes: int | None = None, method: str = "balanced", beta: float = 0.999):
    """
    Per class loss weights against class imbalance, for the weight argument of nn.CrossEntropyLoss, FocalLoss,
    MultiClassHingeLoss or OneVsRestLoss (multiclass).
    :param labels: class index of each training example, e.g. the encoded labels of a dataset.
    :param num_classes: number of classes, max(labels) + 1 by default.
    :param method: "balanced": n / (num_classes * count), the scikit-learn class_weight="balanced" formula.
        "effective": (1 - beta) / (1 - beta^count) normalized to sum to num_classes, the class-balanced weights of
        Cui et al. 2019 (https://arxiv.org/abs/1901.05555), milder than "balanced" for very rare classes.
    :param beta: "effective" only, in [0, 1): 0 gives equal weights, values near 1 approach "balanced".
    :returns: float32 tensor of shape (num_classes,), 0 for the classes without examples.
    """
    labels = torch.as_tensor(np.asarray(labels)).reshape(-1).long()
    if labels.numel() == 0:
        raise ValueError("class_weights needs at least one label")
    if labels.min() < 0:
        raise ValueError("labels must be class indices >= 0")
    num_classes = int(labels.max()) + 1 if num_classes is None else num_classes
    if labels.max() >= num_classes:
        raise ValueError(f"labels must be smaller than num_classes ({num_classes})")
    counts = torch.bincount(labels, minlength=num_classes).double()
    present = counts > 0
    if method == "balanced":
        weights = torch.where(present, labels.numel() / (num_classes * counts.clamp(min=1)), 0.0)
    elif method == "effective":
        if not 0.0 <= beta < 1.0:
            raise ValueError("beta must be in [0, 1)")
        weights = torch.where(present, (1.0 - beta) / (1.0 - beta ** counts.clamp(min=1)), 0.0)
        weights = weights * num_classes / weights.sum()
    else:
        raise ValueError(f"method must be 'balanced' or 'effective', got {method!r}")
    return weights.float()


def move_to_device(inputs, device):
    """Move tensors and tensor containers while retaining named tuple types."""
    if isinstance(inputs, dict):
        return {key: move_to_device(value, device) for key, value in inputs.items()}
    if isinstance(inputs, tuple):
        values = tuple(move_to_device(value, device) for value in inputs)
        return type(inputs)(*values) if hasattr(inputs, "_fields") else values
    if isinstance(inputs, list):
        return [move_to_device(value, device) for value in inputs]
    return inputs.to(device) if hasattr(inputs, "to") else inputs


ACTIVATIONS = {
    "relu": nn.ReLU,
    "relu6": nn.ReLU6,
    "prelu": nn.PReLU,
    "elu": nn.ELU,
    "gelu": nn.GELU,
    "selu": nn.SELU,
    "leakyrelu": nn.LeakyReLU,
    "sigmoid": nn.Sigmoid,
    "tanh": nn.Tanh,
    "hardtanh": nn.Hardtanh,
    "tanhshrink": nn.Tanhshrink,
    "hardshrink": nn.Hardshrink,
    "softshrink": nn.Softshrink,
    "softsign": nn.Softsign,
    "softplus": nn.Softplus,
    "mish": Mish,
    "swish": Swish,
    "silu": Swish,
    "hardswish": HardSwish,
    "squared_relu": SquaredReLU,
    "ftswishplus": FTSwishPlus,
    "lightrelu": LightRelu,
    "trelu": TRelu,
}


def get_activation_func(activation_func_name: str = "relu"):
    if activation_func_name == "none":
        return None
    try:
        # Instantiate on each call, as some activations (e.g. PReLU) have parameters
        return ACTIVATIONS[activation_func_name]()
    except KeyError:
        raise ValueError(f"[!] Invalid activation function: {activation_func_name}") from None


def copy_pretrained_vectors(weight: torch.Tensor, pretrained_vec) -> None:
    """
    Copy pretrained word vectors into an embedding weight, or a slice of it, after checking the shape.
    :param weight: embedding weight (vocabulary_size, embedding_size), or the rows to fill.
    :param pretrained_vec: numpy array, tensor or nested list of the same shape.
    """
    vectors = torch.as_tensor(pretrained_vec, dtype=weight.dtype)
    if vectors.shape != weight.shape:
        raise ValueError(f"pretrained_vec must have shape {tuple(weight.shape)}, got {tuple(vectors.shape)}")
    with torch.no_grad():
        weight.copy_(vectors)


def warn_unused_device(device, model_name: str) -> None:
    """Deprecation of the device argument of models whose weights follow the module device."""
    if device is not None:
        warnings.warn(
            f"{model_name}(device=...) is ignored and deprecated, move the model with .to(device) instead",
            DeprecationWarning, stacklevel=3,
        )


def get_activation_module(activation_func_name: str = "relu") -> nn.Module:
    """Activation module of get_activation_func, nn.Identity for "none", for models applying it unconditionally."""
    activation = get_activation_func(activation_func_name)
    return nn.Identity() if activation is None else activation


def embeddings_to_cosine_similarity_matrix(embedding: torch.Tensor):
    """
    Title    : Converts a a tensor of n embeddings to an (n, n) tensor of similarities.
    Authors  : Dillon Erb - https://github.com/dte
    Papers   : ---
    Source   : https://gist.github.com/dte/e600bb76e72854379f4a306c1873f2c2#file-vectorized_cosine_similarities-py
    """
    dot = embedding @ embedding.t()
    # Zero vectors (e.g. the padding row) get a similarity of 0 instead of NaN
    norm = torch.norm(embedding, 2, 1).clamp(min=torch.finfo(embedding.dtype).tiny)
    return dot / norm.unsqueeze(1) / norm.unsqueeze(0)


def reset_padding_embedding(embedding: nn.Embedding | nn.EmbeddingBag) -> None:
    """
    Zero the padding row, a manual or pretrained init overwrites the zero row set by nn.Embedding.
    :param embedding: embedding layer, left unchanged if it has no padding_idx.
    """
    if embedding.padding_idx is not None:
        with torch.no_grad():
            embedding.weight[embedding.padding_idx].zero_()


def weight_decay_param_groups(model: nn.Module, weight_decay: float) -> list[dict]:
    """
    Optimizer parameter groups with weight decay on the matrices of the linear and convolution layers only:
    embeddings, norms and biases are not decayed, as decay would pull rare token embeddings and norm gains to 0.
    :returns: [decayed group, non decayed group], for e.g. torch.optim.AdamW.
    """
    embedding_params = {
        id(p) for m in model.modules() if isinstance(m, (nn.Embedding, nn.EmbeddingBag)) for p in m.parameters()
    }
    decay, no_decay = [], []
    for p in model.parameters():
        if not p.requires_grad:
            continue
        (decay if p.ndim >= 2 and id(p) not in embedding_params else no_decay).append(p)
    return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]


def padding_mask(x: torch.Tensor, padding_idx: int | None) -> torch.Tensor:
    """
    :param x: token ids of shape (batch, seq_len).
    :param padding_idx: padding token id, None if there is no padding.
    :returns: boolean mask of shape (batch, seq_len), True for real tokens.
    """
    if padding_idx is None:
        return torch.ones_like(x, dtype=torch.bool)
    return x != padding_idx


def compact_padding(x: torch.Tensor, padding_idx: int | None):
    """Move pad tokens to the end while keeping real tokens in order."""
    mask = padding_mask(x, padding_idx)
    if padding_idx is not None:
        order = torch.argsort((~mask).long(), dim=1, stable=True)
        x, mask = x.gather(1, order), mask.gather(1, order)
    return x, mask


def masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """
    Mean over real tokens only, so that the padding length does not scale the representation.
    :param x: features of shape (batch, seq_len, dim).
    :param mask: boolean mask of shape (batch, seq_len), True for real tokens.
    :returns: pooled features of shape (batch, dim), zeros for fully padded sequences.
    """
    mask = mask.unsqueeze(2).to(x.dtype)
    return (x * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)


def masked_max(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """
    Max over real tokens only, so that padding values never win over the real ones.
    :param x: features of shape (batch, seq_len, dim).
    :param mask: boolean mask of shape (batch, seq_len), True for real tokens.
    :returns: pooled features of shape (batch, dim), zeros for fully padded sequences.
    """
    if x.size(1) == 0:
        return torch.zeros(x.size(0), x.size(2), dtype=x.dtype, device=x.device)
    pooled = x.masked_fill(~mask.unsqueeze(2), float("-inf")).max(dim=1).values
    return pooled.masked_fill(~mask.any(dim=1, keepdim=True), 0.0)


def last_token_state(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """
    Features at the last real token of each sequence, whatever the padding side (pre, post or mixed).
    :param x: features of shape (batch, seq_len, dim).
    :param mask: boolean mask of shape (batch, seq_len), True for real tokens.
    :returns: features of shape (batch, dim), zeros for fully padded sequences.
    """
    if x.size(1) == 0:
        return torch.zeros(x.size(0), x.size(2), dtype=x.dtype, device=x.device)
    seq_len = mask.size(1)
    last = seq_len - 1 - mask.flip(1).long().argmax(dim=1)
    out = x[torch.arange(x.size(0), device=x.device), last]
    return out.masked_fill(~mask.any(dim=1, keepdim=True), 0.0)


def run_packed_rnn(rnn: nn.RNNBase, inputs: torch.Tensor, mask: torch.Tensor):
    """
    Run a batch first RNN over the real tokens only, whatever the padding side (pre, post or mixed).
    The real tokens of each sequence are moved to the front, in order, then packed so that padding
    never reaches the recurrence nor the final states.
    :param rnn: batch first nn.RNN, nn.GRU or nn.LSTM.
    :param inputs: inputs of shape (batch, seq_len, input_size).
    :param mask: boolean mask of shape (batch, seq_len), True for real tokens.
    :returns: (outputs of shape (batch, seq_len, hidden * directions) aligned to the front, final hidden
        states h_n of shape (layers * directions, batch, hidden), mask of the aligned outputs).
    """
    seq_len = inputs.size(1)
    lengths = mask.sum(dim=1)
    order = torch.argsort((~mask).to(torch.int8), dim=1, stable=True)
    aligned = inputs.gather(1, order.unsqueeze(2).expand_as(inputs))
    if seq_len == 0:
        aligned = F.pad(aligned, (0, 0, 0, 1))
    # Fully padded sequences run over one dummy step. Suppress its biased hidden state.
    packed = nn.utils.rnn.pack_padded_sequence(
        aligned, lengths.clamp(min=1).cpu(), batch_first=True, enforce_sorted=False
    )
    packed_out, h_n = rnn(packed)
    if isinstance(h_n, tuple):
        h_n = h_n[0]
    outputs, _ = nn.utils.rnn.pad_packed_sequence(packed_out, batch_first=True, total_length=max(1, seq_len))
    h_n = h_n.masked_fill(lengths.eq(0)[None, :, None], 0)
    aligned_mask = torch.arange(seq_len, device=mask.device).unsqueeze(0) < lengths.unsqueeze(1)
    return outputs[:, :seq_len], h_n, aligned_mask


def masked_softmax(vector, mask, dim=-1, memory_efficient=False, mask_fill_value=-1e32):
    """
    Title    : A masked softmax module to correctly implement attention in Pytorch.
    Authors  : Bilal Khan / AllenNLP
    Papers   : ---
    Source   : https://github.com/bkkaggle/pytorch_zoo/blob/master/pytorch_zoo/utils.py
               https://github.com/allenai/allennlp/blob/master/allennlp/nn/util.py

    A masked softmax module to correctly implement attention in Pytorch.
    Implementation adapted from: https://github.com/allenai/allennlp/blob/master/allennlp/nn/util.py
    ``torch.nn.functional.softmax(vector)`` does not work if some elements of ``vector`` should be
    masked.  This performs a softmax on just the non-masked portions of ``vector``.  Passing
    ``None`` in for the mask is also acceptable; you'll just get a regular softmax.
    ``vector`` can have an arbitrary number of dimensions; the only requirement is that ``mask`` is
    broadcastable to ``vector's`` shape.  If ``mask`` has fewer dimensions than ``vector``, we will
    unsqueeze on dimension 1 until they match.  If you need a different unsqueezing of your mask,
    do it yourself before passing the mask into this function.
    Fully masked slices yield zeros by default and a uniform distribution when
    memory_efficient=True, preserving the original behavior.

    Returns:
        torch.tensor: The masked softmaxed output
    """
    if mask is None:
        return F.softmax(vector, dim=dim)
    mask = mask.bool()
    while mask.dim() < vector.dim():
        mask = mask.unsqueeze(1)
    has_tokens = mask.any(dim=dim, keepdim=True)
    uniform_logit = max(torch.finfo(vector.dtype).min, mask_fill_value) if memory_efficient else 0
    scores = vector.masked_fill(~mask, float("-inf")).masked_fill(~has_tokens, uniform_logit)
    probability = F.softmax(scores, dim=dim)
    return probability if memory_efficient else probability.masked_fill(~mask, 0)


def masked_log_softmax(vector, mask, dim=-1):
    """
    Title    : A masked log-softmax module to correctly implement attention in Pytorch.
    Authors  : Bilal Khan / AllenNLP
    Papers   : ---
    Source   : https://github.com/bkkaggle/pytorch_zoo/blob/master/pytorch_zoo/utils.py
               https://github.com/allenai/allennlp/blob/master/allennlp/nn/util.py

    A masked log-softmax module to correctly implement attention in Pytorch.
    Implementation adapted from: https://github.com/allenai/allennlp/blob/master/allennlp/nn/util.py
    ``torch.nn.functional.log_softmax(vector)`` does not work if some elements of ``vector`` should be
    masked.  This performs a log_softmax on just the non-masked portions of ``vector``.  Passing
    ``None`` in for the mask is also acceptable; you'll just get a regular log_softmax.
    ``vector`` can have an arbitrary number of dimensions; the only requirement is that ``mask`` is
    broadcastable to ``vector's`` shape.  If ``mask`` has fewer dimensions than ``vector``, we will
    unsqueeze on dimension 1 until they match.  If you need a different unsqueezing of your mask,
    do it yourself before passing the mask into this function.
    In the case that the input vector is completely masked, the return value of this function is
    arbitrary, but not ``nan``.  You should be masking the result of whatever computation comes out
    of this in that case, anyway, so the specific values returned shouldn't matter.  Also, the way
    that we deal with this case relies on having single-precision floats; mixing half-precision
    floats with fully-masked vectors will likely give you ``nans``.
    If your logits are all extremely negative (i.e., the max value in your logit vector is -50 or
    lower), the way we handle masking here could mess you up.  But if you've got logit values that
    extreme, you've got bigger problems than this.
    Args:
        vector (torch.tensor): The tensor to log-softmax.
        mask (torch.tensor): The tensor to indicate which indices are to be masked and not included in the log-softmax operation.
        dim (int, optional): The dimension to log-softmax over.
                            Defaults to -1.

    Returns:
        torch.tensor: The masked log-softmaxed output
    """
    if mask is not None:
        mask = mask.float()
        while mask.dim() < vector.dim():
            mask = mask.unsqueeze(1)
        # vector + mask.log() is an easy way to zero out masked elements in logspace, but it
        # results in nans when the whole vector is masked.  We need a very small value instead of a
        # zero in the mask for these cases.  log(1 + 1e-45) is still basically 0, so we can safely
        # just add 1e-45 before calling mask.log().  We use 1e-45 because 1e-46 is so small it
        # becomes 0 - this is just the smallest value we can actually use.
        vector = vector + (mask + 1e-45).log()
    return torch.nn.functional.log_softmax(vector, dim=dim)


def get_gpu_info(device):

    device_name = torch.cuda.get_device_name(device)
    # major, minor = torch.cuda.get_device_capability(device)
    # device_capability = "CUDA Compute Capability: {}.{}".format(major, minor)
    mem_tot = human_readable_size(torch.cuda.get_device_properties(device).total_memory)
    mem_alloc = human_readable_size(torch.cuda.memory_allocated(device))
    out = "{} - Memory: {} / {}".format(device_name, mem_alloc, mem_tot)

    return out


def char_token_ids(X, vocab, max_seq: int = 1014):
    """Encode reversed character sequences, reserving len(vocab) for blank positions."""
    if max_seq < 0:
        raise ValueError("max_seq must be nonnegative")
    blank = len(vocab)
    ids = np.full((len(X), max_seq), blank, dtype=np.int32)
    for row, sentence in zip(ids, X, strict=True):
        for pos, char in enumerate(reversed(sentence.lower()[-max_seq:]) if max_seq else ()):
            row[pos] = vocab.get(char, blank)
    return ids


def char_vectorizer(X, vocab, max_seq: int = 1014):
    """
    Function to transform input sentences into a one encoded matrix
    of a form [Sentence Index x Sentence Length x Vocabulary size],
    so that it can be directly fed into a Conv1D layer

    :param X: list of input sentences to be processed
    :param vocab: dict of characters to be taken into account for the vectorization
    :param max_seq: limit the max of a sentence
    :return: (nd.array): vectorized sentences
    """

    ids = char_token_ids(X, vocab, max_seq)
    output = np.zeros((*ids.shape, len(vocab)), dtype=np.float32)
    rows, positions = np.nonzero(ids != len(vocab))
    output[rows, positions, ids[rows, positions]] = 1.0
    return output


def init_tensor(
    tensor,
    init_type="XAVIER_UNIFORM",
    low=0,
    high=1,
    mean=0,
    std=1,
    activation_type="linear",
    fan_mode="FAN_IN",
    negative_slope=0,
):
    """Init torch.Tensor
    Args:
        tensor: Tensor to be initialized.
        init_type: Init type, candidate can be found in InitType.
        low: The lower bound of the uniform distribution,
            useful when init_type is uniform.
        high: The upper bound of the uniform distribution,
            useful when init_type is uniform.
        mean: The mean of the normal distribution,
            useful when init_type is normal.
        std: The standard deviation of the normal distribution,
            useful when init_type is normal.
        activation_type: For xavier and kaiming init,
            coefficient is calculate according the activation_type.
        fan_mode: For kaiming init, fan mode is needed
        negative_slope: For kaiming init,
            coefficient is calculate according the negative_slope.
    Returns:
    """
    if init_type == "UNIFORM":
        return torch.nn.init.uniform_(tensor, a=low, b=high)
    elif init_type == "NORMAL":
        return torch.nn.init.normal_(tensor, mean=mean, std=std)
    elif init_type == "XAVIER_UNIFORM":
        return torch.nn.init.xavier_uniform_(
            tensor, gain=torch.nn.init.calculate_gain(activation_type)
        )
    elif init_type == "XAVIER_NORMAL":
        return torch.nn.init.xavier_normal_(
            tensor, gain=torch.nn.init.calculate_gain(activation_type)
        )
    elif init_type == "KAIMING_UNIFORM":
        return torch.nn.init.kaiming_uniform_(
            tensor, a=negative_slope, mode=fan_mode, nonlinearity=activation_type
        )
    elif init_type == "KAIMING_NORMAL":
        return torch.nn.init.kaiming_normal_(
            tensor, a=negative_slope, mode=fan_mode, nonlinearity=activation_type
        )
    elif init_type == "ORTHOGONAL":
        return torch.nn.init.orthogonal_(
            tensor, gain=torch.nn.init.calculate_gain(activation_type)
        )
    else:
        raise TypeError("Unsupported tensor init type: %s." % init_type)
