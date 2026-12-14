"""
Title    : Hierarchical Probabilistic Neural Network Language Model - 2005
Authors  : Frederic Morin, Yoshua Bengio
Papers   : https://proceedings.mlr.press/r5/morin05a.html
           Bag of Tricks for Efficient Text Classification - https://aclanthology.org/E17-2068.pdf
Source   : https://github.com/facebookresearch/fastText (HierarchicalSoftmaxLoss)

Note     : Output layer of any classifier producing hidden vectors, e.g. HashedFastText(loss="hs"): forward
           the hidden vectors to log_prob for predictions (log probabilities, handled by the metrics and the
           calibration like logits) and to loss in the model training_loss, which the PytorchModelTrainer uses.
"""
from collections.abc import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class HierarchicalSoftmax(nn.Module):
    """
    Hierarchical softmax over a Huffman tree of the classes, as fastText -loss hs: each class is a leaf and
    p(class) is the product of the binary logistic decisions along its path, one vector per inner node.
    The tree is built with the fastText algorithm, so the node weights of a native model can be reused.
    Training cost per sample is O(dim * log2(num_classes)) instead of O(dim * num_classes).
    """

    def __init__(self, embedding_size: int, class_counts: Sequence[int]):
        """
        :param embedding_size: size of the hidden vectors.
        :param class_counts: number of training samples of each class, frequent classes get short paths.
        """
        super().__init__()
        counts = np.asarray(class_counts, dtype=np.int64)
        n_classes = len(counts)
        if n_classes < 2:
            raise ValueError("Hierarchical softmax needs at least 2 classes")
        # The fastText tree building expects the leaves sorted by decreasing count
        order = np.argsort(-counts, kind="stable")
        paths, codes = self._build_tree(counts[order])
        depth = max(len(p) for p in paths)
        nodes = torch.zeros(n_classes, depth, dtype=torch.long)
        binary = torch.zeros(n_classes, depth, dtype=torch.bool)
        mask = torch.zeros(n_classes, depth, dtype=torch.bool)
        for leaf, cls in enumerate(order):
            nodes[cls, : len(paths[leaf])] = torch.tensor(paths[leaf], dtype=torch.long)
            binary[cls, : len(codes[leaf])] = torch.tensor(codes[leaf], dtype=torch.bool)
            mask[cls, : len(paths[leaf])] = True
        self.register_buffer("nodes", nodes)
        self.register_buffer("codes", binary)
        self.register_buffer("mask", mask)
        # One vector per inner node, zero init as the fastText output matrix
        self.weight = nn.Parameter(torch.zeros(n_classes - 1, embedding_size))

    @staticmethod
    def _build_tree(counts: np.ndarray) -> tuple[list[list[int]], list[list[bool]]]:
        # Port of HierarchicalSoftmaxLoss::buildTree, leaves 0 .. n - 1, inner nodes n .. 2n - 2
        n = len(counts)
        count = [int(c) for c in counts] + [int(1e15)] * (n - 1)
        parent, is_right = [-1] * (2 * n - 1), [False] * (2 * n - 1)
        leaf, node = n - 1, n
        for i in range(n, 2 * n - 1):
            mini = [0, 0]
            for j in range(2):
                if leaf >= 0 and count[leaf] < count[node]:
                    mini[j], leaf = leaf, leaf - 1
                else:
                    mini[j], node = node, node + 1
            count[i] = count[mini[0]] + count[mini[1]]
            parent[mini[0]] = parent[mini[1]] = i
            is_right[mini[1]] = True
        paths, codes = [], []
        for i in range(n):
            path, code, j = [], [], i
            while parent[j] != -1:
                path.append(parent[j] - n)
                code.append(is_right[j])
                j = parent[j]
            paths.append(path)
            codes.append(code)
        return paths, codes

    def _path_log_prob(self, scores: torch.Tensor, codes: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # log sigmoid(s) for a right turn, log(1 - sigmoid(s)) = log sigmoid(-s) for a left one
        return (F.logsigmoid(torch.where(codes, scores, -scores)) * mask).sum(dim=-1)

    def log_prob(self, hidden: torch.Tensor) -> torch.Tensor:
        """
        :param hidden: hidden vectors of shape (batch, embedding_size).
        :returns: log probabilities of every class, shape (batch, num_classes), rows sum to 1 in probability.
        """
        scores = hidden @ self.weight.T
        return self._path_log_prob(scores[:, self.nodes], self.codes, self.mask)

    def loss(self, hidden: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Negative log likelihood computed along the target paths only.
        :param hidden: hidden vectors of shape (batch, embedding_size).
        :param targets: class indices of shape (batch,).
        :returns: mean negative log probability of the targets.
        """
        nodes = self.nodes[targets]
        scores = (hidden.unsqueeze(1) * self.weight[nodes]).sum(dim=-1)
        return -self._path_log_prob(scores, self.codes[targets], self.mask[targets]).mean()
