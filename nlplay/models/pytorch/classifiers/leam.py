"""
Title   : Joint Embedding of Words and Labels for Text Classification
Author  : Guoyin Wang, Chunyuan Li, Wenlin Wang, Yizhe Zhang,
          Dinghan Shen, Xinyuan Zhang, Ricardo Henao, Lawrence Carin
Papers  : https://arxiv.org/pdf/1805.04174.pdf
Source  : https://github.com/guoyinwang/LEAM
          https://github.com/yzye/leam
"""
import torch
import torch.nn as nn
from torch.nn import functional as F, init
from nlplay.models.pytorch.utils import copy_pretrained_vectors, warn_unused_device, compact_padding, get_activation_module, reset_padding_embedding


class LEAM(nn.Module):
    def __init__(
        self,
        num_classes: int,
        vocabulary_size: int,
        embedding_size: int,
        ngram: int = 55,
        fc_hidden_sizes: list | None = None,
        fc_activation_functions: list | None = None,
        fc_dropouts: list | None = None,
        pretrained_vec=None,
        update_embedding: bool = True,
        padding_idx: int = 0,
        device: str | None = None,
        class_penalty: float = 1.0,
    ):
        """
        :param ngram: width of the attention window over the word / label compatibility scores,
            55 in the reference code.
        :param device: deprecated and unused, kept for backward compatibility, the input device is used.
        :param class_penalty: weight of the class embeddings regularization of the paper, see
            regularization_loss, 0 → disabled.
        """
        super(LEAM, self).__init__()
        if fc_hidden_sizes is None:
            fc_hidden_sizes = [25]
        if fc_activation_functions is None:
            fc_activation_functions = ["relu"]
        if fc_dropouts is None:
            fc_dropouts = [0.5]

        self.num_classes = num_classes
        self.pretrained_vec = pretrained_vec
        warn_unused_device(device, "LEAM")
        self.device = device
        self.class_penalty = class_penalty
        self.padding_idx = padding_idx

        self.hidden_sizes = fc_hidden_sizes
        self.embedding = nn.Embedding(
            num_embeddings=vocabulary_size,
            embedding_dim=embedding_size,
            padding_idx=padding_idx,
        )
        if self.pretrained_vec is not None:
            copy_pretrained_vectors(self.embedding.weight, self.pretrained_vec)
        else:
            init.xavier_uniform_(self.embedding.weight)
        reset_padding_embedding(self.embedding)
        self.embedding.weight.requires_grad = update_embedding

        self.embedding_class = nn.Embedding(num_classes, embedding_size)
        self.conv = torch.nn.Conv1d(
            in_channels=num_classes, out_channels=num_classes, kernel_size=ngram, padding="same"
        )

        self.hidden_sizes = [embedding_size] + self.hidden_sizes + [num_classes]
        modules = []
        for i in range(len(self.hidden_sizes)-1):
             modules.append(nn.Linear(in_features=self.hidden_sizes[i], out_features=self.hidden_sizes[i + 1]))
             if i < len(self.hidden_sizes)-2:
                 modules.append(get_activation_module(fc_activation_functions[i]))
                 if fc_dropouts[i] is not None:
                     if fc_dropouts[i] > 0.0:
                         modules.append(torch.nn.Dropout(p=fc_dropouts[i]))
        self.module_list = nn.ModuleList(modules)

    def forward(self, x):

        # Compact interior padding to the end first, so the attention convolution of a real token
        # sees the previous real tokens rather than padding (trailing padding is unchanged)
        x, mask = compact_padding(x, self.embedding.padding_idx)

        # w_emb : Token Embedding
        # cls_emb : class/label Embedding
        w_emb = self.embedding(x)
        class_ids = torch.arange(self.num_classes, device=x.device).expand(x.size(0), -1)
        cls_emb = self.embedding_class(class_ids)

        # Joint Embeddings of Words and Labels via cosine similarity
        w_emb_norm = F.normalize(w_emb, p=2, dim=2).permute(0, 2, 1)
        cls_emb_norm = F.normalize(cls_emb, p=2, dim=2)

        # beta : The compatibility / attention score for the entire text sequence
        g = torch.bmm(cls_emb_norm, w_emb_norm)
        g = F.relu(self.conv(g))
        beta = torch.max(g, 1)[0].unsqueeze(2)
        # Softmax over the real tokens only, fully padded sequences get a zero attention
        mask = mask.unsqueeze(2)
        beta = F.softmax(beta.masked_fill(~mask, float("-inf")), 1).nan_to_num(0.0)

        # z : weighted averaging of word embeddings through the proposed label attentive score
        z = torch.mul(beta, w_emb)
        z = z.sum(1)

        return self._classify(z)

    def _classify(self, z):
        # Optional MLP layers on top
        for m in self.module_list:
            z = m(z)
        return z

    def regularization_loss(self) -> torch.Tensor:
        """
        Class embeddings regularization of the paper: each class embedding, fed to the classifier,
        must predict its own class. The PytorchModelTrainer adds it to the training loss.
        :returns: class_penalty * cross entropy of the class embeddings classification.
        """
        logits = self._classify(self.embedding_class.weight)
        targets = torch.arange(self.num_classes, device=logits.device)
        return self.class_penalty * F.cross_entropy(logits, targets)
