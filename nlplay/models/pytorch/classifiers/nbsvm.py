"""
Title    : Baselines and Bigrams: Simple, Good Sentiment and Topic Classification- 2012
Authors  : Sida Wang and Christopher D. Manning
Papers   : https://www.aclweb.org/anthology/P12-2018.pdf
Source   : https://www.youtube.com/watch?v=XJ_waZlJU8g&feature=youtu.be&t=43m31s
           https://github.com/fastai/fastai/blob/release-1.0.61/old/fastai/nlp.py
Note     : This is the customized version of NBSVM, called NBSVM++ , made by Jeremy Howard & Stephen Merity
"""
import torch
from torch import nn


class NBSVM(nn.Module):
    def __init__(self, vocab_size, n_classes, r, w_adj=0.4, r_adj=10, padding_idx=0):
        super(NBSVM, self).__init__()

        if not -vocab_size - 1 <= padding_idx <= vocab_size:
            raise ValueError("padding_idx must be within the embedding table")
        padding_idx %= vocab_size + 1
        self.w = nn.Embedding(vocab_size + 1, 1, padding_idx=padding_idx)
        with torch.no_grad():
            self.w.weight.uniform_(-0.1, 0.1)
            self.w.weight[padding_idx].zero_()

        ratios = torch.as_tensor(r, dtype=self.w.weight.dtype, device=self.w.weight.device)
        if ratios.shape != (vocab_size, n_classes):
            raise ValueError("r must have shape (vocab_size, n_classes)")
        self.r = nn.Embedding.from_pretrained(
            torch.cat([ratios[:padding_idx], ratios.new_zeros((1, n_classes)), ratios[padding_idx:]]),
            padding_idx=padding_idx,
        )
        self.w_adj = w_adj
        self.r_adj = r_adj

    def forward(self, feat_idx):
        if feat_idx.layout == torch.sparse_csr:
            # The CSR stores feature presence. Values are intentionally ignored by NBSVM++.
            columns = feat_idx.col_indices()
            ids = columns + (columns >= self.w.padding_idx).to(columns.dtype)
            contributions = (self.w(ids) + self.w_adj) * self.r(ids)
            scores = torch.segment_reduce(
                contributions, "sum", offsets=feat_idx.crow_indices(), unsafe=True,
            )
        else:
            contributions = (self.w(feat_idx) + self.w_adj) * self.r(feat_idx)
            scores = contributions.masked_fill(feat_idx.eq(self.w.padding_idx).unsqueeze(-1), 0).sum(dim=1)
        return scores / self.r_adj
