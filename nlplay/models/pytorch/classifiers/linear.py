import torch
import torch.nn as nn
from torch.nn import functional as F


class SMLinearModel(nn.Module):
    """
    Linear softmax classifier with input dropout, on dense rows or on the sparse CSR batches of SparseCSRDataset
    (e.g. CSRDatasetGenerator(sparse=True)), which are never densified.
    """

    def __init__(
            self,
            input_size: int,
            num_classes: int,
            drop_out: float = 0.2,
    ):
        super().__init__()
        self.drop_out = drop_out
        self.fc1 = nn.Linear(input_size, num_classes)

    def forward(self, x):
        if x.layout == torch.sparse_csr:
            # Dropout of the stored values only: the zeros would stay zero, as with dense dropout
            values = x.values()
            if self.drop_out > 0.0:
                values = F.dropout(values, self.drop_out, training=self.training)
            x = torch.sparse_csr_tensor(x.crow_indices(), x.col_indices(), values.to(self.fc1.weight.dtype),
                                        size=x.shape, check_invariants=False)
            return x @ self.fc1.weight.t() + self.fc1.bias
        if self.drop_out > 0.0:
            x = F.dropout(x, self.drop_out, training=self.training)
        return self.fc1(x)
