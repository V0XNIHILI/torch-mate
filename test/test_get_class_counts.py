import torch
from torch.utils.data import TensorDataset

from torch_mate.data.utils.get_class_counts import get_class_counts


def test_get_class_counts_groups_tensor_labels_by_value():
    data = TensorDataset(torch.arange(3), torch.tensor([9, 2, 9]))

    assert get_class_counts(data) == {9: 2, 2: 1}
