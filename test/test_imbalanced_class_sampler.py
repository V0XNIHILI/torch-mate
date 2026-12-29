import torch
from torch.utils.data import TensorDataset

from torch_mate.data.samplers.imbalanced_class_sampler import ImbalancedClassSampler

from utils import LabelsAreData


def test_imbalanced_class_sampler_assigns_inverse_frequency_weights():
    data = LabelsAreData([0, 0, 1, 1, 1, 2], length=6)

    sampler = ImbalancedClassSampler(data, length=12)

    expected_weights = torch.tensor([
        1 / 2,
        1 / 2,
        1 / 3,
        1 / 3,
        1 / 3,
        1.0,
    ], dtype=sampler.weights.dtype)

    assert torch.allclose(sampler.weights, expected_weights)
    assert len(sampler) == 12
    assert sampler.replacement


def test_sampler_reads_sparse_tensor_labels_once():
    class CountingDataset(TensorDataset):
        reads = 0

        def __getitem__(self, index):
            sample = super().__getitem__(index)
            self.reads += 1
            return sample

    data = CountingDataset(torch.arange(4), torch.tensor([9, 2, 9, 5]))
    sampler = ImbalancedClassSampler(data, replacement=False)

    assert data.reads == len(data)
    assert sampler.weights.tolist() == [0.5, 1.0, 0.5, 1.0]
    assert len(sampler) == len(data)
    assert not sampler.replacement


def test_sampler_with_one_sample():
    sampler = ImbalancedClassSampler(LabelsAreData([7], length=1))

    assert sampler.weights.tolist() == [1.0]
    assert list(sampler) == [0]
