from typing import Optional

import torch
from torch.utils.data import Dataset
from torch.utils.data.sampler import WeightedRandomSampler

from tqdm import tqdm


class ImbalancedClassSampler(WeightedRandomSampler):

    def __init__(self,
                 dataset: Dataset,
                 length: Optional[int] = None,
                 replacement: bool = True):
        """Sampler that samples all classes in a balanced fashion when the number of samples per classes are not evenly distributed.

        Args:
            dataset (Dataset): Dataset to sample balancedly.
            length (int): Length of newly 'created' dataset
            replacement (bool, optional): Whether to sample classes with replacement. Defaults to True.
        """

        # Importing data.utils at module level would import the samplers again via FewShot.
        from torch_mate.data.utils.get_class_counts import get_class_counts

        labels = []
        class_counts = get_class_counts(
            tqdm(dataset, desc="Extracting labels for balanced sampling"), labels_out=labels
        )
        sample_weights = 1. / torch.tensor([class_counts[label] for label in labels])

        if length is None:
            length = len(dataset)

        super().__init__(sample_weights, length, replacement=replacement)
