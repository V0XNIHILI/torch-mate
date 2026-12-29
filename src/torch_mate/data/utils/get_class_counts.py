from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch


def get_class_counts(dataset: Iterable[Tuple[Any, Any]], *,
                     labels_out: Optional[List[Any]] = None) -> Dict[Any, int]:
    """Get the number of samples for each class in a dataset.

    Args:
        dataset: An iterable of (sample, label) pairs.
        labels_out: If provided, append each label in dataset order while counting.

    Returns:
        dict: A dictionary of class counts.
    """

    class_counts = {}

    for _, label in dataset:
        if isinstance(label, torch.Tensor):
            label = label.item()
        if labels_out is not None:
            labels_out.append(label)

        class_counts[label] = class_counts.get(label, 0) + 1

    return class_counts
