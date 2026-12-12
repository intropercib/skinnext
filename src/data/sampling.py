"""Class counts and the class-balanced sampler of the training loader."""

import numpy as np
import torch
from torch.utils.data import WeightedRandomSampler


def class_counts(y, n_classes):
    """Number of samples of each class as a float array of length ``n_classes``."""
    return np.bincount(np.asarray(y, dtype=int), minlength=n_classes).astype(np.float64)


def class_sampling_probs(counts, q):
    """Per-class sampling probability proportional to ``count ** q``."""
    scaled = np.power(counts, q)
    return scaled / scaled.sum()


def make_sampler(y, q, n_classes, generator=None):
    """Sampler that draws class c with probability proportional to ``count_c ** q``.

    Args:
        generator: optional torch.Generator for reproducible draws.

    Returns:
        A WeightedRandomSampler drawing ``len(y)`` images per epoch, with replacement.
    """
    y = np.asarray(y, dtype=int)
    counts = class_counts(y, n_classes)
    per_image = class_sampling_probs(counts, q)[y] / counts[y]
    return WeightedRandomSampler(
        torch.as_tensor(per_image, dtype=torch.double), num_samples=len(y),
        replacement=True, generator=generator,
    )
