"""Soft-target cross-entropy loss with label smoothing."""

import torch.nn as nn
import torch.nn.functional as F


def smooth_one_hot(y, n_classes, smoothing):
    """Label-smoothed one-hot targets (B, K): ``1 - s + s/K`` on the label, ``s/K`` elsewhere."""
    one_hot = F.one_hot(y, n_classes).float()
    return one_hot * (1.0 - smoothing) + smoothing / n_classes


class SoftTargetLoss(nn.Module):
    """Cross-entropy against soft targets: ``-sum_c t_c * log p_c``, averaged over the batch."""

    def forward(self, logits, targets):
        """Return the mean loss for (B, K) logits and (B, K) soft targets."""
        log_p = F.log_softmax(logits.float(), dim=1)
        return -(targets * log_p).sum(dim=1).mean()
