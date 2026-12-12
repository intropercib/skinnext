"""Exponential moving average (EMA) of the model weights."""

import copy

import torch


class ModelEma:
    """Shadow copy of a model whose weights follow an exponential average."""

    def __init__(self, model, decay=0.998):
        """Args:
            decay: shadow = decay * shadow + (1 - decay) * model, per step.
        """
        self.decay = decay
        self.module = copy.deepcopy(model).eval()
        for parameter in self.module.parameters():
            parameter.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        """Move the shadow weights one step towards ``model``."""
        shadow = self.module.state_dict()
        for name, value in model.state_dict().items():
            if shadow[name].dtype.is_floating_point:
                shadow[name].mul_(self.decay).add_(value.detach(), alpha=1.0 - self.decay)
            else:
                shadow[name].copy_(value)
