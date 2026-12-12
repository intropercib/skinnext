"""Model construction and optimiser parameter groups."""

import timm
import torch
import torch.nn as nn

from utils.logger import get_logger

logger = get_logger(__name__)


class SkinNet(nn.Module):
    """Image classifier: backbone -> dropout -> linear head -> logits."""

    def __init__(self, arch, n_classes=7, drop_rate=0.3, drop_path=0.2, pretrained=True, pool="avg"):
        """Args:
            arch: timm model name.
            drop_rate: dropout before the classifier.
            drop_path: stochastic-depth rate in the backbone.
        """
        super().__init__()
        self.backbone = timm.create_model(
            arch, pretrained=pretrained, num_classes=0, drop_path_rate=drop_path, global_pool=pool,
        )
        self.drop = nn.Dropout(drop_rate)
        self.head = nn.Linear(self.backbone.num_features, n_classes)
        nn.init.trunc_normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        """Return logits of shape (B, n_classes)."""
        return self.head(self.drop(self.backbone(x)))


def build_model(cfg):
    """Create the model described by ``cfg.model`` on the CPU (channels_last if configured)."""
    model = SkinNet(
        cfg.model.arch, n_classes=len(cfg.classes), drop_rate=cfg.model.drop_rate,
        drop_path=cfg.model.drop_path, pretrained=cfg.model.pretrained, pool=cfg.model.pool,
    )
    if cfg.train.channels_last:
        model = model.to(memory_format=torch.channels_last)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    logger.info("model %s with %.1f M parameters", cfg.model.arch, n_params)
    return model


def _is_no_decay(name, parameter):
    """Biases and norm-layer parameters (1-d tensors) are excluded from weight decay."""
    return parameter.ndim <= 1 or name.endswith(".bias")


def _split_decay(named_parameters):
    """Split (name, parameter) pairs into decayed and non-decayed parameter lists."""
    decay, no_decay = [], []
    for name, parameter in named_parameters:
        (no_decay if _is_no_decay(name, parameter) else decay).append(parameter)
    return decay, no_decay


def param_groups(model, lr_backbone, lr_head, weight_decay):
    """Build the four optimiser groups (backbone and head, each with decay and no_decay)."""
    groups = []
    for part, lr in (("backbone", lr_backbone), ("head", lr_head)):
        module = getattr(model, part)
        decay, no_decay = _split_decay(module.named_parameters())
        groups.append(dict(params=decay, lr=lr, weight_decay=weight_decay, name=f"{part}.decay"))
        groups.append(dict(params=no_decay, lr=lr, weight_decay=0.0, name=f"{part}.no_decay"))
    return groups
