"""Raw-logit inference: checkpoint loading, D4 test-time augmentation, fold ensembling."""

import numpy as np
import torch

from src.config import Config
from src.models.factory import build_model
from utils.device import autocast_context, get_device, to_device


def d4_views(images):
    """The 8 dihedral views of a batch: 4 rotations of the image and of its mirror."""
    views = []
    for base in (images, images.flip(3)):
        for k in range(4):
            views.append(torch.rot90(base, k, (2, 3)))
    return views


@torch.no_grad()
def batch_logits(model, images, tta, device, amp):
    """Logits of one batch, averaged over the D4 views when ``tta`` is on."""
    views = d4_views(images) if tta else [images]
    outputs = []
    for view in views:
        with autocast_context(device, amp):
            outputs.append(model(view).float())
    return torch.stack(outputs).mean(dim=0)


@torch.no_grad()
def predict_logits_tta(model, loader, device, amp=False, tta=True, channels_last=True):
    """Return (logits (N, K), labels (N,)) of a loader, optionally with D4 test-time augmentation."""
    model.eval()
    outputs, labels = [], []
    for images, targets in loader:
        images = to_device(images, device, channels_last)
        outputs.append(batch_logits(model, images, tta, device, amp).cpu())
        labels.append(targets)
    return torch.cat(outputs).numpy(), torch.cat(labels).numpy()


def load_checkpoint(path, device=None):
    """Rebuild a model from an ``engine.save_checkpoint`` file; returns (eval-mode model, Config)."""
    device = device or get_device()
    payload = torch.load(path, map_location="cpu", weights_only=False)
    cfg = Config(payload["config"])
    cfg.model.pretrained = False
    model = build_model(cfg)
    model.load_state_dict(payload["state_dict"])
    return model.to(device).eval(), cfg


def ensemble_logits(models, loader, device, amp=False, tta=True):
    """Return (mean logits (N, K), labels (N,)) of several models over a loader."""
    all_logits, labels = [], None
    for model in models:
        logits, labels = predict_logits_tta(model, loader, device, amp, tta)
        all_logits.append(logits)
    return np.mean(all_logits, axis=0), labels
