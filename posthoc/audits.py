"""Shortcut (periphery-only, G6) and label-quality (histopathology-only, G7) audits."""

import numpy as np
import torch

from src.data.dataset import make_eval_loader
from src.eval.metrics import compute_metrics, softmax_np
from utils.device import autocast_context, to_device
from utils.logger import get_logger

logger = get_logger(__name__)


def mask_center(images, area_fraction):
    """Zero the central rectangle covering ``area_fraction`` of each image (B, C, H, W)."""
    _, _, height, width = images.shape
    scale = float(np.sqrt(area_fraction))
    mask_h, mask_w = int(round(height * scale)), int(round(width * scale))
    top, left = (height - mask_h) // 2, (width - mask_w) // 2
    masked = images.clone()
    masked[:, :, top:top + mask_h, left:left + mask_w] = 0.0
    return masked


@torch.no_grad()
def periphery_only_metrics(model, df, cfg, device, amp=False):
    """Metrics of ``model`` with the central ``cfg.eval.periphery_area`` masked."""
    model.eval()
    loader = make_eval_loader(df, cfg)
    logits, labels = [], []
    for images, targets in loader:
        images = mask_center(to_device(images, device, cfg.train.channels_last), cfg.eval.periphery_area)
        with autocast_context(device, amp):
            logits.append(model(images).float().cpu())
        labels.append(targets)
    probs = softmax_np(torch.cat(logits).numpy())
    result = compute_metrics(torch.cat(labels).numpy(), probs, cfg)
    logger.info("periphery-only balanced accuracy %.4f (chance %.4f)", result["bal_acc"], 1 / len(cfg.classes))
    return result


def histo_only_metrics(df, probs, cfg):
    """Metrics restricted to histopathology-confirmed images (``df`` aligned with ``probs``)."""
    keep = (df["dx_type"] == "histo").to_numpy()
    if keep.sum() == 0:
        raise ValueError("no histopathology-confirmed images in the table")
    result = compute_metrics(df["y"].to_numpy()[keep], probs[keep], cfg)
    result["n_images"] = int(keep.sum())
    return result
