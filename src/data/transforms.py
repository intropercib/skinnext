"""Image pipelines for training and evaluation, and the CutMix batch mixer."""

import cv2
import albumentations as A
import numpy as np
import timm
import torch
from albumentations.pytorch import ToTensorV2

from utils.logger import get_logger

logger = get_logger(__name__)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def get_mean_std(cfg):
    """Normalisation (mean, std) of the pretrained backbone; falls back to ImageNet."""
    try:
        pretrained_cfg = timm.get_pretrained_cfg(cfg.model.arch)
    except Exception:  # timm raises different errors for unknown tags
        pretrained_cfg = None
    if pretrained_cfg is None:
        return IMAGENET_MEAN, IMAGENET_STD
    return tuple(pretrained_cfg.mean), tuple(pretrained_cfg.std)


def _random_resized_crop(height, width, scale, ratio):
    """RandomResizedCrop for both albumentations signatures (size= in 2.x, height/width in 1.x)."""
    try:
        return A.RandomResizedCrop(
            size=(height, width), scale=tuple(scale), ratio=tuple(ratio),
            interpolation=cv2.INTER_AREA,
        )
    except (TypeError, ValueError):
        return A.RandomResizedCrop(
            height=height, width=width, scale=tuple(scale), ratio=tuple(ratio),
            interpolation=cv2.INTER_AREA,
        )


def _compose(steps, seed=None):
    """A.Compose with an optional seed; the seed argument exists from albumentations 2.0 on."""
    if seed is None:
        return A.Compose(steps)
    try:
        return A.Compose(steps, seed=seed)
    except TypeError:
        return A.Compose(steps)


def build_train_transform(cfg, seed=None):
    """Random training pipeline: D4, random-resized crop, colour jitter, normalise."""
    height, width = cfg.data.img_hw
    mean, std = get_mean_std(cfg)
    steps = []
    if cfg.aug.d4:
        steps += [A.HorizontalFlip(p=0.5), A.VerticalFlip(p=0.5), A.RandomRotate90(p=0.5)]
    steps.append(_random_resized_crop(height, width, cfg.aug.rrc_scale, cfg.aug.rrc_ratio))
    if cfg.aug.color_jitter_p > 0:
        brightness, contrast, saturation, hue = cfg.aug.color_jitter
        steps.append(A.ColorJitter(
            brightness=brightness, contrast=contrast, saturation=saturation, hue=hue,
            p=cfg.aug.color_jitter_p,
        ))
    steps += [A.Normalize(mean=mean, std=std), ToTensorV2()]
    return _compose(steps, seed)


def build_eval_transform(cfg):
    """Deterministic pipeline for validation, test and inference: resize and normalise."""
    height, width = cfg.data.img_hw
    mean, std = get_mean_std(cfg)
    return A.Compose([
        A.Resize(height, width, interpolation=cv2.INTER_AREA),
        A.Normalize(mean=mean, std=std),
        ToTensorV2(),
    ])


class CutMix:
    """CutMix on a batch of images with soft targets; one box per batch."""

    def __init__(self, alpha=1.0, p=0.5, rng=None):
        """Args:
            alpha: parameter of the Beta(alpha, alpha) distribution of the area ratio.
            p: probability that a batch is mixed.
            rng: numpy RandomState (default: the global numpy generator).
        """
        self.alpha = alpha
        self.p = p
        self.rng = rng if rng is not None else np.random

    def __call__(self, images, targets):
        """Mix a batch.

        Args:
            images: float tensor (B, C, H, W).
            targets: float tensor (B, K) of soft labels.

        Returns:
            (images, targets); an unmixed batch is returned as is.
        """
        if self.p <= 0 or images.size(0) < 2 or self.rng.rand() >= self.p:
            return images, targets

        batch, _, height, width = images.shape
        lam = self.rng.beta(self.alpha, self.alpha)
        ratio = np.sqrt(1.0 - lam)
        cut_h, cut_w = int(height * ratio), int(width * ratio)
        centre_y, centre_x = self.rng.randint(height), self.rng.randint(width)
        y1, y2 = np.clip(centre_y - cut_h // 2, 0, height), np.clip(centre_y + cut_h // 2, 0, height)
        x1, x2 = np.clip(centre_x - cut_w // 2, 0, width), np.clip(centre_x + cut_w // 2, 0, width)

        permutation = torch.as_tensor(self.rng.permutation(batch), device=images.device)
        mixed = images.clone()
        mixed[:, :, y1:y2, x1:x2] = images[permutation][:, :, y1:y2, x1:x2]

        pasted_share = float((y2 - y1) * (x2 - x1)) / (height * width)
        kept = 1.0 - pasted_share
        return mixed, kept * targets + pasted_share * targets[permutation]
