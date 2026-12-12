"""Offline image cache, the Dataset and the DataLoader factories."""

import cv2
import torch
from torch.utils.data import DataLoader, Dataset

from src.config import resolve_path
from src.data.sampling import make_sampler
from src.data.transforms import build_eval_transform, build_train_transform
from utils.helpers import ensure_dir
from utils.logger import get_logger
from utils.seed import worker_init_fn

logger = get_logger(__name__)


def cache_hw(cfg):
    """Size (height, width) of the cached copies: ``data.img_hw`` times ``data.cache_scale``."""
    height, width = cfg.data.img_hw
    return round(height * cfg.data.cache_scale), round(width * cfg.data.cache_scale)


def native_hw(cfg):
    """Size (height, width) of the original images, from ``data.expected_wh``."""
    width, height = cfg.data.expected_wh
    return height, width


def cache_active(cfg):
    """True when cached copies are used, i.e. they are smaller than the originals."""
    if not cfg.data.use_cache:
        return False
    cache_h, cache_w = cache_hw(cfg)
    native_h, native_w = native_hw(cfg)
    return cache_h < native_h and cache_w < native_w


def cache_dir(cfg):
    """Folder of the cached copies: ``paths.cache_dir/<height>x<width>``."""
    height, width = cache_hw(cfg)
    return resolve_path(cfg, cfg.paths.cache_dir) / f"{height}x{width}"


def cache_file(cfg, image_id):
    """Path of the cached JPEG of one image."""
    return cache_dir(cfg) / f"{image_id}.jpg"


def read_image(path):
    """Read an image file as an RGB uint8 array.

    Raises:
        FileNotFoundError: when the file is missing or cannot be decoded.
    """
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"cannot read image {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def build_cache(meta, cfg):
    """Resize every image once to the cache size and store it as a JPEG; existing files are kept.

    Args:
        meta: DataFrame with image_id and path (raw file).

    Returns:
        Number of files written (0 when the cache is not used).
    """
    if not cache_active(cfg):
        logger.info("cache not used: input %s, cache size %s would reach the original size %s; "
                    "reading the original files", list(cfg.data.img_hw), cache_hw(cfg), native_hw(cfg))
        return 0
    folder = ensure_dir(cache_dir(cfg))
    height, width = cache_hw(cfg)
    written = 0
    for record in meta.itertuples():
        target = cache_file(cfg, record.image_id)
        if target.exists():
            continue
        image = cv2.imread(record.path, cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"cannot read image {record.path}")
        resized = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(target), resized, [cv2.IMWRITE_JPEG_QUALITY, cfg.data.cache_quality])
        written += 1
    logger.info("cache: %d new files written to %s", written, folder)
    return written


def attach_paths(df, cfg):
    """Return a copy of ``df`` whose ``path`` column points to the cache where a copy exists."""
    out = df.copy()
    if not cache_active(cfg):
        return out
    cached = [cache_file(cfg, image_id) for image_id in out["image_id"]]
    present = [c.exists() for c in cached]
    out["path"] = [str(c) if ok else raw for c, ok, raw in zip(cached, present, out["path"])]
    if not all(present):
        logger.warning(
            "%d of %d images are not in the cache %s and are read from the raw files",
            len(present) - sum(present), len(present), cache_dir(cfg),
        )
    return out


class LesionDS(Dataset):
    """Image classification dataset; an item is ``(image tensor, label)``."""

    def __init__(self, df, transform):
        """Args:
            df: DataFrame with the columns ``path`` and ``y``.
            transform: albumentations pipeline that returns a tensor.
        """
        self.paths = df["path"].tolist()
        self.labels = df["y"].astype(int).tolist()
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        image = read_image(self.paths[index])
        return self.transform(image=image)["image"], self.labels[index]


def make_train_loader(train_df, cfg):
    """Training loader with the configured sampler, augmentation and seeding."""
    transform = build_train_transform(cfg, seed=cfg.seed)
    dataset = LesionDS(attach_paths(train_df, cfg), transform)
    generator = torch.Generator().manual_seed(cfg.seed)

    sampler, shuffle = None, True
    if cfg.loss.sampler == "sqrt_frequency":
        sampler = make_sampler(train_df["y"].to_numpy(), cfg.loss.sampling_q, len(cfg.classes), generator)
        shuffle = False
    elif cfg.loss.sampler != "none":
        raise ValueError(f"unknown sampler '{cfg.loss.sampler}'")

    workers = cfg.train.num_workers
    return DataLoader(
        dataset, batch_size=cfg.train.batch_size, sampler=sampler, shuffle=shuffle,
        num_workers=workers, pin_memory=torch.cuda.is_available(),
        drop_last=len(dataset) >= cfg.train.batch_size,
        persistent_workers=workers > 0, worker_init_fn=worker_init_fn,
        generator=generator,
    )


def make_eval_loader(df, cfg):
    """Deterministic loader (no shuffling, evaluation transform) for validation, test and inference."""
    dataset = LesionDS(attach_paths(df, cfg), build_eval_transform(cfg))
    workers = cfg.train.num_workers
    return DataLoader(
        dataset, batch_size=cfg.eval.batch_size, shuffle=False, num_workers=workers,
        pin_memory=torch.cuda.is_available(), persistent_workers=workers > 0,
    )


def make_loaders(train_df, valid_df, cfg):
    """Training and validation loaders of one fold."""
    return make_train_loader(train_df, cfg), make_eval_loader(valid_df, cfg)
