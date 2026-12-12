"""Data audit: match metadata to images, check integrity, find exact and near duplicates."""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from src.config import class_to_index, resolve_path
from utils.helpers import ensure_dir, save_json, sha1_file
from utils.logger import get_logger

logger = get_logger(__name__)


def index_images(root):
    """Map image_id -> file path for every ``*.jpg`` below ``root``.

    Raises:
        AssertionError: when two files share the same name.
    """
    paths = {}
    for path in sorted(Path(root).rglob("*.jpg")):
        assert path.stem not in paths, f"duplicate file stem {path.stem}"
        paths[path.stem] = str(path)
    return paths


def find_metadata_csv(cfg):
    """Path of the metadata csv: the configured file, else any ``*metadata*.csv`` under raw_dir.

    Raises:
        FileNotFoundError: when no candidate exists.
    """
    configured = resolve_path(cfg, cfg.paths.metadata_csv)
    if configured.exists():
        return configured
    candidates = sorted(resolve_path(cfg, cfg.paths.raw_dir).rglob("*metadata*.csv"))
    if not candidates:
        raise FileNotFoundError(f"metadata csv not found at {configured} or below {cfg.paths.raw_dir}")
    logger.warning("configured metadata csv missing, using %s", candidates[0])
    return candidates[0]


def load_metadata(cfg):
    """Read the metadata csv and add the raw image ``path`` and the integer label ``y``.

    Rows without an image are dropped while they stay below ``data.max_missing_fraction``.

    Raises:
        AssertionError: on too many rows without an image, image files without
            a metadata row, or an unknown diagnosis.
    """
    raw_dir = resolve_path(cfg, cfg.paths.raw_dir)
    meta = pd.read_csv(find_metadata_csv(cfg))
    assert meta["image_id"].is_unique, "duplicate image_id in metadata"
    paths = index_images(raw_dir)
    meta["path"] = meta["image_id"].map(paths)

    missing = meta.loc[meta["path"].isna(), "image_id"].tolist()
    if missing:
        assert len(missing) <= cfg.data.max_missing_fraction * len(meta), (
            f"{len(missing)} of {len(meta)} metadata rows have no image file"
        )
        logger.warning("dropping %d metadata rows without image files: %s", len(missing), missing[:10])
        meta = meta[meta["path"].notna()].reset_index(drop=True)
    assert len(paths) == len(meta), f"{len(paths)} image files but {len(meta)} usable metadata rows"

    meta["y"] = meta["dx"].map(class_to_index(cfg))
    assert meta["y"].notna().all(), "metadata contains an unknown diagnosis"
    meta["y"] = meta["y"].astype(int)
    logger.info("matched %d images to metadata (%d lesions)", len(meta), meta["lesion_id"].nunique())
    return meta


def perceptual_hash(image_rgb):
    """64-bit perceptual hash (pHash) of an RGB uint8 image, as a Python int."""
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    low = cv2.dct(small)[:8, :8].flatten()
    threshold = np.median(low[1:])
    value = 0
    for bit in (low > threshold):
        value = (value << 1) | int(bit)
    return value


def find_near_pairs(image_ids, hashes, hamming_max):
    """All image pairs whose hashes differ in at most ``hamming_max`` bits.

    Returns:
        DataFrame with the columns image_id_a, image_id_b and distance.
    """
    values = np.array([int(h) for h in hashes], dtype=np.uint64)
    rows = []
    for i in range(len(values) - 1):
        distance = np.bitwise_count(values[i + 1:] ^ values[i])
        for offset in np.nonzero(distance <= hamming_max)[0]:
            j = i + 1 + int(offset)
            rows.append((image_ids[i], image_ids[j], int(distance[offset])))
    return pd.DataFrame(rows, columns=["image_id_a", "image_id_b", "distance"])


def audit_images(meta):
    """Open every image and collect size, mode, SHA-1 and pHash.

    Returns:
        DataFrame with image_id, width, height, mode, sha1 and phash (as a string).

    Raises:
        AssertionError: when an image is not RGB.
    """
    rows = []
    for record in meta.itertuples():
        with Image.open(record.path) as handle:
            handle.load()
            image = np.asarray(handle.convert("RGB"))
            mode, width, height = handle.mode, handle.width, handle.height
        rows.append(dict(
            image_id=record.image_id, width=width, height=height, mode=mode,
            sha1=sha1_file(record.path), phash=str(perceptual_hash(image)),
        ))
    table = pd.DataFrame(rows)
    assert (table["mode"] == "RGB").all(), "found images that are not RGB"
    return table


def build_report(meta, table, near_pairs, cfg):
    """Summarise the audit as a JSON-serialisable dictionary."""
    expected_w, expected_h = cfg.data.expected_wh
    off_size = table[(table["width"] != expected_w) | (table["height"] != expected_h)]
    exact = table[table.duplicated("sha1", keep=False)]
    conflicts = meta.groupby("lesion_id")["dx"].nunique().gt(1).sum()
    sizes = table.groupby(["width", "height"]).size()
    return {
        "n_images": int(len(table)),
        "n_lesions": int(meta["lesion_id"].nunique()),
        "size_counts": {f"{w}x{h}": int(n) for (w, h), n in sizes.items()},
        "n_off_size_images": int(len(off_size)),
        "off_size_examples": off_size["image_id"].head(10).tolist(),
        "n_exact_duplicate_images": int(len(exact)),
        "n_near_pairs": int(len(near_pairs)),
        "lesions_with_conflicting_dx": int(conflicts),
        "dx_type_counts": meta["dx_type"].value_counts().to_dict(),
        "class_counts": meta["dx"].value_counts().to_dict(),
        "missing_age": int(meta["age"].isna().sum()) if "age" in meta else 0,
    }


def run_audit(cfg):
    """Run the audit and write audit_report.json, audit_images.csv and near_pairs.csv.

    Returns:
        (meta, near_pairs)
    """
    splits_dir = ensure_dir(resolve_path(cfg, cfg.paths.splits_dir))
    meta = load_metadata(cfg)
    table = audit_images(meta)
    near_pairs = find_near_pairs(
        table["image_id"].tolist(), table["phash"].tolist(), cfg.data.phash_hamming_max
    )
    report = build_report(meta, table, near_pairs, cfg)

    table.to_csv(splits_dir / "audit_images.csv", index=False)
    near_pairs.to_csv(splits_dir / "near_pairs.csv", index=False)
    save_json(report, splits_dir / "audit_report.json")
    logger.info(
        "audit: %d images, %d lesions, %d off-size, %d exact duplicates, %d near pairs, %d label conflicts",
        report["n_images"], report["n_lesions"], report["n_off_size_images"],
        report["n_exact_duplicate_images"], report["n_near_pairs"],
        report["lesions_with_conflicting_dx"],
    )
    return meta, near_pairs
