"""Group-wise splitting into a frozen test set and development folds, saved read-only."""

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.config import resolve_path
from utils.helpers import ensure_dir, make_read_only, make_writable, sha256_file
from utils.logger import get_logger

logger = get_logger(__name__)


class UnionFind:
    """Minimal disjoint-set structure used to merge duplicate groups."""

    def __init__(self, items):
        self.parent = {item: item for item in items}

    def find(self, item):
        """Root of the set that contains ``item`` (with path compression)."""
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, a, b):
        """Merge the sets of ``a`` and ``b``."""
        root_a, root_b = self.find(a), self.find(b)
        if root_a != root_b:
            self.parent[root_b] = root_a


def build_groups(meta, near_pairs):
    """Assign an integer group id to every image (same lesion or near duplicate share one).

    Args:
        meta: DataFrame with image_id and lesion_id.
        near_pairs: DataFrame with image_id_a and image_id_b (may be empty).

    Returns:
        numpy array of group ids aligned with ``meta``.
    """
    sets = UnionFind(meta["image_id"].tolist())
    for _, members in meta.groupby("lesion_id"):
        ids = members["image_id"].tolist()
        for other in ids[1:]:
            sets.union(ids[0], other)
    for a, b in zip(near_pairs["image_id_a"], near_pairs["image_id_b"]):
        sets.union(a, b)

    roots = meta["image_id"].map(sets.find)
    return roots.map({root: i for i, root in enumerate(roots.unique())}).to_numpy()


def drop_conflicting_groups(meta):
    """Remove every group whose images do not share one diagnosis.

    Returns:
        (clean_meta, n_dropped_images)
    """
    n_labels = meta.groupby("group")["dx"].transform("nunique")
    clean = meta[n_labels == 1].reset_index(drop=True)
    return clean, len(meta) - len(clean)


def check_splits(dev, test, cv_folds, min_per_class_val, n_classes):
    """Leakage and sanity assertions.

    Raises:
        AssertionError: on any group overlap or a too-small validation class.
    """
    assert set(dev["group"]).isdisjoint(set(test["group"])), "GROUP LEAK between dev and test"
    assert set(dev["image_id"]).isdisjoint(set(test["image_id"])), "IMAGE LEAK between dev and test"
    for fold in range(cv_folds):
        train, valid = dev[dev["fold"] != fold], dev[dev["fold"] == fold]
        assert len(valid) > 0, f"fold {fold} is empty"
        assert set(train["group"]).isdisjoint(set(valid["group"])), f"GROUP LEAK in fold {fold}"
        counts = valid["y"].value_counts().reindex(range(n_classes)).fillna(0)
        assert counts.min() >= min_per_class_val, (
            f"fold {fold}: a class has only {int(counts.min())} validation images"
        )


def make_splits(meta, near_pairs, cfg):
    """Create the frozen test set and the development folds.

    Returns:
        (dev, test) DataFrames; dev has a ``fold`` column, both have ``group``.
    """
    meta = meta.copy()
    meta["group"] = build_groups(meta, near_pairs)
    sizes = meta["group"].value_counts()
    if sizes.iloc[0] > max(10, 0.02 * len(meta)):
        logger.warning(
            "largest group has %d of %d images; the near-duplicate threshold "
            "(data.phash_hamming_max=%s) is probably too loose, inspect near_pairs.csv",
            sizes.iloc[0], len(meta), cfg.data.phash_hamming_max,
        )
    meta, n_dropped = drop_conflicting_groups(meta)
    if n_dropped > 0.01 * (len(meta) + n_dropped):
        logger.warning("dropped %d images from groups with conflicting diagnoses", n_dropped)
    else:
        logger.info("dropped %d images from groups with conflicting diagnoses", n_dropped)

    outer = StratifiedGroupKFold(
        n_splits=cfg.data.test_folds, shuffle=True, random_state=cfg.data.split_seeds.test
    )
    dev_idx, test_idx = next(iter(outer.split(meta, meta["y"], meta["group"])))
    dev = meta.iloc[dev_idx].reset_index(drop=True)
    test = meta.iloc[test_idx].reset_index(drop=True)

    inner = StratifiedGroupKFold(
        n_splits=cfg.data.cv_folds, shuffle=True, random_state=cfg.data.split_seeds.cv
    )
    dev["fold"] = -1
    for fold, (_, valid_idx) in enumerate(inner.split(dev, dev["y"], dev["group"])):
        dev.loc[valid_idx, "fold"] = fold
    test["fold"] = -1

    check_splits(dev, test, cfg.data.cv_folds, cfg.data.min_per_class_val, len(cfg.classes))
    logger.info("class counts per fold:\n%s", dev.groupby(["fold", "dx"]).size().unstack(fill_value=0))
    logger.info("development images: %d, test images: %d", len(dev), len(test))
    return dev, test


def save_splits(dev, test, cfg):
    """Write the frozen split files and make them read-only.

    Returns:
        SHA-256 of ``test_ids.csv``.
    """
    splits_dir = ensure_dir(resolve_path(cfg, cfg.paths.splits_dir))
    paths = {name: splits_dir / name for name in ("test_ids.csv", "folds.csv", "groups.csv")}
    for path in paths.values():
        make_writable(path)

    test[["image_id"]].to_csv(paths["test_ids.csv"], index=False)
    dev[["image_id", "fold"]].to_csv(paths["folds.csv"], index=False)
    pd.concat([dev, test])[["image_id", "group"]].to_csv(paths["groups.csv"], index=False)
    for path in paths.values():
        make_read_only(path)

    digest = test_ids_sha256(cfg)
    logger.info("frozen test ids sha256 = %s", digest)
    return digest


def test_ids_sha256(cfg):
    """SHA-256 of the frozen ``test_ids.csv``; identifies the test set of a run."""
    return sha256_file(resolve_path(cfg, cfg.paths.splits_dir) / "test_ids.csv")


def splits_exist(cfg):
    """True when the three frozen split files are present."""
    splits_dir = resolve_path(cfg, cfg.paths.splits_dir)
    return all((splits_dir / n).exists() for n in ("test_ids.csv", "folds.csv", "groups.csv"))


def load_splits(cfg, meta):
    """Rebuild (dev, test) from the frozen files; images in no split file are excluded.

    Returns:
        (dev, test) DataFrames with columns of ``meta`` plus group and fold.
    """
    splits_dir = resolve_path(cfg, cfg.paths.splits_dir)
    folds = pd.read_csv(splits_dir / "folds.csv")
    groups = pd.read_csv(splits_dir / "groups.csv")
    test_ids = pd.read_csv(splits_dir / "test_ids.csv")["image_id"]

    dev = meta.merge(folds, on="image_id", how="inner").merge(groups, on="image_id", how="left")
    test = meta[meta["image_id"].isin(test_ids)].merge(groups, on="image_id", how="left")
    test["fold"] = -1
    return dev.reset_index(drop=True), test.reset_index(drop=True)
