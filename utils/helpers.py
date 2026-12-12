"""Small helpers shared by the whole project: folders, hashes, JSON, file permissions, meters."""

import hashlib
import json
import os
import stat
import time
from pathlib import Path


def ensure_dir(path):
    """Create a directory (and its parents) if needed and return it as a Path."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _file_digest(path, algorithm):
    """Hex digest of a file, read in 1 MB blocks."""
    digest = hashlib.new(algorithm)
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_file(path, length=None):
    """SHA-256 of a file; ``length`` keeps only that many leading hex characters."""
    digest = _file_digest(path, "sha256")
    return digest[:length] if length else digest


def sha1_file(path):
    """SHA-1 of a file (used to spot byte-identical images)."""
    return _file_digest(path, "sha1")


def save_json(obj, path):
    """Write an object to a JSON file; numpy arrays and scalars become plain Python."""

    def _default(value):
        if hasattr(value, "tolist"):
            return value.tolist()
        if hasattr(value, "item"):
            return value.item()
        return str(value)

    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "w") as handle:
        json.dump(obj, handle, indent=2, default=_default)
    return path


def make_read_only(path):
    """Remove every write permission from a file (used for the frozen splits)."""
    os.chmod(path, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)


def make_writable(path):
    """Give the owner write permission again; needed before a frozen file is replaced."""
    if Path(path).exists():
        os.chmod(path, stat.S_IRUSR | stat.S_IWUSR | stat.S_IRGRP | stat.S_IROTH)


class AverageMeter:
    """Running mean of a scalar, weighted by the number of samples."""

    def __init__(self):
        self.total = 0.0
        self.count = 0

    def update(self, value, n=1):
        """Add a value that was averaged over ``n`` samples."""
        self.total += float(value) * n
        self.count += n

    @property
    def mean(self):
        """Current mean (0.0 when empty)."""
        return self.total / self.count if self.count else 0.0


class Timer:
    """Wall-clock timer used as a context manager; ``elapsed`` holds the seconds."""

    def __init__(self):
        self.start = None
        self.elapsed = 0.0

    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.elapsed = time.perf_counter() - self.start
        return False
