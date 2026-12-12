"""Logging setup and the experiment tracking table."""

import logging
import sys
import time
from pathlib import Path

import pandas as pd

from utils.helpers import ensure_dir, sha256_file

_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
_CONSOLE_FLAG = "_ham_console"
_FILE_FLAG = "_ham_file"


def _has_console(root):
    return any(getattr(handler, _CONSOLE_FLAG, False) for handler in root.handlers)


def setup_logging(log_file=None, level=logging.INFO):
    """Configure the root logger; safe to call repeatedly.

    Args:
        log_file: optional path for a file handler; one from an earlier call is replaced.
    """
    root = logging.getLogger()
    root.setLevel(level)
    formatter = logging.Formatter(_FORMAT)

    if not _has_console(root):
        console = logging.StreamHandler(sys.stdout)
        console.setFormatter(formatter)
        setattr(console, _CONSOLE_FLAG, True)
        root.addHandler(console)

    if log_file is not None:
        for handler in list(root.handlers):
            if getattr(handler, _FILE_FLAG, False):
                root.removeHandler(handler)
                handler.close()
        ensure_dir(Path(log_file).parent)
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        setattr(file_handler, _FILE_FLAG, True)
        root.addHandler(file_handler)

    # PIL, matplotlib and numba are noisy at INFO level
    for noisy in ("PIL", "matplotlib", "numba"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    return root


def get_logger(name):
    """Named logger; installs the console handler the first time any module asks."""
    if not _has_console(logging.getLogger()):
        setup_logging()
    return logging.getLogger(name)


def environment_info():
    """Time and library versions recorded with every tracked run."""
    info = {"time": time.strftime("%F %T")}
    try:
        import torch
        info["torch"] = torch.__version__
        info["cuda"] = torch.version.cuda
    except ImportError:
        info["torch"] = "missing"
    try:
        import timm
        info["timm"] = timm.__version__
    except ImportError:
        info["timm"] = "missing"
    return info


def log_run(row, path, split_file=None):
    """Append one run to the tracking CSV, which may gain columns over time.

    Args:
        row: dict with the hyper-parameters, metrics and checkpoint of one run.
        path: CSV file, normally ``logs/runs.csv``.
        split_file: optional ``test_ids.csv``; the first 12 characters of its SHA-256 are stored as ``split_sha``.

    Returns:
        The dict that was written.
    """
    full = dict(row)
    full.update(environment_info())
    if split_file is not None and Path(split_file).exists():
        full["split_sha"] = sha256_file(split_file, length=12)

    path = Path(path)
    ensure_dir(path.parent)
    new = pd.DataFrame([full])
    if path.exists() and path.stat().st_size > 0:
        new = pd.concat([pd.read_csv(path), new], ignore_index=True, sort=False)
    new.to_csv(path, index=False)
    return full
