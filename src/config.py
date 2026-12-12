"""Configuration loading (base.yaml plus exp.yaml overrides) and run directories."""

import copy
import hashlib
import json
from pathlib import Path

import yaml

from utils.helpers import ensure_dir

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BASE_CONFIG = PROJECT_ROOT / "configs" / "base.yaml"
EXP_CONFIG = PROJECT_ROOT / "configs" / "exp.yaml"


class Config:
    """Nested dictionary with attribute access."""

    def __init__(self, data):
        object.__setattr__(self, "_data", data)

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        try:
            value = self._data[name]
        except KeyError:
            raise AttributeError(f"config has no parameter '{name}'") from None
        return Config(value) if isinstance(value, dict) else value

    def __setattr__(self, name, value):
        self._data[name] = value

    def __getitem__(self, name):
        return getattr(self, name)

    def to_dict(self):
        """Return a deep copy as a plain dictionary."""
        return copy.deepcopy(self._data)

    def hash(self, length=8):
        """Short fingerprint of the configuration, stored with every run."""
        text = json.dumps(self._data, sort_keys=True, default=str)
        return hashlib.md5(text.encode()).hexdigest()[:length]

    def __repr__(self):
        return f"Config({self._data})"


def deep_merge(base, override):
    """Merge ``override`` into a deep copy of ``base``.

    Raises:
        KeyError: if ``override`` holds a key missing from ``base``.
    """
    return _merge(base, override, "")


def _merge(base, override, path):
    merged = copy.deepcopy(base)
    for key, value in (override or {}).items():
        where = f"{path}.{key}" if path else key
        if key not in merged:
            raise KeyError(f"override '{where}' does not exist in base.yaml")
        if isinstance(value, dict) and isinstance(merged[key], dict):
            merged[key] = _merge(merged[key], value, where)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _read_yaml(path):
    with open(path) as handle:
        return yaml.safe_load(handle)


def load_experiment(exp):
    """Return the block of exp.yaml called ``exp`` (description, pipeline, overrides)."""
    entries = _read_yaml(EXP_CONFIG)
    if exp not in entries:
        raise KeyError(f"unknown experiment '{exp}'; available: {sorted(entries)}")
    return entries[exp]


def load_config(exp=None, overrides=None):
    """Build the config from base.yaml, the exp.yaml block and ``overrides`` (last wins)."""
    data = _read_yaml(BASE_CONFIG)
    entry = {"description": "base configuration", "pipeline": "cv", "overrides": {}}
    if exp is not None:
        entry = load_experiment(exp)
        data = deep_merge(data, entry.get("overrides"))
    data = deep_merge(data, overrides)

    if data["paths"]["root"] is None:
        data["paths"]["root"] = str(PROJECT_ROOT)
    data["exp_name"] = exp or "base"
    data["pipeline"] = entry.get("pipeline", "cv")
    data["description"] = entry.get("description", "")
    return Config(data)


def resolve_path(cfg, relative):
    """Resolve a configured path against ``paths.root`` (absolute paths pass through)."""
    path = Path(relative)
    return path if path.is_absolute() else Path(cfg.paths.root) / path


def get_run_dirs(cfg, create=True):
    """Return the run directories (root, logs, plots, checkpoints) of the current experiment."""
    base = resolve_path(cfg, cfg.paths.runs_dir) / cfg.exp_name
    dirs = {
        "root": base,
        "logs": base / "logs",
        "plots": base / "plots",
        "checkpoints": base / "checkpoints",
    }
    if create:
        for path in dirs.values():
            ensure_dir(path)
    return dirs


def class_to_index(cfg):
    """Mapping class name -> label index, in the order of ``classes`` in base.yaml."""
    return {name: i for i, name in enumerate(cfg.classes)}
