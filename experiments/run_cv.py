"""Entry point for every experiment: ``run(exp="e1_baseline")``."""

import sys
from pathlib import Path

import yaml

# project root first so local packages win
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) in sys.path:
    sys.path.remove(str(ROOT))
sys.path.insert(0, str(ROOT))

from experiments.common import (  # noqa: E402
    load_dev_test, prepare_data, run_folds, summarize_results, tracking_row,
)
from experiments.smoke import run_smoke  # noqa: E402
from src.config import get_run_dirs, load_config, resolve_path  # noqa: E402
from utils.logger import get_logger, log_run, setup_logging  # noqa: E402

logger = get_logger(__name__)


def run_cross_validation(cfg):
    """Train the configured folds, evaluate them pooled and append one row per fold to ``logs/runs.csv``.

    Returns:
        The summary dict of ``summarize_results``.
    """
    run_dirs = get_run_dirs(cfg)
    prepare_data(cfg)
    dev, _ = load_dev_test(cfg)

    results = run_folds(cfg, dev, run_dirs)
    summary = summarize_results(cfg, results, dev, run_dirs)

    table = resolve_path(cfg, cfg.paths.logs_dir) / "runs.csv"
    test_ids = resolve_path(cfg, cfg.paths.splits_dir) / "test_ids.csv"
    for result in results:
        log_run(tracking_row(cfg, result), table, split_file=test_ids)
    return summary


def run(exp="e0_smoke", overrides=None):
    """Run one experiment of ``configs/exp.yaml``.

    Args:
        exp: experiment name, for example ``"e1_baseline"``.
        overrides: optional nested dict applied after the experiment block.

    Returns:
        The smoke report, the Optuna summary or the cross-validation summary.
    """
    cfg = load_config(exp, overrides)
    run_dirs = get_run_dirs(cfg)
    setup_logging(run_dirs["logs"] / "run.log")
    logger.info("experiment %s (%s): %s", cfg.exp_name, cfg.pipeline, cfg.description)
    with open(run_dirs["root"] / "config.yaml", "w") as handle:
        yaml.safe_dump(cfg.to_dict(), handle, sort_keys=False)

    if cfg.pipeline == "smoke":
        return run_smoke(cfg)
    if cfg.pipeline == "optuna":
        from experiments.tune_optuna import run_study
        return run_study(cfg)
    if cfg.pipeline == "cv":
        return run_cross_validation(cfg)
    raise ValueError(f"unknown pipeline '{cfg.pipeline}'")


if __name__ == "__main__":
    run(exp="e0_smoke")
