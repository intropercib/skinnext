"""Final training: the winning configuration trained on every development fold."""

import sys
from pathlib import Path

import yaml

# project root first so local packages win
ROOT = Path(__file__).resolve().parent
if str(ROOT) in sys.path:
    sys.path.remove(str(ROOT))
sys.path.insert(0, str(ROOT))

from experiments.common import load_dev_test, prepare_data, run_folds, summarize_results, tracking_row  # noqa: E402
from src.config import Config, get_run_dirs, load_config, resolve_path  # noqa: E402
from utils.helpers import save_json  # noqa: E402
from utils.logger import get_logger, log_run, setup_logging  # noqa: E402

logger = get_logger(__name__)


def train_ensemble(cfg, dev, run_dirs):
    """Train all folds for all seeds and log one tracking row per model."""
    table = resolve_path(cfg, cfg.paths.logs_dir) / "runs.csv"
    test_ids = resolve_path(cfg, cfg.paths.splits_dir) / "test_ids.csv"
    results = []
    for seed in cfg.train.seeds:
        seed_cfg = Config(cfg.to_dict())
        seed_cfg.seed = seed
        for result in run_folds(seed_cfg, dev, run_dirs):
            log_run(tracking_row(seed_cfg, result), table, split_file=test_ids)
            results.append(result)
    return results


def main(exp="e9_final", overrides=None):
    """Train the final ensemble and write its description; returns the pooled out-of-fold summary."""
    cfg = load_config(exp, overrides)
    run_dirs = get_run_dirs(cfg)
    setup_logging(run_dirs["logs"] / "run.log")
    logger.info("final training %s: %s", cfg.exp_name, cfg.description)
    logger.info("model %s, input %s, lr_backbone %s, weight_decay %s, folds %s, seeds %s",
                cfg.model.arch, list(cfg.data.img_hw), cfg.optim.lr_backbone, cfg.optim.weight_decay,
                list(cfg.train.folds), list(cfg.train.seeds))
    with open(run_dirs["root"] / "config.yaml", "w") as handle:
        yaml.safe_dump(cfg.to_dict(), handle, sort_keys=False)

    split_sha = prepare_data(cfg)
    logger.info("frozen test ids sha256 %s", split_sha)
    dev, _ = load_dev_test(cfg)

    results = train_ensemble(cfg, dev, run_dirs)
    summary = summarize_results(cfg, results, dev, run_dirs)

    save_json({
        "exp_name": cfg.exp_name, "config_hash": cfg.hash(), "test_ids_sha256": split_sha,
        "checkpoints": [r["best_ckpt"] for r in results], "classes": list(cfg.classes),
    }, run_dirs["root"] / "ensemble.json")
    logger.info("trained %d models; next step: posthoc.evaluate_test.run(exp=%r)", len(results), cfg.exp_name)
    return summary


if __name__ == "__main__":
    main()
