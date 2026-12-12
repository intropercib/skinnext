"""Optuna hyper-parameter search (experiment e3_optuna) on a short proxy schedule."""

import shutil

import optuna
import yaml

from experiments.common import load_dev_test, prepare_data
from src.config import Config, deep_merge, get_run_dirs
from src.train.engine import fit
from utils.helpers import ensure_dir, save_json
from utils.logger import get_logger

logger = get_logger(__name__)


def suggest_overrides(trial, cfg):
    """Sample the hyper-parameters of one trial as a nested override dict."""
    tuning = cfg.tuning
    lr_backbone = trial.suggest_float("lr_backbone", *tuning.lr_backbone_range, log=True)
    ratio = trial.suggest_categorical("lr_ratio", list(tuning.lr_ratio_choices))
    return {
        "optim": {
            "lr_backbone": lr_backbone,
            "lr_head": lr_backbone * ratio,
            "weight_decay": trial.suggest_float("weight_decay", *tuning.weight_decay_range, log=True),
        },
        "aug": {"cutmix": {"p": trial.suggest_float("cutmix_p", *tuning.cutmix_p_range)}},
        "loss": {
            "label_smoothing": trial.suggest_float("label_smoothing", *tuning.label_smoothing_range),
            "sampling_q": trial.suggest_float("sampling_q", *tuning.sampling_q_range),
        },
    }


def trial_config(cfg, overrides, trial_number):
    """Config of one trial: proxy epochs, single fold, its own run directory."""
    merged = deep_merge(cfg.to_dict(), overrides)
    trial_cfg = Config(merged)
    trial_cfg.train.epochs = cfg.tuning.proxy_epochs
    trial_cfg.train.folds = [cfg.tuning.fold]
    trial_cfg.exp_name = f"{cfg.exp_name}/trial_{trial_number:03d}"
    return trial_cfg


def make_objective(cfg, dev):
    """Return the Optuna objective: best validation balanced accuracy of a trial."""
    fold = cfg.tuning.fold

    def objective(trial):
        overrides = suggest_overrides(trial, cfg)
        trial_cfg = trial_config(cfg, overrides, trial.number)
        run_dirs = get_run_dirs(trial_cfg)

        def report(epoch, balanced_accuracy):
            trial.report(balanced_accuracy, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

        train, valid = dev[dev["fold"] != fold], dev[dev["fold"] == fold]
        try:
            result = fit(trial_cfg, train, valid, fold, run_dirs, epoch_callback=report)
        finally:
            # only the score of a trial matters; its weights would fill the disk
            shutil.rmtree(run_dirs["checkpoints"], ignore_errors=True)
        return float(result["best_metrics"]["bal_acc"])

    return objective


def top_overrides(study, cfg, k=3):
    """Override blocks (ready for exp.yaml) of the ``k`` best finished trials."""
    finished = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    finished.sort(key=lambda t: t.value, reverse=True)
    blocks = {}
    for rank, trial in enumerate(finished[:k], start=1):
        params = trial.params
        blocks[f"e3_top{rank}"] = {
            "description": f"Optuna rank {rank}, proxy balanced accuracy {trial.value:.4f}",
            "pipeline": "cv",
            "overrides": {
                "train": {"folds": list(cfg.train.folds)},
                "model": {"arch": cfg.model.arch},
                "data": {"img_hw": list(cfg.data.img_hw)},
                "optim": {
                    "lr_backbone": params["lr_backbone"],
                    "lr_head": params["lr_backbone"] * params["lr_ratio"],
                    "weight_decay": params["weight_decay"],
                },
                "aug": {"cutmix": {"p": params["cutmix_p"]}},
                "loss": {"label_smoothing": params["label_smoothing"], "sampling_q": params["sampling_q"]},
            },
        }
    return blocks


def baseline_params(cfg):
    """Parameters of the current configuration, in the names of ``suggest_overrides``."""
    return {
        "lr_backbone": cfg.optim.lr_backbone,
        "lr_ratio": round(cfg.optim.lr_head / cfg.optim.lr_backbone),
        "weight_decay": cfg.optim.weight_decay,
        "cutmix_p": cfg.aug.cutmix.p,
        "label_smoothing": cfg.loss.label_smoothing,
        "sampling_q": cfg.loss.sampling_q,
    }


def run_study(cfg):
    """Run the Optuna study of experiment E3.

    Returns:
        dict with the best value and parameters, trial counts and the path of
        the file that holds the top-3 override blocks.
    """
    run_dirs = get_run_dirs(cfg)
    prepare_data(cfg)
    dev, _ = load_dev_test(cfg)

    sampler = optuna.samplers.TPESampler(seed=cfg.tuning.sampler_seed)
    pruner = optuna.pruners.MedianPruner(
        n_startup_trials=cfg.tuning.pruner.n_startup_trials, n_warmup_steps=cfg.tuning.pruner.n_warmup_steps,
    )
    study = optuna.create_study(direction="maximize", sampler=sampler, pruner=pruner)
    study.enqueue_trial(baseline_params(cfg))
    study.optimize(make_objective(cfg, dev), n_trials=cfg.tuning.trials)

    trials = study.trials_dataframe()
    trials.to_csv(run_dirs["logs"] / "trials.csv", index=False)
    blocks = top_overrides(study, cfg)
    top_path = ensure_dir(run_dirs["root"]) / "top_overrides.yaml"
    with open(top_path, "w") as handle:
        yaml.safe_dump(blocks, handle, sort_keys=False)

    states = [t.state for t in study.trials]
    summary = {
        "best_value": study.best_value, "best_params": study.best_params,
        "n_complete": states.count(optuna.trial.TrialState.COMPLETE),
        "n_pruned": states.count(optuna.trial.TrialState.PRUNED),
        "top_overrides_file": str(top_path),
    }
    save_json(summary, run_dirs["root"] / "summary.json")
    logger.info("best proxy balanced accuracy %.4f with %s", study.best_value, study.best_params)
    logger.info("paste %s into exp.yaml and re-run the best configurations at full length", top_path)
    return summary