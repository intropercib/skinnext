"""Operating-point sweep over logit adjustment tau and melanoma offset on out-of-fold logits."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

# project root first so local packages win
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) in sys.path:
    sys.path.remove(str(ROOT))
sys.path.insert(0, str(ROOT))

from src.config import get_run_dirs, load_config  # noqa: E402
from posthoc.calibration import apply_logit_adjustment, class_prior, fit_temperature  # noqa: E402
from src.eval.metrics import (  # noqa: E402
    confusion_matrix_np, count_metrics, expected_calibration_error, paired_cluster_bootstrap, softmax_np,
)
from src.eval.plot import plot_lines  # noqa: E402
from utils.helpers import save_json  # noqa: E402
from utils.logger import get_logger, setup_logging  # noqa: E402

logger = get_logger(__name__)


def load_oof(cfg):
    """Out-of-fold logits, labels and lesion groups saved by an experiment.

    Raises:
        FileNotFoundError: when ``oof_logits.npz`` is missing.
    """
    path = get_run_dirs(cfg, create=False)["logs"] / "oof_logits.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run the cross-validation experiment first")
    with np.load(path) as data:
        return data["logits"].astype(np.float64), data["labels"].astype(int), data["groups"]


def adjust_logits(logits, prior, tau, mel_offset, mel_index):
    """Logit adjustment by ``tau`` followed by a bias on the melanoma logit."""
    adjusted = apply_logit_adjustment(logits, prior, tau)
    adjusted[:, mel_index] += mel_offset
    return adjusted


def evaluate_point(logits, labels, prior, tau, mel_offset, cfg):
    """Metrics of one (tau, mel_offset) pair, as a flat dict (one table row)."""
    n_classes = len(cfg.classes)
    mel_index = list(cfg.classes).index(cfg.melanoma_class)
    adjusted = adjust_logits(logits, prior, tau, mel_offset, mel_index)

    cm = confusion_matrix_np(labels, adjusted.argmax(axis=1), n_classes)
    metrics = count_metrics(cm, mel_index)
    recall = np.diag(cm) / np.maximum(cm.sum(axis=1), 1)
    temperature = fit_temperature(adjusted, labels, cfg)
    ece = expected_calibration_error(softmax_np(adjusted, temperature), labels, cfg.eval.ece_bins)

    row = {"tau": round(float(tau), 4), "mel_offset": round(float(mel_offset), 4),
           "bal_acc": metrics["bal_acc"], "acc": metrics["acc"], "macro_f1": metrics["macro_f1"],
           "mel_sens": metrics["mel_sens"],
           "mel_precision": float(cm[mel_index, mel_index] / max(cm[:, mel_index].sum(), 1)),
           "temperature": temperature, "ece": ece}
    for name, value in zip(cfg.classes, recall):
        row[f"recall_{name}"] = float(value)
    return row


def sweep(logits, labels, cfg):
    """Table over the full (tau, mel_offset) grid of the configuration."""
    prior = class_prior(np.bincount(labels, minlength=len(cfg.classes)))
    taus = np.linspace(*cfg.posthoc.tau_grid[:2], int(cfg.posthoc.tau_grid[2]))
    offsets = np.linspace(*cfg.posthoc.mel_offset_grid[:2], int(cfg.posthoc.mel_offset_grid[2]))
    rows = [evaluate_point(logits, labels, prior, tau, offset, cfg) for tau in taus for offset in offsets]
    return pd.DataFrame(rows)


def tau_table(logits, labels, cfg, taus):
    """One row per tau (no melanoma offset), with the weakest rare-class recall added."""
    prior = class_prior(np.bincount(labels, minlength=len(cfg.classes)))
    table = pd.DataFrame([evaluate_point(logits, labels, prior, tau, 0.0, cfg) for tau in taus])
    table["rare_recall"] = table[[f"recall_{name}" for name in cfg.gates.rare_classes]].min(axis=1)
    return table


def choose_operating_point(table, cfg):
    """Best-balanced-accuracy row that meets the most gates.

    Returns:
        (row as dict, status), status being ``"gates_met"``, ``"rare_gate_not_met"``
        or ``"mel_gate_not_met"``.
    """
    valid = table[table["ece"] <= cfg.gates.ece_after_scaling]
    if valid.empty:
        valid = table
    rare = valid[[f"recall_{name}" for name in cfg.gates.rare_classes]].min(axis=1)
    mel_ok = valid["mel_sens"] >= cfg.gates.mel_sens
    rare_ok = rare >= cfg.gates.rare_recall
    if (mel_ok & rare_ok).any():
        pool, status = valid[mel_ok & rare_ok], "gates_met"
    elif mel_ok.any():
        pool, status = valid[mel_ok], "rare_gate_not_met"
    else:
        pool, status = valid, "mel_gate_not_met"
    ordered = pool.sort_values(["bal_acc", "tau", "mel_offset"], ascending=[False, True, True])
    return ordered.iloc[0].to_dict(), status


def paired_gain(logits, labels, groups, row, prior, cfg):
    """Paired lesion-cluster bootstrap of the chosen point against no correction."""
    mel_index = list(cfg.classes).index(cfg.melanoma_class)
    chosen = softmax_np(adjust_logits(logits, prior, row["tau"], row["mel_offset"], mel_index))
    plain = softmax_np(logits)
    return {metric: paired_cluster_bootstrap(labels, chosen, plain, groups, cfg, metric=metric)
            for metric in ("bal_acc", "mel_sens")}


def _plot(table, tau_only, cfg, run_dirs):
    """Plot metrics against tau and against the melanoma offset."""
    nv = "recall_nv"
    gates = {"melanoma gate": cfg.gates.mel_sens}
    base = table[table["mel_offset"] == 0.0]
    plot_lines(base["tau"], {"balanced accuracy": base["bal_acc"], "melanoma sensitivity": base["mel_sens"],
                             "nv recall": base[nv]},
               run_dirs["plots"] / "tau_sweep.png", "tau (logit adjustment)",
               "Logit adjustment sweep (out-of-fold)", gates)
    fixed = table[table["tau"] == tau_only["tau"]]
    plot_lines(fixed["mel_offset"], {"balanced accuracy": fixed["bal_acc"],
                                     "melanoma sensitivity": fixed["mel_sens"], "nv recall": fixed[nv]},
               run_dirs["plots"] / "mel_offset_sweep.png", "melanoma logit offset",
               f"Melanoma offset sweep at tau = {tau_only['tau']}", gates)


def run(exp="e1_baseline", overrides=None):
    """Sweep the post-hoc corrections of experiment ``exp`` and save the results.

    Returns:
        dict with the baseline, tau-only and tau + offset rows, their statuses and the paired gain.
    """
    cfg = load_config(exp, overrides)
    run_dirs = get_run_dirs(cfg, create=False)
    logits, labels, groups = load_oof(cfg)
    setup_logging(run_dirs["logs"] / "posthoc.log")
    logger.info("post-hoc sweep for %s on %d out-of-fold images", exp, len(labels))

    table = sweep(logits, labels, cfg)
    table.to_csv(run_dirs["logs"] / "tau_sweep.csv", index=False)

    baseline = table[(table["tau"] == 0.0) & (table["mel_offset"] == 0.0)].iloc[0].to_dict()
    tau_only, tau_status = choose_operating_point(table[table["mel_offset"] == 0.0], cfg)
    both, both_status = choose_operating_point(table, cfg)
    prior = class_prior(np.bincount(labels, minlength=len(cfg.classes)))
    gain = paired_gain(logits, labels, groups, both, prior, cfg)

    for name, row, status in (("no correction", baseline, "-"), ("tau only", tau_only, tau_status),
                              ("tau + melanoma offset", both, both_status)):
        logger.info("%-22s tau %.2f offset %.2f | bal_acc %.4f mel_sens %.4f mel_precision %.4f ece %.4f | %s",
                    name, row["tau"], row["mel_offset"], row["bal_acc"], row["mel_sens"],
                    row["mel_precision"], row["ece"], status)
    for metric, result in gain.items():
        logger.info("paired change in %s: %+.4f (95%% CI %+.4f to %+.4f)",
                    metric, result["diff"], result["lo"], result["hi"])

    _plot(table, tau_only, cfg, run_dirs)
    result = {"baseline": baseline, "tau_only": tau_only, "tau_only_status": tau_status,
              "tau_and_offset": both, "tau_and_offset_status": both_status, "paired_gain": gain}
    save_json(result, run_dirs["logs"] / "posthoc_choice.json")
    return result


if __name__ == "__main__":
    run(exp="e1_baseline")