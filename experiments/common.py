"""Helpers shared by the experiment pipelines: data preparation, fold training, pooled evaluation, tracking."""

import numpy as np
import pandas as pd

from src.config import resolve_path
from src.data.data_audit import load_metadata, run_audit
from src.data.dataset import attach_paths, build_cache
from src.data.splits import load_splits, make_splits, save_splits, splits_exist, test_ids_sha256
from src.eval.metrics import cluster_bootstrap, compute_metrics, per_class_report, softmax_np
from src.eval.plot import plot_confusion_matrix, plot_reliability
from src.train.engine import fit
from utils.helpers import save_json, sha256_file
from utils.logger import get_logger

logger = get_logger(__name__)


def prepare_data(cfg, force=False):
    """Make sure the audit report, the image cache and the frozen splits exist.

    Args:
        force: rebuild the splits even when they exist.

    Returns:
        SHA-256 of the frozen test id file.
    """
    if splits_exist(cfg) and not force:
        logger.info("frozen splits found in %s, reusing them", resolve_path(cfg, cfg.paths.splits_dir))
        build_cache(load_metadata(cfg), cfg)
        return test_ids_sha256(cfg)

    meta, near_pairs = run_audit(cfg)
    build_cache(meta, cfg)
    dev, test = make_splits(meta, near_pairs, cfg)
    save_splits(dev, test, cfg)
    return test_ids_sha256(cfg)


def load_dev_test(cfg):
    """Return (dev, test) tables whose ``path`` column points to the cache if present."""
    meta = load_metadata(cfg)
    dev, test = load_splits(cfg, meta)
    return attach_paths(dev, cfg), attach_paths(test, cfg)


def run_folds(cfg, dev, run_dirs, epoch_callback=None):
    """Train every fold listed in ``cfg.train.folds`` and return the fit results."""
    results = []
    for fold in cfg.train.folds:
        train, valid = dev[dev["fold"] != fold], dev[dev["fold"] == fold]
        results.append(fit(cfg, train, valid, fold, run_dirs, epoch_callback))
    return results


def pooled_oof(results, dev):
    """Pool the out-of-fold logits of all fit results; repeated images get the mean logits.

    Returns:
        (logits (N, K), labels (N,), image ids, group ids) in first-seen order.
    """
    ids = [i for r in results for i in r["val_ids"]]
    logits = np.concatenate([r["val_logits"] for r in results])
    labels = np.concatenate([r["val_labels"] for r in results])
    frame = pd.DataFrame(logits, index=ids)
    mean = frame.groupby(level=0, sort=False).mean()
    first_label = pd.Series(labels, index=ids).groupby(level=0, sort=False).first()
    groups = dev.set_index("image_id").loc[mean.index, "group"].to_numpy()
    return mean.to_numpy(), first_label.to_numpy(), mean.index.tolist(), groups


def evaluate_gates(cfg, metrics, per_class, fold_bal_accs):
    """Check the gates (G1, G2, G3, G5) that depend on the training output only.

    Args:
        metrics: pooled out-of-fold metrics (``compute_metrics`` output).
        per_class: DataFrame from ``per_class_report``.
        fold_bal_accs: balanced accuracy of every trained fold.

    Returns:
        List of dicts (gate, value, threshold, passed); a gate that cannot be
        evaluated is left out.
    """
    gates = cfg.gates
    rows = []

    def add(name, value, threshold, passed):
        rows.append({"gate": name, "value": float(value), "threshold": float(threshold), "passed": bool(passed)})

    add("G1 balanced accuracy", metrics["bal_acc"], gates.bal_acc, metrics["bal_acc"] >= gates.bal_acc)
    add("G2 melanoma sensitivity", metrics["mel_sens"], gates.mel_sens, metrics["mel_sens"] >= gates.mel_sens)
    add("G2 macro AUC", metrics["macro_auc"], gates.macro_auc, metrics["macro_auc"] >= gates.macro_auc)
    rare = per_class.set_index("cls").loc[list(gates.rare_classes), "sensitivity"]
    if rare.notna().all():
        add("G3 rare-class recall (min)", rare.min(), gates.rare_recall, rare.min() >= gates.rare_recall)
    if len(fold_bal_accs) > 1:
        sd = float(np.std(fold_bal_accs, ddof=1))
        add("G5 fold SD of balanced accuracy", sd, gates.fold_sd, sd <= gates.fold_sd)
    return rows


def summarize_results(cfg, results, dev, run_dirs):
    """Pooled out-of-fold metrics, bootstrap intervals, plots, gates and ``summary.json``.

    Returns:
        summary dict (also written to ``summary.json``).
    """
    logits, labels, ids, groups = pooled_oof(results, dev)
    probs = softmax_np(logits)

    pooled = compute_metrics(labels, probs, cfg)
    intervals = cluster_bootstrap(labels, probs, groups, cfg)
    table, cm = per_class_report(labels, probs, cfg)
    fold_bal = [r["best_metrics"]["bal_acc"] for r in results]

    plot_confusion_matrix(cm, cfg.classes, run_dirs["plots"] / "confusion_oof.png")
    plot_reliability(probs, labels, run_dirs["plots"] / "reliability_oof.png", cfg.eval.ece_bins)
    table.to_csv(run_dirs["logs"] / "per_class_oof.csv", index=False)
    np.savez(run_dirs["logs"] / "oof_logits.npz", logits=logits, labels=labels,
             ids=np.array(ids), groups=groups)

    gates = evaluate_gates(cfg, pooled, table, fold_bal)
    for gate in gates:
        logger.info("%s: %.4f (threshold %.4f) -> %s", gate["gate"], gate["value"], gate["threshold"],
                    "PASS" if gate["passed"] else "FAIL")

    summary = {
        "exp_name": cfg.exp_name, "config_hash": cfg.hash(), "n_oof_images": len(ids),
        "folds": [r["fold"] for r in results], "fold_bal_acc": fold_bal,
        "fold_bal_acc_mean": float(np.mean(fold_bal)),
        "fold_bal_acc_sd": float(np.std(fold_bal, ddof=1)) if len(fold_bal) > 1 else 0.0,
        "pooled": pooled, "bootstrap_95ci": intervals, "gates": gates,
    }
    save_json(summary, run_dirs["root"] / "summary.json")
    logger.info("pooled OOF balanced accuracy %.4f (95%% CI %.4f - %.4f)", pooled["bal_acc"],
                intervals["bal_acc"]["lo"], intervals["bal_acc"]["hi"])
    return summary


def tracking_row(cfg, result):
    """One row of the experiment table (``logs/runs.csv``) for a trained fold."""
    metrics = result["best_metrics"]
    aug = f"D4={cfg.aug.d4}+RRC{tuple(cfg.aug.rrc_scale)}+CJ{tuple(cfg.aug.color_jitter)}+CutMix(p{cfg.aug.cutmix.p})"
    return {
        "run_id": f"{cfg.exp_name}_f{result['fold']}_s{result['seed']}",
        "exp_name": cfg.exp_name, "config_hash": cfg.hash(),
        "architecture": cfg.model.arch, "img_hw": f"{cfg.data.img_hw[0]}x{cfg.data.img_hw[1]}",
        "batch": cfg.train.batch_size,
        "lr_backbone": cfg.optim.lr_backbone, "lr_head": cfg.optim.lr_head,
        "weight_decay": cfg.optim.weight_decay, "warmup_epochs": cfg.sched.warmup_epochs, "epochs": cfg.train.epochs,
        "label_smoothing": cfg.loss.label_smoothing,
        "sampler": f"{cfg.loss.sampler}(q={cfg.loss.sampling_q})", "augmentation": aug,
        "ema": cfg.train.ema_decay, "dropout": cfg.model.drop_rate, "drop_path": cfg.model.drop_path,
        "fold": result["fold"], "split_seed": cfg.data.split_seeds.cv, "train_seed": result["seed"],
        "val_bal_acc": metrics["bal_acc"], "val_macro_f1": metrics["macro_f1"], "val_acc": metrics["acc"],
        "val_macro_auc": metrics["macro_auc"], "val_mel_sens": metrics["mel_sens"],
        "val_ece": metrics["ece"], "val_nll": metrics["nll"],
        "train_seconds": round(result["train_seconds"], 1),
        "images_per_second": round(result["images_per_second"], 1), "peak_gb": round(result["peak_gb"], 2),
        "best_epoch": result["best_epoch"], "checkpoint": result["best_ckpt"],
        "checkpoint_sha": sha256_file(result["best_ckpt"], length=12),
    }
