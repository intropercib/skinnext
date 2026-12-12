"""Evaluation metrics, calibration measures and lesion-cluster bootstrap intervals."""

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

COUNT_METRICS = ("acc", "bal_acc", "macro_f1", "mel_sens")


def softmax_np(logits, temperature=1.0):
    """Row-wise softmax of ``logits / temperature`` (float64)."""
    return softmax(np.asarray(logits, dtype=np.float64) / temperature, axis=1)


def negative_log_likelihood(probs, y):
    """Mean negative log probability of the true class."""
    picked = np.asarray(probs)[np.arange(len(y)), y]
    return float(-np.log(np.clip(picked, 1e-12, 1.0)).mean())


def brier_score(probs, y):
    """Multi-class Brier score: mean squared distance to the one-hot label."""
    one_hot = np.eye(probs.shape[1])[y]
    return float(((probs - one_hot) ** 2).sum(axis=1).mean())


def _confidence_bins(probs, y, bins):
    """Yield (share of samples, mean confidence, accuracy, count) of each non-empty bin."""
    confidence = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == y).astype(float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    for low, high in zip(edges[:-1], edges[1:]):
        in_bin = (confidence > low) & (confidence <= high)
        if in_bin.any():
            yield in_bin.mean(), confidence[in_bin].mean(), correct[in_bin].mean(), int(in_bin.sum())


def expected_calibration_error(probs, y, bins=15):
    """Top-label ECE: weighted gap between confidence and accuracy over equal-width bins."""
    return float(sum(share * abs(accuracy - confidence)
                     for share, confidence, accuracy, _ in _confidence_bins(probs, y, bins)))


def reliability_curve(probs, y, bins=15):
    """Reliability-diagram data: (mean confidence, accuracy, count) per non-empty bin."""
    rows = [row[1:] for row in _confidence_bins(probs, y, bins)]
    confidence, accuracy, count = zip(*rows) if rows else ((), (), ())
    return np.array(confidence), np.array(accuracy), np.array(count)


def confusion_matrix_np(y_true, y_pred, n_classes):
    """Confusion matrix with true classes in rows and predictions in columns."""
    flat = np.asarray(y_true, dtype=int) * n_classes + np.asarray(y_pred, dtype=int)
    return np.bincount(flat, minlength=n_classes * n_classes).reshape(n_classes, n_classes)


def count_metrics(cm, mel_index):
    """acc, bal_acc, macro_f1 and melanoma sensitivity from a confusion matrix."""
    true_pos = np.diag(cm).astype(float)
    support = cm.sum(axis=1).astype(float)
    predicted = cm.sum(axis=0).astype(float)
    present = support > 0
    recall = true_pos / np.maximum(support, 1)
    f1 = 2 * true_pos / np.maximum(support + predicted, 1)
    return {
        "acc": float(true_pos.sum() / max(cm.sum(), 1)),
        "bal_acc": float(recall[present].mean()),
        "macro_f1": float(f1[present].mean()),
        "mel_sens": float(recall[mel_index]) if present[mel_index] else float("nan"),
    }


def macro_ovr_auc(y_true, probs):
    """Macro one-vs-rest ROC-AUC over classes with both outcomes (NaN if none)."""
    scores = []
    for c in range(probs.shape[1]):
        positive = (np.asarray(y_true) == c)
        if 0 < positive.sum() < len(positive):
            scores.append(roc_auc_score(positive, probs[:, c]))
    return float(np.mean(scores)) if scores else float("nan")


def compute_metrics(y_true, probs, cfg):
    """Return a dict of acc, bal_acc, macro_f1, mel_sens, macro_auc, nll, ece and brier."""
    y_true = np.asarray(y_true, dtype=int)
    n_classes = len(cfg.classes)
    mel_index = list(cfg.classes).index(cfg.melanoma_class)
    cm = confusion_matrix_np(y_true, probs.argmax(axis=1), n_classes)
    result = count_metrics(cm, mel_index)
    result.update({
        "macro_auc": macro_ovr_auc(y_true, probs),
        "nll": negative_log_likelihood(probs, y_true),
        "ece": expected_calibration_error(probs, y_true, cfg.eval.ece_bins),
        "brier": brier_score(probs, y_true),
    })
    return result


def per_class_report(y_true, probs, cfg):
    """Per-class sensitivity, specificity, precision, F1, ROC-AUC and PR-AUC.

    Returns:
        (DataFrame with one row per class, confusion matrix).
    """
    y_true = np.asarray(y_true, dtype=int)
    n_classes = len(cfg.classes)
    cm = confusion_matrix_np(y_true, probs.argmax(axis=1), n_classes)
    total = cm.sum()
    rows = []
    for c, name in enumerate(cfg.classes):
        tp = cm[c, c]
        support, predicted = cm[c].sum(), cm[:, c].sum()
        negatives = total - support
        tn = total - support - predicted + tp
        positive = (y_true == c)
        has_both = 0 < positive.sum() < len(positive)
        rows.append(dict(
            cls=name, support=int(support),
            sensitivity=tp / support if support else np.nan,
            specificity=tn / negatives if negatives else np.nan,
            precision=tp / predicted if predicted else np.nan,
            f1=2 * tp / (support + predicted) if (support + predicted) else np.nan,
            roc_auc=roc_auc_score(positive, probs[:, c]) if has_both else np.nan,
            pr_auc=average_precision_score(positive, probs[:, c]) if positive.any() else np.nan,
        ))
    return pd.DataFrame(rows), cm


def lesion_level(y_true, probs, groups):
    """Average class probabilities per lesion; returns (probs, labels, group ids)."""
    frame = pd.DataFrame(probs)
    mean = frame.groupby(np.asarray(groups)).mean()
    labels = pd.Series(np.asarray(y_true)).groupby(np.asarray(groups)).first()
    return mean.to_numpy(), labels.loc[mean.index].to_numpy(), mean.index.to_numpy()


def malignant_group_metrics(y_true, probs, cfg, specificities=(0.80, 0.90), sensitivities=(0.90, 0.95)):
    """Binary malignant-vs-rest AUC, sensitivity at fixed specificities and specificity at fixed sensitivities."""
    malignant = [list(cfg.classes).index(name) for name in cfg.malignant_classes]
    score = probs[:, malignant].sum(axis=1)
    target = np.isin(np.asarray(y_true), malignant)
    fpr, tpr, _ = roc_curve(target, score)
    specificity = 1.0 - fpr
    result = {"auc": float(roc_auc_score(target, score))}
    for s in specificities:
        result[f"sens_at_spec_{s:.2f}"] = float(tpr[specificity >= s].max())
    for s in sensitivities:
        result[f"spec_at_sens_{s:.2f}"] = float(specificity[tpr >= s].max())
    return result


def _group_members(groups):
    """List with the sample indices of every group."""
    _, inverse = np.unique(np.asarray(groups), return_inverse=True)
    order = np.argsort(inverse, kind="stable")
    boundaries = np.cumsum(np.bincount(inverse))[:-1]
    return np.split(order, boundaries)


def _selected_metrics(y, probs, names, n_classes, mel_index):
    """Evaluate the requested metric names on one (re)sample."""
    cm = confusion_matrix_np(y, probs.argmax(axis=1), n_classes)
    values = count_metrics(cm, mel_index)
    if "macro_auc" in names:
        values["macro_auc"] = macro_ovr_auc(y, probs)
    return {name: values[name] for name in names}


def cluster_bootstrap(y_true, probs, groups, cfg, n_boot=None, seed=None, names=None):
    """Percentile 95% intervals from a lesion-cluster bootstrap.

    Returns:
        dict name -> {"value", "lo", "hi"}; defaults come from ``cfg.eval.bootstrap``.
    """
    y_true = np.asarray(y_true, dtype=int)
    names = list(names or cfg.eval.bootstrap.metrics)
    n_boot = n_boot or cfg.eval.bootstrap.n
    rng = np.random.RandomState(cfg.eval.bootstrap.seed if seed is None else seed)
    n_classes = len(cfg.classes)
    mel_index = list(cfg.classes).index(cfg.melanoma_class)

    members = _group_members(groups)
    point = _selected_metrics(y_true, probs, names, n_classes, mel_index)
    draws = {name: [] for name in names}
    for _ in range(n_boot):
        picked = rng.randint(0, len(members), len(members))
        index = np.concatenate([members[g] for g in picked])
        sample = _selected_metrics(y_true[index], probs[index], names, n_classes, mel_index)
        for name in names:
            draws[name].append(sample[name])

    return {
        name: {
            "value": point[name],
            "lo": float(np.nanpercentile(draws[name], 2.5)),
            "hi": float(np.nanpercentile(draws[name], 97.5)),
        }
        for name in names
    }


def paired_cluster_bootstrap(y_true, probs_a, probs_b, groups, cfg, metric="bal_acc", n_boot=None, seed=None):
    """Paired bootstrap of ``metric(A) - metric(B)`` on the same resampled lesions.

    Returns:
        dict with diff, lo, hi and ``excludes_zero``.
    """
    y_true = np.asarray(y_true, dtype=int)
    n_boot = n_boot or cfg.eval.bootstrap.n
    rng = np.random.RandomState(cfg.eval.bootstrap.seed if seed is None else seed)
    n_classes = len(cfg.classes)
    mel_index = list(cfg.classes).index(cfg.melanoma_class)
    members = _group_members(groups)

    def difference(index):
        a = _selected_metrics(y_true[index], probs_a[index], [metric], n_classes, mel_index)[metric]
        b = _selected_metrics(y_true[index], probs_b[index], [metric], n_classes, mel_index)[metric]
        return a - b

    observed = difference(np.arange(len(y_true)))
    draws = []
    for _ in range(n_boot):
        picked = rng.randint(0, len(members), len(members))
        draws.append(difference(np.concatenate([members[g] for g in picked])))
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    return {"diff": float(observed), "lo": float(lo), "hi": float(hi), "excludes_zero": bool(lo > 0 or hi < 0)}
