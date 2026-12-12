"""Matplotlib plots for training curves, evaluation and audits."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.eval.metrics import reliability_curve  # noqa: E402
from utils.helpers import ensure_dir  # noqa: E402
from utils.logger import get_logger  # noqa: E402

logger = get_logger(__name__)


def save_figure(figure, path):
    """Write a figure to disk and close it."""
    path = Path(path)
    ensure_dir(path.parent)
    figure.tight_layout()
    figure.savefig(path, dpi=110)
    plt.close(figure)
    logger.info("saved plot %s", path)
    return path


def plot_history(history, path):
    """Training curves: loss, accuracy, AUC and learning rate per epoch (missing columns are skipped)."""
    frame = pd.DataFrame(history)
    epochs = frame["epoch"] + 1
    figure, axes = plt.subplots(2, 2, figsize=(11, 7.5))

    panels = [
        (axes[0, 0], "Loss", [("train_loss", "train loss"), ("nll", "validation NLL")]),
        (axes[0, 1], "Accuracy", [("train_acc", "train accuracy"), ("acc", "validation accuracy"),
                                  ("bal_acc", "validation balanced accuracy")]),
        (axes[1, 0], "AUC and sensitivity", [("macro_auc", "macro AUC"), ("mel_sens", "melanoma sensitivity")]),
        (axes[1, 1], "Learning rate", [("lr", "backbone lr")]),
    ]
    for axis, title, series in panels:
        for column, label in series:
            if column in frame:
                axis.plot(epochs, frame[column], marker="o", markersize=3, label=label)
        axis.set_title(title)
        axis.set_xlabel("epoch")
        axis.grid(alpha=0.3)
        axis.legend(fontsize=8)
    axes[1, 1].set_yscale("log")
    return save_figure(figure, path)


def plot_confusion_matrix(cm, class_names, path, normalize=True):
    """Confusion matrix heat map (row-normalised by default, counts in the cells)."""
    cm = np.asarray(cm, dtype=float)
    shown = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1) if normalize else cm
    figure, axis = plt.subplots(figsize=(6.5, 5.5))
    image = axis.imshow(shown, cmap="Blues", vmin=0, vmax=1 if normalize else None)
    axis.set_xticks(range(len(class_names)), class_names, rotation=45)
    axis.set_yticks(range(len(class_names)), class_names)
    axis.set_xlabel("predicted")
    axis.set_ylabel("true")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            axis.text(j, i, f"{int(cm[i, j])}", ha="center", va="center", fontsize=8,
                      color="white" if shown[i, j] > 0.5 else "black")
    figure.colorbar(image, ax=axis)
    axis.set_title("Confusion matrix (counts, colour = row fraction)" if normalize else "Confusion matrix")
    return save_figure(figure, path)


def plot_reliability(probs, y, path, bins=15):
    """Reliability diagram: accuracy against confidence with the diagonal for reference."""
    confidence, accuracy, count = reliability_curve(probs, y, bins)
    figure, axis = plt.subplots(figsize=(5, 5))
    axis.plot([0, 1], [0, 1], "k--", label="perfect calibration")
    axis.plot(confidence, accuracy, marker="o", label="model")
    axis.set_xlabel("confidence")
    axis.set_ylabel("accuracy")
    axis.set_title("Reliability diagram")
    axis.legend()
    axis.grid(alpha=0.3)
    return save_figure(figure, path)


def plot_lr_range(learning_rates, losses, path):
    """Loss against learning rate (log axis) for the LR-range test."""
    figure, axis = plt.subplots(figsize=(6, 4))
    axis.plot(learning_rates, losses)
    axis.set_xscale("log")
    axis.set_xlabel("learning rate")
    axis.set_ylabel("training loss")
    axis.set_title("LR range test")
    axis.grid(alpha=0.3)
    return save_figure(figure, path)


def plot_lines(x, series, path, xlabel, title, hlines=None):
    """Several curves against one x axis; ``series`` maps name to y values, ``hlines`` label to level."""
    x = list(x)
    figure, axis = plt.subplots(figsize=(7, 4.5))
    for name, values in series.items():
        axis.plot(x, list(values), marker="o", markersize=3, label=name)
    for label, level in (hlines or {}).items():
        axis.axhline(level, linestyle="--", color="gray", linewidth=1)
        axis.text(x[0], level, f" {label}", va="bottom", fontsize=8, color="gray")
    axis.set_xlabel(xlabel)
    axis.set_title(title)
    axis.grid(alpha=0.3)
    axis.legend(fontsize=8)
    return save_figure(figure, path)


def plot_bars(labels, series, path, title, hlines=None):
    """Grouped bars: one group per label (experiment), one bar per series (metric)."""
    labels = list(labels)
    width = 0.8 / max(len(series), 1)
    figure, axis = plt.subplots(figsize=(max(6, 1.4 * len(labels)), 4.5))
    for i, (name, values) in enumerate(series.items()):
        axis.bar(np.arange(len(labels)) + i * width, list(values), width, label=name)
    axis.set_xticks(np.arange(len(labels)) + width * (len(series) - 1) / 2, labels, rotation=30, ha="right")
    for label, level in (hlines or {}).items():
        axis.axhline(level, linestyle="--", color="gray", linewidth=1)
        axis.text(len(labels) - 0.5, level, label, va="bottom", ha="right", fontsize=8, color="gray")
    axis.set_title(title)
    axis.grid(alpha=0.3, axis="y")
    axis.legend(fontsize=8)
    return save_figure(figure, path)


def plot_image_grid(images, titles, path, columns=4):
    """Grid of RGB uint8 images with one title each (augmentation check)."""
    rows = int(np.ceil(len(images) / columns))
    figure, axes = plt.subplots(rows, columns, figsize=(3 * columns, 3 * rows), squeeze=False)
    for axis in axes.ravel():
        axis.axis("off")
    for axis, image, title in zip(axes.ravel(), images, titles):
        axis.imshow(image)
        axis.set_title(title, fontsize=8)
    return save_figure(figure, path)
