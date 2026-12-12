"""Operating-point figure: how tau affects each gate, from out-of-fold logits."""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# project root first so local packages win
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) in sys.path:
    sys.path.remove(str(ROOT))
sys.path.insert(0, str(ROOT))

from posthoc.sweep_tau import choose_operating_point, load_oof, tau_table  # noqa: E402
from src.config import get_run_dirs, load_config  # noqa: E402
from utils.helpers import ensure_dir  # noqa: E402
from utils.logger import get_logger, setup_logging  # noqa: E402

logger = get_logger(__name__)

BLUE, GRAY, INK, MUTED, GREEN = "#2a78d6", "#8a8985", "#0b0b0b", "#52514e", "#0ca30c"


def passing_taus(table, cfg):
    """Boolean mask of the rows where the ECE, melanoma and rare-recall gates all hold."""
    return ((table["ece"] <= cfg.gates.ece_after_scaling) & (table["mel_sens"] >= cfg.gates.mel_sens)
            & (table["rare_recall"] >= cfg.gates.rare_recall)).to_numpy()


def plot_operating_point(table, cfg, chosen_tau, path):
    """Draw the four panels and save them to ``path``."""
    panels = [("bal_acc", "Balanced accuracy", cfg.gates.bal_acc, "G1 floor", True),
              ("mel_sens", "Melanoma sensitivity", cfg.gates.mel_sens, "G2 floor", True),
              ("rare_recall", "Weakest rare-class recall (df, vasc)", cfg.gates.rare_recall, "G3 floor", True),
              ("ece", "ECE after temperature scaling", cfg.gates.ece_after_scaling, "G4 ceiling", False)]
    ok = passing_taus(table, cfg)
    tau = table["tau"].to_numpy()
    step = float(tau[1] - tau[0]) if len(tau) > 1 else 0.0
    figure, axes = plt.subplots(2, 2, figsize=(10, 6.6), sharex=True)
    for axis, (column, title, gate, gate_name, higher_is_better) in zip(axes.ravel(), panels):
        values = table[column].to_numpy()
        for start, stop in _runs(ok):
            axis.axvspan(tau[start] - step / 2, tau[stop] + step / 2, color=GREEN, alpha=0.10, linewidth=0)
        axis.axhline(gate, linestyle="--", color=GRAY, linewidth=1)
        axis.plot(tau, values, color=BLUE, linewidth=2, marker="o", markersize=3)
        axis.axvline(chosen_tau, color=INK, linewidth=1)
        at = int(np.argmin(np.abs(tau - chosen_tau)))
        axis.plot(tau[at], values[at], marker="o", markersize=8, color=BLUE, markeredgecolor="white",
                  markeredgewidth=2, zorder=5)
        axis.annotate(f"{values[at]:.3f}", (tau[at], values[at]), textcoords="offset points",
                      xytext=(8, 8), fontsize=9, color=INK)
        place = "bottom" if higher_is_better else "top"
        side, align = (tau[0], "left") if higher_is_better else (tau[-1], "right")
        axis.text(side, gate, f" {gate_name} {gate:g} ", va=place, ha=align, fontsize=8, color=MUTED)
        axis.set_title(title, fontsize=10, color=INK, loc="left")
        axis.grid(alpha=0.25)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
    for axis in axes[1]:
        axis.set_xlabel("tau (logit adjustment strength)")
    figure.suptitle(f"Operating point on out-of-fold predictions: chosen tau {chosen_tau:g} "
                    f"(line), every gate holds in the green band", fontsize=11, color=INK, x=0.01, ha="left")
    figure.tight_layout()
    ensure_dir(Path(path).parent)
    figure.savefig(path, dpi=160)
    plt.close(figure)
    logger.info("saved plot %s", path)
    return Path(path)


def _runs(mask):
    """(start, stop) index pairs of the consecutive True stretches of a boolean array."""
    spans, start = [], None
    for i, flag in enumerate(mask):
        if flag and start is None:
            start = i
        if start is not None and (not flag or i == len(mask) - 1):
            spans.append((start, i if flag else i - 1))
            start = None
    return spans


def run(exp="e9_final", overrides=None):
    """Make the operating-point figure of experiment ``exp``; returns the chosen tau, status and plot path."""
    cfg = load_config(exp, overrides)
    run_dirs = get_run_dirs(cfg, create=True)
    setup_logging(run_dirs["logs"] / "operating_point.log")
    logits, labels, _ = load_oof(cfg)
    taus = np.linspace(cfg.posthoc.tau_grid[0], cfg.posthoc.tau_grid[1], cfg.posthoc.operating_plot_points)
    table = tau_table(logits, labels, cfg, taus)
    chosen, status = choose_operating_point(table, cfg)
    table.to_csv(run_dirs["logs"] / "operating_point.csv", index=False)
    path = plot_operating_point(table, cfg, chosen["tau"], run_dirs["plots"] / "operating_point.png")
    logger.info("chosen tau %.2f (%s): bal_acc %.4f mel_sens %.4f rare %.4f ece %.4f", chosen["tau"], status,
                chosen["bal_acc"], chosen["mel_sens"], float(table.loc[table["tau"] == chosen["tau"],
                                                                      "rare_recall"].iloc[0]), chosen["ece"])
    return {"tau": chosen["tau"], "status": status, "plot": str(path)}
