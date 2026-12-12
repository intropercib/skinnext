"""Grad-CAM corner check: blank vs real images, to tell a network artefact from a background cue."""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

# project root first so local packages win
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) in sys.path:
    sys.path.remove(str(ROOT))
sys.path.insert(0, str(ROOT))

from experiments.common import load_dev_test  # noqa: E402
from posthoc.gradcam import grad_cam  # noqa: E402
from src.config import get_run_dirs, load_config  # noqa: E402
from src.data.dataset import LesionDS  # noqa: E402
from src.data.transforms import build_eval_transform, get_mean_std  # noqa: E402
from src.inference.predict import load_checkpoint  # noqa: E402
from utils.device import get_device  # noqa: E402
from utils.helpers import ensure_dir, save_json  # noqa: E402
from utils.logger import get_logger, setup_logging  # noqa: E402

logger = get_logger(__name__)


def corner_ratio(cams, fraction):
    """Corner mean over whole-map mean of Grad-CAM maps (B, H, W); 1.0 means no corner preference."""
    height, width = cams.shape[1:]
    h, w = max(1, int(height * fraction)), max(1, int(width * fraction))
    corners = np.concatenate([cams[:, :h, :w].reshape(len(cams), -1), cams[:, :h, -w:].reshape(len(cams), -1),
                              cams[:, -h:, :w].reshape(len(cams), -1), cams[:, -h:, -w:].reshape(len(cams), -1)],
                             axis=1)
    return corners.mean(axis=1) / (cams.reshape(len(cams), -1).mean(axis=1) + 1e-8)


def blank_batch(cfg, device):
    """Mean-grey, black and white inputs in the model's normalised space: (tensor, names)."""
    mean, std = get_mean_std(cfg)
    mean_t = torch.tensor(mean).view(1, 3, 1, 1)
    std_t = torch.tensor(std).view(1, 3, 1, 1)
    height, width = cfg.data.img_hw
    levels = {"grey": mean_t, "black": torch.zeros(1, 3, 1, 1), "white": torch.ones(1, 3, 1, 1)}
    batch = torch.cat([((level - mean_t) / std_t).expand(1, 3, height, width) for level in levels.values()])
    return batch.to(device), list(levels)


def real_batch(test, cfg, device, n_images, seed=0):
    """Random test images preprocessed as in evaluation."""
    rows = np.random.RandomState(seed).choice(len(test), size=min(n_images, len(test)), replace=False)
    dataset = LesionDS(test.iloc[rows].reset_index(drop=True), build_eval_transform(cfg))
    batch = torch.stack([dataset[i][0] for i in range(len(dataset))]).to(device)
    return batch


def to_pictures(batch, cfg):
    """Undo the normalisation: uint8 RGB pictures (B, H, W, 3) for display."""
    mean, std = get_mean_std(cfg)
    mean_t = torch.tensor(mean, device=batch.device).view(1, 3, 1, 1)
    std_t = torch.tensor(std, device=batch.device).view(1, 3, 1, 1)
    return ((batch * std_t + mean_t).clamp(0, 1) * 255).byte().permute(0, 2, 3, 1).cpu().numpy()


def check_model(model, cfg, blanks, reals, fraction):
    """Corner ratios of one model on blank and real images, plus the maps for plotting."""
    blank_cams, _ = grad_cam(model, blanks[0])
    real_cams, _ = grad_cam(model, reals) if len(reals) else (np.zeros((0,) + tuple(cfg.data.img_hw)), None)
    blank_ratio = corner_ratio(blank_cams, fraction)
    real_ratio = corner_ratio(real_cams, fraction) if len(real_cams) else np.array([])
    return {"blank": {name: float(v) for name, v in zip(blanks[1], blank_ratio)},
            "real_mean": float(real_ratio.mean()) if len(real_ratio) else float("nan"),
            "real_values": [float(v) for v in real_ratio],
            "blank_cams": blank_cams, "real_cams": real_cams}


def plot_check(blank_names, blank_pictures, blank_cams, real_pictures, real_cams, ratios, path):
    """Two rows: blank pictures with their maps, then real pictures with theirs."""
    count = max(len(blank_names), min(len(real_pictures), 3))
    figure, axes = plt.subplots(2, 2 * count, figsize=(3 * 2 * count, 6), squeeze=False)
    for axis in axes.ravel():
        axis.axis("off")
    for i, name in enumerate(blank_names):
        axes[0, 2 * i].imshow(blank_pictures[i])
        axes[0, 2 * i].set_title(f"{name} input", fontsize=8)
        axes[0, 2 * i + 1].imshow(blank_pictures[i])
        axes[0, 2 * i + 1].imshow(blank_cams[i], cmap="jet", alpha=0.45, vmin=0, vmax=1)
        axes[0, 2 * i + 1].set_title(f"corner ratio {ratios['blank'][name]:.2f}", fontsize=8)
    for i in range(min(len(real_pictures), count)):
        axes[1, 2 * i].imshow(real_pictures[i])
        axes[1, 2 * i].set_title("real test image", fontsize=8)
        axes[1, 2 * i + 1].imshow(real_pictures[i])
        axes[1, 2 * i + 1].imshow(real_cams[i], cmap="jet", alpha=0.45, vmin=0, vmax=1)
        axes[1, 2 * i + 1].set_title(f"corner ratio {ratios['real_values'][i]:.2f}", fontsize=8)
    figure.tight_layout()
    ensure_dir(Path(path).parent)
    figure.savefig(path, dpi=110)
    plt.close(figure)
    logger.info("saved plot %s", path)
    return Path(path)


def run(exp="e9_final", overrides=None, max_models=None):
    """Run the corner check on the checkpoints in ``runs/<exp>/ensemble.json``; returns a summary dict."""
    cfg = load_config(exp, overrides)
    n_real, fraction = cfg.posthoc.corner_check.n_real, cfg.posthoc.corner_check.corner_fraction
    run_dirs = get_run_dirs(cfg, create=False)
    setup_logging(run_dirs["logs"] / "gradcam_corner_check.log")
    with open(run_dirs["root"] / "ensemble.json") as handle:
        checkpoints = json.load(handle)["checkpoints"][:max_models]
    _, test = load_dev_test(cfg)
    device = get_device()

    per_model, first = [], None
    for path in checkpoints:
        model, model_cfg = load_checkpoint(path, device)
        blanks, reals = blank_batch(model_cfg, device), real_batch(test, model_cfg, device, n_real)
        result = check_model(model, model_cfg, blanks, reals, fraction)
        logger.info("%s | blank %s | real mean %.2f", Path(path).name,
                    {k: round(v, 2) for k, v in result["blank"].items()}, result["real_mean"])
        per_model.append({"checkpoint": str(path), "blank": result["blank"], "real_mean": result["real_mean"]})
        if first is None:
            first = (blanks, reals, result, model_cfg)

    blanks, reals, result, model_cfg = first
    blank_mean = float(np.mean([np.mean(list(m["blank"].values())) for m in per_model]))
    real_mean = float(np.mean([m["real_mean"] for m in per_model]))
    verdict = verdict_text(blank_mean, real_mean, cfg.posthoc.corner_check.margin)
    logger.info("mean corner ratio: blank %.2f, real %.2f -> %s", blank_mean, real_mean, verdict)
    plot_check(blanks[1], to_pictures(blanks[0], model_cfg), result["blank_cams"], to_pictures(reals, model_cfg),
               result["real_cams"], result, run_dirs["plots"] / "gradcam_corner_check.png")
    summary = {"blank_mean": blank_mean, "real_mean": real_mean, "verdict": verdict, "models": per_model}
    save_json(summary, run_dirs["logs"] / "gradcam_corner_check.json")
    return summary


def verdict_text(blank_mean, real_mean, margin):
    """Plain-language reading of the two mean corner ratios."""
    if blank_mean >= 1.0 + margin:
        return "artefact: the corners light up on blank pictures too"
    if real_mean >= 1.0 + margin:
        return "real cue: blank pictures are even, real images prefer the corners"
    return "no corner preference"
