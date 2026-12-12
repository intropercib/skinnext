"""Copy the final ensemble and its calibration into app/models for the stand-alone app."""

import json
import sys
from pathlib import Path

import torch

# project root first so local packages win
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) in sys.path:
    sys.path.remove(str(ROOT))
sys.path.insert(0, str(ROOT))

from src.config import Config, get_run_dirs, load_config  # noqa: E402
from src.data.transforms import get_mean_std  # noqa: E402
from utils.helpers import save_json  # noqa: E402
from utils.logger import get_logger  # noqa: E402

logger = get_logger(__name__)

APP_MODELS = ROOT / "app" / "models"


def find_checkpoint(path, run_root):
    """The checkpoint at ``path``, or the same file name in the run's checkpoints folder."""
    path = Path(path)
    return path if path.exists() else run_root / "checkpoints" / path.name


def run(exp="e9_final", out_dir=APP_MODELS, half=False):
    """Write fold weights and ``model.json`` to ``out_dir``.

    Needs the output of ``posthoc.evaluate_test.run`` (its ``ensemble.json`` holds the calibration).

    Args:
        exp: final experiment name.
        out_dir: target folder; the app reads it directly.
        half: store the weights in float16 (half the size, logits change by about 1e-3).

    Returns:
        Path of ``model.json``.
    """
    cfg = load_config(exp)
    train_root = get_run_dirs(cfg, create=False)["root"]
    with open(train_root.parent / f"{exp}_posthoc" / "ensemble.json") as handle:
        info = json.load(handle)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    names, model_cfg = [], None
    for index, path in enumerate(info["checkpoints"]):
        payload = torch.load(find_checkpoint(path, train_root), map_location="cpu", weights_only=False)
        model_cfg = Config(payload["config"])
        state = payload["state_dict"]
        if half:
            state = {key: value.half() if value.is_floating_point() else value for key, value in state.items()}
        names.append(f"fold{index}.pt")
        torch.save(state, out_dir / names[-1])

    mean, std = get_mean_std(model_cfg)
    meta = {
        "arch": model_cfg.model.arch, "classes": list(cfg.classes), "malignant_classes": list(cfg.malignant_classes),
        "img_hw": list(model_cfg.data.img_hw), "mean": list(mean), "std": list(std), "tta": bool(cfg.eval.tta),
        "temperature": info["temperature"], "tau": info["tau"], "prior": info["prior"],
        "temperature_bounds": list(cfg.posthoc.temperature_bounds), "checkpoints": names,
    }
    save_json(meta, out_dir / "model.json")
    logger.info("exported %d models to %s", len(names), out_dir)
    return out_dir / "model.json"
