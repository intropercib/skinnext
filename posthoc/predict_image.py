"""Use the trained model on single images: what the output looks like in practice.

The predictor is the fold ensemble of an experiment with D4 test-time augmentation,
followed by the calibration fitted by ``posthoc.evaluate_test`` (tau and temperature).
For every image it returns the calibrated class probabilities and draws the image,
the Grad-CAM map of the predicted class and the probability bars.

Usage (from a notebook, no command line)::

    from posthoc.predict_image import run
    run(exp="e9_final")                              # one frozen-test image per class
    run(exp="e9_final", images=["lesion1.jpg"])      # your own images

Run ``posthoc.evaluate_test.run`` first, otherwise the probabilities are uncalibrated.
This is a research prototype and not a diagnostic tool.
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

# project root first: Kaggle ships its own utils and tests packages
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) in sys.path:
    sys.path.remove(str(ROOT))
sys.path.insert(0, str(ROOT))

from experiments.common import load_dev_test  # noqa: E402
from posthoc.calibration import calibrated_probabilities  # noqa: E402
from posthoc.gradcam import grad_cam  # noqa: E402
from src.config import get_run_dirs, load_config  # noqa: E402
from src.data.dataset import read_image  # noqa: E402
from src.data.transforms import build_eval_transform, get_mean_std  # noqa: E402
from src.eval.plot import save_figure  # noqa: E402
from src.inference.predict import batch_logits, load_checkpoint  # noqa: E402
from utils.device import get_device, to_device, use_amp  # noqa: E402
from utils.helpers import ensure_dir  # noqa: E402
from utils.logger import get_logger, setup_logging  # noqa: E402

logger = get_logger(__name__)

CLASS_NAMES = {
    "akiec": "actinic keratosis / Bowen disease", "bcc": "basal cell carcinoma",
    "bkl": "benign keratosis", "df": "dermatofibroma", "mel": "melanoma",
    "nv": "melanocytic nevus", "vasc": "vascular lesion",
}
DISCLAIMER = "Research prototype trained on HAM10000. Not a medical device and not a diagnosis."


def _find_checkpoint(path, root):
    """Checkpoint path from ``ensemble.json``, or the same file name in ``root/checkpoints``.

    The file records absolute paths of the machine that trained the models (Kaggle);
    after copying the run folder elsewhere the file name is enough to find it.
    """
    path = Path(path)
    return path if path.exists() else root / "checkpoints" / path.name


def load_predictor(exp="e9_final", overrides=None):
    """Load the fold models of ``exp`` and the calibration of its post-hoc run.

    Returns:
        dict with cfg, models, device, amp, temperature, tau, prior, calibrated.
    """
    cfg = load_config(exp, overrides)
    root = get_run_dirs(cfg, create=False)["root"]
    with open(root / "ensemble.json") as handle:
        checkpoints = [_find_checkpoint(path, root) for path in json.load(handle)["checkpoints"]]
    calibration_path = root.parent / f"{exp}_posthoc" / "logs" / "calibration.json"
    calibrated = calibration_path.exists()
    if calibrated:
        with open(calibration_path) as handle:
            calibration = json.load(handle)
    else:
        logger.warning("no calibration found at %s: probabilities are uncalibrated", calibration_path)
        calibration = {"temperature": 1.0, "tau": 0.0, "prior": None}
    device = get_device()
    return {
        "cfg": cfg, "device": device, "amp": use_amp(cfg.train.amp, device),
        "models": [load_checkpoint(path, device)[0] for path in checkpoints],
        "temperature": calibration["temperature"], "tau": calibration["tau"],
        "prior": None if calibration["prior"] is None else np.array(calibration["prior"]),
        "calibrated": calibrated,
    }


def _to_tensor(predictor, image):
    """Eval-transformed batch of one RGB image (H, W, 3 uint8) on the model device."""
    cfg = predictor["cfg"]
    tensor = build_eval_transform(cfg)(image=image)["image"][None]
    return to_device(tensor, predictor["device"], cfg.train.channels_last)


def predict_fold_logits(predictor, image):
    """Raw logits of every fold model for one image (each averaged over the D4 views).

    Args:
        image: path to an image file or an RGB uint8 array.

    Returns:
        array (M, K) with one row per fold model, in the order of ``ensemble.json``.
    """
    cfg = predictor["cfg"]
    if not isinstance(image, np.ndarray):
        image = read_image(image)
    batch = _to_tensor(predictor, image)
    return torch.stack([
        batch_logits(model, batch, cfg.eval.tta, predictor["device"], predictor["amp"])[0]
        for model in predictor["models"]
    ]).cpu().numpy()


def predict_logits(predictor, image):
    """Raw ensemble logits of one image (fold models averaged), array (1, K)."""
    return predict_fold_logits(predictor, image).mean(axis=0, keepdims=True)


def fold_probabilities(predictor, fold_logits, temperature=None):
    """Calibrated probabilities of each fold model, array (M, K).

    The temperature was fitted on the ensemble, so for a single fold model the values
    are indicative rather than exactly calibrated.
    """
    temperature = predictor["temperature"] if temperature is None else temperature
    return calibrated_probabilities(fold_logits, temperature, predictor["tau"], predictor["prior"])


def probabilities(predictor, logits, temperature=None):
    """Calibrated class probabilities of one image from its logits.

    Args:
        logits: array (1, K) from ``predict_logits``.
        temperature: overrides the fitted temperature (the tau and prior stay as fitted).

    Returns:
        dict with ``probs`` (class -> probability), ``prediction`` and ``confidence``.
    """
    temperature = predictor["temperature"] if temperature is None else temperature
    probs = calibrated_probabilities(logits, temperature, predictor["tau"], predictor["prior"])[0]
    best = int(probs.argmax())
    classes = predictor["cfg"].classes
    return {"probs": dict(zip(classes, probs.tolist())), "prediction": classes[best],
            "confidence": float(probs[best])}


def predict_image(predictor, image):
    """Calibrated probabilities of one image (path or RGB uint8 array).

    Returns:
        dict with ``probs`` (class -> probability), ``prediction`` and ``confidence``.
    """
    return probabilities(predictor, predict_logits(predictor, image))


def explain_image(predictor, image, target=None, fold=0):
    """Grad-CAM map (of fold model number ``fold``) and the resized picture, both for display."""
    cfg = predictor["cfg"]
    if not isinstance(image, np.ndarray):
        image = read_image(image)
    batch = _to_tensor(predictor, image)
    target_index = None if target is None else list(cfg.classes).index(target)
    cam, _ = grad_cam(predictor["models"][fold], batch, target_class=target_index)
    mean, std = get_mean_std(cfg)
    mean_t = torch.tensor(mean, device=batch.device).view(1, 3, 1, 1)
    std_t = torch.tensor(std, device=batch.device).view(1, 3, 1, 1)
    picture = ((batch * std_t + mean_t).clamp(0, 1) * 255).byte()[0].permute(1, 2, 0).cpu().numpy()
    return picture, cam[0]


def format_result(name, result, truth=None):
    """Text block of one prediction."""
    header = f"{name}: predicted {result['prediction']} ({CLASS_NAMES[result['prediction']]}), " \
             f"confidence {result['confidence']:.2f}"
    if truth is not None:
        header += f"  | true label: {truth}"
    ranked = sorted(result["probs"].items(), key=lambda item: -item[1])
    return header + "\n  " + "  ".join(f"{cls} {p:.3f}" for cls, p in ranked)


def plot_predictions(rows, path):
    """One row per image: picture, Grad-CAM overlay and probability bars."""
    figure, axes = plt.subplots(len(rows), 3, figsize=(11, 3.2 * len(rows)), squeeze=False,
                                gridspec_kw={"width_ratios": [1, 1, 1.2]})
    for axis_row, row in zip(axes, rows):
        picture, cam, result = row["picture"], row["cam"], row["result"]
        axis_row[0].imshow(picture)
        title = row["name"] + (f"\ntrue: {row['truth']}" if row["truth"] else "")
        axis_row[0].set_title(title, fontsize=9)
        axis_row[1].imshow(picture)
        axis_row[1].imshow(cam, cmap="jet", alpha=0.45, vmin=0, vmax=1)
        axis_row[1].set_title(f"Grad-CAM for {result['prediction']}", fontsize=9)
        for axis in axis_row[:2]:
            axis.axis("off")
        classes = list(result["probs"])
        values = [result["probs"][c] for c in classes]
        colors = ["tab:red" if c == result["prediction"] else "tab:gray" for c in classes]
        axis_row[2].barh(classes, values, color=colors)
        axis_row[2].set_xlim(0, 1)
        axis_row[2].invert_yaxis()
        axis_row[2].set_title("calibrated probability", fontsize=9)
    figure.suptitle(DISCLAIMER, fontsize=8, y=0.995)
    figure.tight_layout()
    return save_figure(figure, path)


def _demo_images(cfg, n_per_class, seed):
    """One (or a few) frozen-test images per class, with their true labels."""
    _, test = load_dev_test(cfg)
    rng = np.random.RandomState(seed)
    picks = []
    for index, name in enumerate(cfg.classes):
        candidates = test.index[test["y"] == index].to_numpy()
        take = rng.choice(candidates, size=min(n_per_class, len(candidates)), replace=False)
        picks += [(test.loc[i, "path"], test.loc[i, "image_id"], name) for i in take]
    return picks


def run(exp="e9_final", images=None, n_per_class=1, seed=0, overrides=None):
    """Predict, print and plot.

    Args:
        exp: trained experiment (needs ``ensemble.json``).
        images: list of image paths; default is ``n_per_class`` frozen-test images per class.
        n_per_class: number of demo images per class when ``images`` is None.

    Returns:
        DataFrame with one row per image (name, truth, prediction, confidence, one column per class).
    """
    predictor = load_predictor(exp, overrides)
    cfg = predictor["cfg"]
    cfg.exp_name = f"{exp}_posthoc"
    run_dirs = get_run_dirs(cfg)
    setup_logging(run_dirs["logs"] / "run.log")

    if images is None:
        items = _demo_images(cfg, n_per_class, seed)
    else:
        items = [(path, Path(path).stem, None) for path in images]

    rows, table = [], []
    for path, name, truth in items:
        image = read_image(path)
        result = predict_image(predictor, image)
        picture, cam = explain_image(predictor, image, result["prediction"])
        print(format_result(name, result, truth))
        rows.append({"name": name, "truth": truth, "result": result, "picture": picture, "cam": cam})
        table.append({"name": name, "truth": truth, "prediction": result["prediction"],
                      "confidence": result["confidence"], **result["probs"]})
    print(f"\ncalibrated: {predictor['calibrated']} (tau {predictor['tau']:.2f}, "
          f"temperature {predictor['temperature']:.3f}). {DISCLAIMER}")

    table = pd.DataFrame(table)
    table.to_csv(ensure_dir(run_dirs["logs"]) / "inference_demo.csv", index=False)
    plot_predictions(rows, run_dirs["plots"] / "inference_demo.png")
    return table
