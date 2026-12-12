"""Post-hoc calibration and one-shot frozen test-set evaluation of a trained final ensemble."""

import json
import sys
from pathlib import Path

import numpy as np

# project root first so local packages win
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) in sys.path:
    sys.path.remove(str(ROOT))
sys.path.insert(0, str(ROOT))

from experiments.common import load_dev_test  # noqa: E402
from posthoc.audits import histo_only_metrics, periphery_only_metrics  # noqa: E402
from posthoc.calibration import calibrated_probabilities, class_prior  # noqa: E402
from posthoc.gates import evaluate_posthoc_gates  # noqa: E402
from posthoc.gradcam import explain_errors  # noqa: E402
from posthoc.sweep_tau import choose_operating_point, load_oof, tau_table  # noqa: E402
from src.config import get_run_dirs, load_config  # noqa: E402
from src.data.dataset import make_eval_loader  # noqa: E402
from src.data.sampling import class_counts  # noqa: E402
from src.eval.metrics import (  # noqa: E402
    cluster_bootstrap, compute_metrics, lesion_level, malignant_group_metrics, per_class_report,
)
from src.eval.plot import plot_confusion_matrix, plot_reliability  # noqa: E402
from src.inference.predict import ensemble_logits, load_checkpoint  # noqa: E402
from utils.device import get_device, use_amp  # noqa: E402
from utils.helpers import save_json  # noqa: E402
from utils.logger import get_logger, setup_logging  # noqa: E402

logger = get_logger(__name__)


def calibrate(cfg, logits, labels, prior):
    """Choose tau and the temperature on out-of-fold logits.

    Returns:
        dict with temperature, tau, prior, status and the out-of-fold ECE.
    """
    start, stop, points = cfg.posthoc.tau_grid
    table = tau_table(logits, labels, cfg, np.linspace(start, stop, int(points)))
    row, status = choose_operating_point(table, cfg)
    logger.info("calibration on out-of-fold data: tau = %.3f, temperature = %.3f (%s; bal_acc %.4f, "
                "mel_sens %.4f, ECE %.4f)", row["tau"], row["temperature"], status, row["bal_acc"],
                row["mel_sens"], row["ece"])
    return {"temperature": float(row["temperature"]), "tau": float(row["tau"]), "prior": prior.tolist(),
            "status": status, "oof_ece": float(row["ece"])}


def evaluate_test(cfg, checkpoints, calibration, test, run_dirs):
    """Evaluate the frozen test set with the calibrated fold ensemble.

    Returns:
        The report dict written to ``test_report.json``.
    """
    device = get_device()
    amp = use_amp(cfg.train.amp, device)
    models = [load_checkpoint(path, device)[0] for path in checkpoints]

    loader = make_eval_loader(test, cfg)
    logits, labels = ensemble_logits(models, loader, device, amp, tta=cfg.eval.tta)
    probs = calibrated_probabilities(logits, calibration["temperature"], calibration["tau"],
                                     np.array(calibration["prior"]))
    groups = test["group"].to_numpy()
    np.savez(run_dirs["logs"] / "test_logits.npz", logits=logits, labels=labels,
         ids=test["image_id"].to_numpy(), groups=groups)
    
    names = list(cfg.eval.bootstrap.metrics) + ["macro_auc"]
    image_level = compute_metrics(labels, probs, cfg)
    intervals = cluster_bootstrap(labels, probs, groups, cfg, names=names)
    table, cm = per_class_report(labels, probs, cfg)
    lesion_probs, lesion_labels, _ = lesion_level(labels, probs, groups)
    lesion_metrics = compute_metrics(lesion_labels, lesion_probs, cfg)
    malignant = malignant_group_metrics(labels, probs, cfg)

    table.to_csv(run_dirs["logs"] / "test_per_class.csv", index=False)
    plot_confusion_matrix(cm, cfg.classes, run_dirs["plots"] / "confusion_test.png")
    plot_reliability(probs, labels, run_dirs["plots"] / "reliability_test.png", cfg.eval.ece_bins)

    histo = histo_only_metrics(test, probs, cfg) if (test["dx_type"] == "histo").any() else None
    periphery = periphery_only_metrics(models[0], test, cfg, device, amp)
    explained = explain_errors(models[0], test, probs.argmax(axis=1), cfg, device,
                               run_dirs["plots"] / "gradcam_melanoma_errors.png")
    gates = evaluate_posthoc_gates(cfg, image_level, calibration["oof_ece"], periphery["bal_acc"],
                                   histo["bal_acc"] if histo else None)
    for gate in gates:
        logger.info("%s: %.4f (threshold %.4f) -> %s", gate["gate"], gate["value"], gate["threshold"],
                    "PASS" if gate["passed"] else "FAIL")

    return {
        "n_test_images": int(len(labels)), "n_models": len(models), "calibration": calibration,
        "image_level": image_level, "image_level_95ci": intervals, "lesion_level": lesion_metrics,
        "malignant_group": malignant, "histo_only": histo, "periphery_only": periphery,
        "gradcam_image_ids": explained, "posthoc_gates": gates,
    }


def run(exp="e9_final", overrides=None):
    """Calibrate the final ensemble of experiment ``exp`` and evaluate the test set once.

    Returns:
        The test report dict.

    Raises:
        RuntimeError: when the output folder already holds a test report.
    """
    cfg = load_config(exp, overrides)
    source = get_run_dirs(cfg, create=False)
    logits, labels, _ = load_oof(cfg)
    with open(source["root"] / "ensemble.json") as handle:
        checkpoints = json.load(handle)["checkpoints"]

    cfg.exp_name = f"{exp}_posthoc"
    run_dirs = get_run_dirs(cfg)
    setup_logging(run_dirs["logs"] / "run.log")
    report_path = run_dirs["root"] / "test_report.json"
    if report_path.exists() and not cfg.eval.allow_retest:
        raise RuntimeError(
            f"{report_path} exists: the test set was already evaluated for '{exp}'. "
            "Set eval.allow_retest to true only on purpose."
        )

    dev, test = load_dev_test(cfg)
    prior = class_prior(class_counts(dev["y"].to_numpy(), len(cfg.classes)))
    calibration = calibrate(cfg, logits, labels, prior)
    save_json(calibration, run_dirs["logs"] / "calibration.json")
    save_json({"checkpoints": checkpoints, "classes": list(cfg.classes), "tta": cfg.eval.tta, **calibration},
              run_dirs["root"] / "ensemble.json")

    report = evaluate_test(cfg, checkpoints, calibration, test, run_dirs)
    save_json(report, report_path)
    logger.info("test balanced accuracy %.4f (95%% CI %.4f - %.4f)", report["image_level"]["bal_acc"],
                report["image_level_95ci"]["bal_acc"]["lo"], report["image_level_95ci"]["bal_acc"]["hi"])
    return report
