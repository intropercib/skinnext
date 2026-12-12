"""Side-by-side comparison of finished cross-validation experiments against a reference."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

# project root first so local packages win
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) in sys.path:
    sys.path.remove(str(ROOT))
sys.path.insert(0, str(ROOT))

from posthoc.sweep_tau import choose_operating_point, sweep  # noqa: E402
from src.config import get_run_dirs, load_config  # noqa: E402
from posthoc.calibration import fit_temperature  # noqa: E402
from src.eval.metrics import (  # noqa: E402
    compute_metrics, expected_calibration_error, paired_cluster_bootstrap, softmax_np,
)
from src.eval.plot import plot_bars  # noqa: E402
from utils.helpers import save_json  # noqa: E402
from utils.logger import get_logger, setup_logging  # noqa: E402

logger = get_logger(__name__)


def load_experiment(exp, overrides=None):
    """OOF ids, logits, labels and groups of one experiment, sorted by image id.

    Raises:
        FileNotFoundError: when ``oof_logits.npz`` is missing.
    """
    cfg = load_config(None, overrides)
    cfg.exp_name = exp
    path = get_run_dirs(cfg, create=False)["logs"] / "oof_logits.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; has {exp} finished?")
    with np.load(path) as data:
        order = np.argsort(data["ids"])
        return {"ids": data["ids"][order], "logits": data["logits"][order].astype(np.float64),
                "labels": data["labels"][order].astype(int), "groups": data["groups"][order]}


def check_same_images(runs):
    """Raise when experiments were not validated on the same images with the same labels."""
    names = list(runs)
    first = runs[names[0]]
    for name in names[1:]:
        other = runs[name]
        if len(other["ids"]) != len(first["ids"]) or not (other["ids"] == first["ids"]).all():
            raise ValueError(f"{name} and {names[0]} were validated on different images (different splits?)")
        if not (other["labels"] == first["labels"]).all():
            raise ValueError(f"{name} and {names[0]} disagree on the labels")


def mel_auc(labels, probs, mel_index):
    """One-vs-rest ROC-AUC of the melanoma class."""
    return float(roc_auc_score(labels == mel_index, probs[:, mel_index]))


def paired_mel_auc(labels, probs_a, probs_b, groups, cfg):
    """Paired lesion-cluster bootstrap of the melanoma AUC difference A - B."""
    mel_index = list(cfg.classes).index(cfg.melanoma_class)
    _, inverse = np.unique(groups, return_inverse=True)
    members = [np.where(inverse == g)[0] for g in range(inverse.max() + 1)]
    rng = np.random.RandomState(cfg.eval.bootstrap.seed)
    draws = []
    for _ in range(cfg.eval.bootstrap.n):
        index = np.concatenate([members[g] for g in rng.randint(0, len(members), len(members))])
        draws.append(mel_auc(labels[index], probs_a[index], mel_index) - mel_auc(labels[index], probs_b[index], mel_index))
    lo, hi = np.percentile(draws, [2.5, 97.5])
    diff = mel_auc(labels, probs_a, mel_index) - mel_auc(labels, probs_b, mel_index)
    return {"diff": float(diff), "lo": float(lo), "hi": float(hi)}


def single_run_row(name, run, cfg):
    """Pooled metrics, melanoma AUC, calibration and the post-hoc operating point of one run."""
    mel_index = list(cfg.classes).index(cfg.melanoma_class)
    probs = softmax_np(run["logits"])
    metrics = compute_metrics(run["labels"], probs, cfg)
    temperature = fit_temperature(run["logits"], run["labels"], cfg)
    ece = expected_calibration_error(softmax_np(run["logits"], temperature), run["labels"], cfg.eval.ece_bins)
    table = sweep(run["logits"], run["labels"], cfg)
    point, status = choose_operating_point(table, cfg)
    return {"exp": name, "bal_acc": metrics["bal_acc"], "macro_f1": metrics["macro_f1"], "acc": metrics["acc"],
            "mel_sens": metrics["mel_sens"], "macro_auc": metrics["macro_auc"],
            "mel_auc": mel_auc(run["labels"], probs, mel_index), "ece_scaled": ece, "temperature": temperature,
            "posthoc_bal_acc": point["bal_acc"], "posthoc_mel_sens": point["mel_sens"],
            "posthoc_tau": point["tau"], "posthoc_offset": point["mel_offset"], "posthoc_status": status}


def verdict(row, bal, mel, cfg):
    """Decision for one run against the reference: worse, better or no clear difference."""
    rule = cfg.posthoc.compare
    if bal["hi"] < 0:
        return "worse"
    if bal["lo"] > 0 and bal["diff"] >= rule.practical_gain and mel["diff"] >= -rule.mel_sens_loss \
            and row["ece_diff"] <= rule.ece_worse:
        return "better"
    return "no clear difference"


def run(exps, reference=None, noise_pair=None, name="compare", overrides=None):
    """Compare the experiments ``exps`` against ``reference`` (default: the first) and save the table.

    ``noise_pair`` is two same-config runs with different seeds, used as a noise level.

    Returns:
        DataFrame with one row per experiment.
    """
    reference = reference or exps[0]
    cfg = load_config(None, overrides)
    cfg.exp_name = name
    run_dirs = get_run_dirs(cfg)
    setup_logging(run_dirs["logs"] / "compare.log")
    runs = {exp: load_experiment(exp, overrides) for exp in dict.fromkeys(list(exps) + [reference])}
    check_same_images(runs)
    labels, groups = runs[reference]["labels"], runs[reference]["groups"]
    logger.info("comparing %d experiments on %d images, reference %s", len(runs), len(labels), reference)

    rows = [single_run_row(exp, run_data, cfg) for exp, run_data in runs.items()]
    table = pd.DataFrame(rows).set_index("exp")
    ref_probs = softmax_np(runs[reference]["logits"])

    noise = None
    if noise_pair is not None:
        a, b = noise_pair
        noise = {"bal_acc": abs(table.loc[a, "bal_acc"] - table.loc[b, "bal_acc"]),
                 "mel_auc": abs(table.loc[a, "mel_auc"] - table.loc[b, "mel_auc"])}
        logger.info("rough run-to-run noise from %s vs %s: bal_acc %.4f, mel_auc %.4f", a, b,
                    noise["bal_acc"], noise["mel_auc"])

    extra = {}
    for exp in table.index:
        probs = softmax_np(runs[exp]["logits"])
        if exp == reference:
            extra[exp] = {"d_bal_acc": 0.0, "d_bal_lo": 0.0, "d_bal_hi": 0.0, "d_mel_sens": 0.0,
                          "d_mel_auc": 0.0, "d_mel_auc_lo": 0.0, "d_mel_auc_hi": 0.0, "ece_diff": 0.0,
                          "verdict": "reference", "exceeds_noise": None}
            continue
        bal = paired_cluster_bootstrap(labels, probs, ref_probs, groups, cfg, metric="bal_acc")
        mel = paired_cluster_bootstrap(labels, probs, ref_probs, groups, cfg, metric="mel_sens")
        auc = paired_mel_auc(labels, probs, ref_probs, groups, cfg)
        ece_diff = float(table.loc[exp, "ece_scaled"] - table.loc[reference, "ece_scaled"])
        item = {"d_bal_acc": bal["diff"], "d_bal_lo": bal["lo"], "d_bal_hi": bal["hi"],
                "d_mel_sens": mel["diff"], "d_mel_auc": auc["diff"], "d_mel_auc_lo": auc["lo"],
                "d_mel_auc_hi": auc["hi"], "ece_diff": ece_diff}
        item["verdict"] = verdict(item, bal, mel, cfg)
        item["exceeds_noise"] = None if noise is None else bool(abs(bal["diff"]) > noise["bal_acc"])
        extra[exp] = item
    table = table.join(pd.DataFrame(extra).T)
    table.to_csv(run_dirs["logs"] / "comparison.csv")
    save_json({"reference": reference, "noise": noise, "table": table.reset_index().to_dict("records")},
              run_dirs["logs"] / "comparison.json")

    for exp, row in table.iterrows():
        logger.info("%-18s bal %.4f (%+.4f) mel_sens %.4f mel_auc %.4f | post-hoc bal %.4f mel %.4f | %s",
                    exp, row["bal_acc"], row["d_bal_acc"], row["mel_sens"], row["mel_auc"],
                    row["posthoc_bal_acc"], row["posthoc_mel_sens"], row["verdict"])
    plot_bars(table.index, {"balanced acc": table["bal_acc"], "melanoma AUC": table["mel_auc"],
                            "post-hoc bal acc": table["posthoc_bal_acc"]},
              run_dirs["plots"] / "comparison.png", "Experiment comparison (out-of-fold)",
              {"G1 gate": cfg.gates.bal_acc})
    return table
