"""Temperature scaling and logit adjustment fitted on out-of-fold logits (numpy)."""

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax
from sklearn.metrics import balanced_accuracy_score

from src.eval.metrics import softmax_np


def fit_temperature(logits, y, cfg):
    """Temperature T that minimises the NLL of ``softmax(logits / T)``."""
    logits = np.asarray(logits, dtype=np.float64)
    rows = np.arange(len(y))

    def objective(temperature):
        return -log_softmax(logits / temperature, axis=1)[rows, y].mean()

    bounds = tuple(cfg.posthoc.temperature_bounds)
    return float(minimize_scalar(objective, bounds=bounds, method="bounded").x)


def class_prior(counts):
    """Normalise class counts to a probability vector."""
    counts = np.asarray(counts, dtype=np.float64)
    return counts / counts.sum()


def apply_logit_adjustment(logits, prior, tau):
    """Subtract ``tau * log(prior)`` from the logits (tau = 0 changes nothing)."""
    return np.asarray(logits, dtype=np.float64) - tau * np.log(np.asarray(prior, dtype=np.float64))


def fit_tau(logits, y, prior, cfg, temperature=1.0):
    """Tau on ``cfg.posthoc.tau_grid`` with the best balanced accuracy (ties go to the smaller tau)."""
    start, stop, points = cfg.posthoc.tau_grid
    best_tau, best_score = 0.0, -1.0
    for tau in np.linspace(start, stop, int(points)):
        adjusted = apply_logit_adjustment(logits, prior, tau) / temperature
        score = balanced_accuracy_score(y, adjusted.argmax(axis=1))
        if score > best_score + 1e-12:
            best_tau, best_score = float(tau), score
    return best_tau


def calibrated_probabilities(logits, temperature=1.0, tau=0.0, prior=None):
    """Final probabilities: optional logit adjustment first, then temperature scaling."""
    adjusted = logits if (tau == 0.0 or prior is None) else apply_logit_adjustment(logits, prior, tau)
    return softmax_np(adjusted, temperature)
