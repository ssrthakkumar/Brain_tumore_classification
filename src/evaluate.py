"""Metrics with uncertainty: Wilson CI, bootstrap CI, ECE, temperature scaling."""
from __future__ import annotations
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax, log_softmax
from sklearn.metrics import classification_report, confusion_matrix, f1_score

from .config import CLASSES


def wilson_ci(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def bootstrap_ci(y, pred, groups=None, n_boot=1000, seed=0):
    """Accuracy CI; resamples groups (patients/near-dup clusters) if provided."""
    rng = np.random.default_rng(seed)
    y, pred = np.asarray(y), np.asarray(pred)
    if groups is None:
        groups = np.arange(len(y))
    ug = np.unique(groups)
    idx_by_g = {g: np.nonzero(groups == g)[0] for g in ug}
    accs = []
    for _ in range(n_boot):
        pick = rng.choice(ug, len(ug), replace=True)
        idx = np.concatenate([idx_by_g[g] for g in pick])
        accs.append((y[idx] == pred[idx]).mean())
    return tuple(np.percentile(accs, [2.5, 97.5]))


def ece(probs, y, n_bins: int = 15):
    conf, pred = probs.max(1), probs.argmax(1)
    acc = (pred == y).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    e = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(e)


def fit_temperature(logits, y) -> float:
    """Single scalar T minimising NLL on a held-out set (Guo et al., 2017)."""
    def nll(t):
        return -log_softmax(logits / t, axis=1)[np.arange(len(y)), y].mean()
    return float(minimize_scalar(nll, bounds=(0.05, 10), method="bounded").x)


def full_report(logits, y, T: float = 1.0, groups=None) -> dict:
    probs = softmax(logits / T, axis=1)
    pred = probs.argmax(1)
    n, k = len(y), int((pred == y).sum())
    notumor = CLASSES.index("notumor")
    has_t, pred_t = y != notumor, pred != notumor
    sens = float((pred_t & has_t).sum() / max(has_t.sum(), 1))   # tumour detected
    spec = float((~pred_t & ~has_t).sum() / max((~has_t).sum(), 1))
    return {
        "n": n,
        "accuracy": k / n,
        "accuracy_wilson95": wilson_ci(k, n),
        "accuracy_bootstrap95": bootstrap_ci(y, pred, groups),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "tumour_vs_none_sensitivity": sens,
        "tumour_vs_none_specificity": spec,
        "ece_15bins": ece(probs, y),
        "temperature": T,
        "confusion_matrix": confusion_matrix(y, pred, labels=range(len(CLASSES))).tolist(),
        "per_class": classification_report(y, pred, target_names=CLASSES, output_dict=True, zero_division=0),
    }
