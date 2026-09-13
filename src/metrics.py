"""Metrics, and the confidence intervals without which a metric is an anecdote.

Which metrics, and why each one earns its place:

REGRESSION (on pIC50)
  RMSE       Primary. In pIC50 units, so it is directly comparable to the experimental
             noise floor measured in curate.py. Penalises the large misses, which is the
             right behaviour for a safety endpoint.
  MAE        Robust companion. A large RMSE-minus-MAE gap means a few catastrophic
             errors, usually activity cliffs, rather than uniform blur.
  Spearman   The real use is triage: rank compounds and look at the worst ones first.
             Rank correlation is invariant to monotone miscalibration.
  R^2        Reported WITHIN a split only, never compared across splits: it is
             normalised by the test set's own variance, and the scaffold, random and
             temporal test sets have different variances. Comparing R^2 across them
             would be comparing different denominators.

CLASSIFICATION (thresholding pIC50 at a pre-registered cut)
  Average precision (PR-AUC)  Primary. Actives are the minority at a 1 uM cut, and
             PR-AUC reflects precision at the top of the ranked list - which is what a
             user experiences.
  ROC-AUC    For comparability with the literature, with the caveat that it is
             insensitive to class imbalance.
  Sensitivity / specificity / PPV, with prevalence printed next to them. PPV without
             prevalence is uninterpretable; a "90% precision" claim means nothing until
             you know how common actives were.
  MCC, balanced accuracy      Single-number summaries that do not collapse under imbalance.
  Brier score + calibration curve + ECE  A cardiotoxicity call needs a probability that
             means what it says. Brier is a proper scoring rule: it cannot be gamed by
             shading predictions toward the majority class.
  Enrichment factor @ 10%     The medicinal-chemistry framing: in the top decile of the
             ranked list, how many more actives are there than chance would give?
  Accuracy   Deliberately NOT reported as a headline. At a 1 uM cut, predicting
             "inactive" for everything already scores well, which is exactly why the
             number is useless here.

UNCERTAINTY
  Every reported number gets a bootstrap 95% CI. Model-vs-model comparisons use a PAIRED
  bootstrap on the difference over the same resamples - comparing two overlapping CIs is
  not a test, and with n in the hundreds the difference matters.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy import stats
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    matthews_corrcoef,
    roc_auc_score,
)


def regression_metrics(y_true: NDArray[np.float64], y_pred: NDArray[np.float64]) -> dict[str, float]:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    err = y_pred - y_true
    ss_res = float(np.sum(err**2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    rho = stats.spearmanr(y_true, y_pred).statistic if len(y_true) > 2 else np.nan
    return {
        "rmse": float(np.sqrt(np.mean(err**2))),
        "mae": float(np.mean(np.abs(err))),
        "spearman": float(rho),
        "pearson": float(np.corrcoef(y_true, y_pred)[0, 1]) if len(y_true) > 2 else np.nan,
        "r2": 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan,
        "n": int(len(y_true)),
    }


def enrichment_factor(y_bin: NDArray[np.int_], score: NDArray[np.float64], frac: float) -> float:
    """Actives in the top `frac` of the ranked list, relative to the base rate."""
    n = len(y_bin)
    k = max(1, int(round(frac * n)))
    order = np.argsort(-np.asarray(score, float))
    top_rate = float(np.mean(np.asarray(y_bin)[order[:k]]))
    base = float(np.mean(y_bin))
    return top_rate / base if base > 0 else np.nan


def expected_calibration_error(y_bin: NDArray[np.int_], p: NDArray[np.float64],
                               n_bins: int = 10) -> float:
    """Mean |observed - predicted| over equal-count probability bins."""
    p = np.asarray(p, float)
    y = np.asarray(y_bin, float)
    if len(p) < n_bins:
        return float("nan")
    edges = np.quantile(p, np.linspace(0, 1, n_bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    idx = np.digitize(p, edges[1:-1])
    total = 0.0
    for b in np.unique(idx):
        m = idx == b
        total += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(total)


def calibration_table(y_bin: NDArray[np.int_], p: NDArray[np.float64], n_bins: int = 5) -> pd.DataFrame:
    p, y = np.asarray(p, float), np.asarray(y_bin, float)
    edges = np.quantile(p, np.linspace(0, 1, n_bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    idx = np.digitize(p, edges[1:-1])
    rows = []
    for b in np.unique(idx):
        m = idx == b
        rows.append({"bin": int(b), "n": int(m.sum()),
                     "mean_predicted": float(p[m].mean()), "observed_rate": float(y[m].mean())})
    return pd.DataFrame(rows)


def classification_metrics(y_bin: NDArray[np.int_], score: NDArray[np.float64],
                           threshold_score: float, n_calibration_bins: int = 5,
                           enrichment_frac: float = 0.1,
                           probabilities: NDArray[np.float64] | None = None) -> dict[str, float]:
    """`score` ranks compounds (higher = more likely active); `threshold_score` turns it
    into a hard call. Probabilities, if supplied, are scored separately."""
    y = np.asarray(y_bin, int)
    s = np.asarray(score, float)
    if len(np.unique(y)) < 2:
        return {"n": int(len(y)), "prevalence": float(y.mean()), "note": np.nan}

    pred = (s >= threshold_score).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    out = {
        "n": int(len(y)),
        "prevalence": float(y.mean()),
        "average_precision": float(average_precision_score(y, s)),
        "roc_auc": float(roc_auc_score(y, s)),
        "sensitivity": tp / (tp + fn) if tp + fn else np.nan,
        "specificity": tn / (tn + fp) if tn + fp else np.nan,
        "ppv": tp / (tp + fp) if tp + fp else np.nan,
        "npv": tn / (tn + fn) if tn + fn else np.nan,
        "mcc": float(matthews_corrcoef(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "accuracy": float((pred == y).mean()),  # reported, but see the module docstring
        "enrichment_factor_top10pct": enrichment_factor(y, s, enrichment_frac),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }
    if probabilities is not None:
        p = np.clip(np.asarray(probabilities, float), 0.0, 1.0)
        out["brier"] = float(brier_score_loss(y, p))
        out["ece"] = expected_calibration_error(y, p, n_bins=max(n_calibration_bins, 2))
    return out


def probabilities_from_regression(yhat: NDArray[np.float64], sigma: float,
                                  threshold: float) -> NDArray[np.float64]:
    """P(pIC50 >= threshold) under a normal error model with the conformal-derived sigma.

    The normal assumption is an approximation, and it is stated as one. The point is not
    elegance; it is that a regression model can produce a calibrated probability without
    training a second model, and the calibration curve then shows whether it worked.
    """
    if not np.isfinite(sigma) or sigma <= 0:
        return (yhat >= threshold).astype(float)
    return stats.norm.sf(threshold, loc=yhat, scale=sigma)


def bootstrap_ci(y_true: NDArray, y_pred: NDArray, metric: Callable[[NDArray, NDArray], float],
                 n_boot: int = 1000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float, float]:
    """(point estimate, lower, upper) by percentile bootstrap over test molecules."""
    rng = np.random.default_rng(seed)
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    point = metric(y_true, y_pred)
    n = len(y_true)
    draws = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        try:
            draws[b] = metric(y_true[idx], y_pred[idx])
        except (ValueError, ZeroDivisionError):
            draws[b] = np.nan
    lo, hi = np.nanpercentile(draws, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(point), float(lo), float(hi)


def paired_bootstrap_delta(y_true: NDArray, pred_a: NDArray, pred_b: NDArray,
                           metric: Callable[[NDArray, NDArray], float], n_boot: int = 1000,
                           alpha: float = 0.05, seed: int = 0) -> dict[str, float]:
    """CI for metric(A) - metric(B) on the SAME resampled molecules.

    This is the correct way to ask "is model A better than model B". Two separate CIs
    that overlap do not mean the difference is uncertain: the models' errors are highly
    correlated because they see the same molecules, and pairing removes that shared
    variance.
    """
    rng = np.random.default_rng(seed)
    y_true, pred_a, pred_b = np.asarray(y_true), np.asarray(pred_a), np.asarray(pred_b)
    point = metric(y_true, pred_a) - metric(y_true, pred_b)
    n = len(y_true)
    draws = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        try:
            draws[b] = metric(y_true[idx], pred_a[idx]) - metric(y_true[idx], pred_b[idx])
        except (ValueError, ZeroDivisionError):
            draws[b] = np.nan
    lo, hi = np.nanpercentile(draws, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"delta": float(point), "lo": float(lo), "hi": float(hi),
            "crosses_zero": bool(lo <= 0.0 <= hi)}


def rmse(y_true: NDArray, y_pred: NDArray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_pred, float) - np.asarray(y_true, float)) ** 2)))


def spearman(y_true: NDArray, y_pred: NDArray) -> float:
    return float(stats.spearmanr(y_true, y_pred).statistic)


def error_by_similarity(y_true: NDArray, y_pred: NDArray, sim: NDArray,
                        bins: NDArray[np.int_], edges: list[float],
                        widths: NDArray | None = None) -> pd.DataFrame:
    """The applicability-domain table: does error grow as the nearest neighbour recedes?

    If it does not, the model is not really using chemical similarity, which is itself
    worth knowing. If it does, the similarity number is a usable confidence signal for
    a chemist deciding whether to trust a prediction.
    """
    rows = []
    for b in np.unique(bins):
        m = bins == b
        lo, hi = edges[int(b)], edges[int(b) + 1]
        row = {
            "bin": int(b), "similarity_range": f"{lo:.2f}-{hi:.2f}", "n": int(m.sum()),
            "median_nn_similarity": float(np.median(sim[m])),
            "rmse": rmse(y_true[m], y_pred[m]) if m.sum() > 1 else np.nan,
            "mae": float(np.mean(np.abs(y_pred[m] - y_true[m]))) if m.sum() else np.nan,
        }
        if widths is not None and m.sum():
            row["mean_interval_width"] = float(np.mean(widths[m]))
        rows.append(row)
    return pd.DataFrame(rows)
