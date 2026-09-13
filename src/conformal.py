"""Prediction intervals you can actually believe, and a test of whether you can.

A point prediction of "pIC50 = 6.2" is not decision-ready. What a chemist needs is "6.2,
and I am 90% sure the truth is between 5.3 and 7.1" - and, crucially, a way to check
that the 90% is real.

Split conformal prediction does this with almost no assumptions. Take a calibration set
the model never saw, compute the absolute residuals, and let q_hat be their
(1-alpha)-quantile with a small finite-sample correction. The interval
prediction +/- q_hat then contains the truth for at least (1-alpha) of future molecules,
provided the calibration and future molecules are exchangeable. No normality, no
assumption that the model is well specified - even a terrible model gets valid intervals,
they are just wide. That property is why this is in the repo: the interval width becomes
an honest statement of how much the model does not know.

Two subtleties that decide whether the guarantee survives contact with chemistry:

1. Exchangeability. If the calibration set is drawn at random while the test set is
   held-out scaffolds, the two are NOT exchangeable: calibration residuals are measured
   on easy, familiar molecules, q_hat comes out too small, and nominal 90% intervals
   cover maybe 70%. That is why src/splits.py carves the calibration set under the same
   protocol as the test set. The pipeline still reports EMPIRICAL coverage, because a
   guarantee you did not verify is a hope.

2. Marginal, not conditional. 90% coverage overall can hide 99% coverage on familiar
   chemistry and 60% on novel chemistry - which is exactly backwards from what a user
   needs. Mondrian (class-conditional) conformal fixes this by computing a separate
   q_hat per bin, here binned on nearest-neighbour similarity to the training set. The
   result is an interval that widens by itself as the molecule gets stranger.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Intervals:
    lower: NDArray[np.float64]
    upper: NDArray[np.float64]
    alpha: float
    width: NDArray[np.float64]

    @property
    def mean_width(self) -> float:
        return float(np.mean(self.width))


def conformal_quantile(residuals: NDArray[np.float64], alpha: float) -> float:
    """The (1-alpha) quantile of |residual| with the finite-sample correction.

    The correction is the ceil((n+1)(1-alpha))/n order statistic rather than the plain
    empirical quantile. With n = 1000 calibration points the difference is tiny; with
    n = 80 it is the difference between 90% coverage and 87%, and the whole point of
    conformal prediction is that the guarantee holds at small n too.
    """
    r = np.sort(np.abs(np.asarray(residuals, dtype=np.float64)))
    n = len(r)
    if n == 0:
        return float("nan")
    k = int(np.ceil((n + 1) * (1.0 - alpha)))
    if k > n:  # too few calibration points for this alpha: the honest answer is "infinite"
        log.warning("conformal: n=%d too small for alpha=%.2f; interval is unbounded", n, alpha)
        return float("inf")
    return float(r[k - 1])


def fit_split_conformal(y_calib: NDArray[np.float64], yhat_calib: NDArray[np.float64],
                        alpha: float) -> float:
    return conformal_quantile(y_calib - yhat_calib, alpha)


def fit_mondrian_conformal(y_calib: NDArray[np.float64], yhat_calib: NDArray[np.float64],
                           bins_calib: NDArray[np.int_], alpha: float,
                           min_bin: int = 30) -> dict[int, float]:
    """One q_hat per similarity bin, falling back to the pooled q_hat for thin bins.

    A bin with 6 calibration molecules cannot support a 90% quantile; pretending
    otherwise produces confidently wrong intervals, so those bins borrow the global one.
    """
    resid = y_calib - yhat_calib
    pooled = conformal_quantile(resid, alpha)
    out: dict[int, float] = {-1: pooled}
    for b in np.unique(bins_calib):
        mask = bins_calib == b
        out[int(b)] = conformal_quantile(resid[mask], alpha) if mask.sum() >= min_bin else pooled
    return out


def apply_conformal(yhat: NDArray[np.float64], q_hat: float | dict[int, float],
                    alpha: float, bins: NDArray[np.int_] | None = None) -> Intervals:
    if isinstance(q_hat, dict):
        if bins is None:
            raise ValueError("Mondrian intervals need bin ids for the query molecules")
        q = np.array([q_hat.get(int(b), q_hat[-1]) for b in bins], dtype=np.float64)
    else:
        q = np.full(len(yhat), float(q_hat), dtype=np.float64)
    return Intervals(lower=yhat - q, upper=yhat + q, alpha=alpha, width=2.0 * q)


def coverage_report(y_true: NDArray[np.float64], iv: Intervals,
                    bins: NDArray[np.int_] | None = None) -> pd.DataFrame:
    """Did the intervals do what they promised? Overall and per bin."""
    inside = (y_true >= iv.lower) & (y_true <= iv.upper)
    rows = [{
        "bin": "all", "n": int(len(y_true)),
        "nominal_coverage": 1.0 - iv.alpha,
        "empirical_coverage": float(inside.mean()),
        "mean_width": iv.mean_width,
    }]
    if bins is not None:
        for b in np.unique(bins):
            m = bins == b
            rows.append({
                "bin": int(b), "n": int(m.sum()),
                "nominal_coverage": 1.0 - iv.alpha,
                "empirical_coverage": float(inside[m].mean()) if m.sum() else float("nan"),
                "mean_width": float(np.mean(iv.width[m])) if m.sum() else float("nan"),
            })
    return pd.DataFrame(rows)


def similarity_bins(sim: NDArray[np.float32], edges: list[float]) -> NDArray[np.int_]:
    """Bin molecules by how similar their nearest training neighbour is.

    Bin 0 is the most novel chemistry. These bins are the axis of both the applicability
    domain analysis and the Mondrian conformal quantiles.
    """
    return np.clip(np.digitize(sim, np.asarray(edges[1:-1], dtype=float)), 0,
                   len(edges) - 2).astype(np.int64)


def domain_verdict(max_sim: float, warn_below: float = 0.4, reject_below: float = 0.25) -> str:
    """Plain-language applicability-domain call, used by the demo app.

    The thresholds are conventions, not laws, and the app says so. Their justification
    is empirical and lives in `results/tables/error_by_similarity.csv`: error and
    interval width in this project's own data start climbing below ~0.4.
    """
    if max_sim < reject_below:
        return "out_of_domain"
    if max_sim < warn_below:
        return "borderline"
    return "in_domain"
