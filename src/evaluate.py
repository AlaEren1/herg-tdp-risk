"""The harness: fit every model on every split, then report honestly.

What happens for one (split, model) pair, in order:

  1. fit on TRAIN only. Nothing has touched CALIB or TEST.
  2. predict CALIB. Its residuals give the conformal quantile q_hat - both a single
     pooled one and one per similarity bin (Mondrian) - and the sigma used to turn
     regression output into a probability.
  3. predict TEST. Metrics, prediction intervals, empirical coverage, error stratified
     by nearest-neighbour similarity to TRAIN.
  4. the classification view: threshold the true pIC50 at the pre-registered cut and
     score the ranking. Repeated over a small threshold sweep so the reader can see how
     much the headline depends on where the line was drawn.

Everything is paired: all models see identical splits, so model-vs-model differences can
be tested with a paired bootstrap instead of by eyeballing two overlapping CIs.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from .conformal import (
    apply_conformal,
    coverage_report,
    fit_mondrian_conformal,
    fit_split_conformal,
    similarity_bins,
)
from .features import FeatureMatrix, nearest_neighbour_similarity
from .metrics import (
    calibration_table,
    classification_metrics,
    error_by_similarity,
    bootstrap_ci,
    paired_bootstrap_delta,
    probabilities_from_regression,
    regression_metrics,
    rmse,
    spearman,
)
from .models import build_models
from .splits import Split

log = logging.getLogger(__name__)


@dataclass
class ModelResult:
    protocol: str
    seed: int
    model: str
    fit_seconds: float
    regression: dict[str, float]
    conformal: pd.DataFrame
    classification: list[dict[str, float]]
    calibration: pd.DataFrame
    error_by_similarity: pd.DataFrame
    test_predictions: pd.DataFrame
    extra: dict[str, float] = field(default_factory=dict)


def _sim_to_train(features: FeatureMatrix, idx: NDArray[np.int_],
                  train_idx: NDArray[np.int_]) -> NDArray[np.float32]:
    return nearest_neighbour_similarity(
        [features.bitvects[i] for i in idx], [features.bitvects[i] for i in train_idx]
    )


def run_split(split: Split, features: FeatureMatrix, y: NDArray[np.float64],
              meta: pd.DataFrame, cfg: dict) -> list[ModelResult]:
    ev = cfg["evaluation"]
    alpha = ev["conformal_alpha"]
    edges = list(ev["similarity_bins"])

    tr, cal, te = split.train_idx, split.calib_idx, split.test_idx
    Xtr, Xcal, Xte = features.subset(tr), features.subset(cal), features.subset(te)
    ytr, ycal, yte = y[tr], y[cal], y[te]

    # Similarity to the training set: the axis for the applicability domain and for the
    # Mondrian conformal bins. Computed once per split, shared by every model.
    sim_cal = _sim_to_train(features, cal, tr)
    sim_te = _sim_to_train(features, te, tr)
    bins_cal = similarity_bins(sim_cal, edges)
    bins_te = similarity_bins(sim_te, edges)

    results: list[ModelResult] = []
    for name, model in build_models(cfg, seed=split.seed).items():
        t0 = time.perf_counter()
        model.fit(Xtr, ytr)
        fit_s = time.perf_counter() - t0

        pred_cal = model.predict(Xcal)
        pred_te = model.predict(Xte)

        q_pooled = fit_split_conformal(ycal, pred_cal, alpha)
        q_mondrian = fit_mondrian_conformal(ycal, pred_cal, bins_cal, alpha)
        iv_pooled = apply_conformal(pred_te, q_pooled, alpha)
        iv_mondrian = apply_conformal(pred_te, q_mondrian, alpha, bins_te)

        cov = pd.concat([
            coverage_report(yte, iv_pooled, bins_te).assign(method="split_conformal"),
            coverage_report(yte, iv_mondrian, bins_te).assign(method="mondrian"),
        ], ignore_index=True)

        # sigma for probability estimates: the calibration residual SD, not the test one.
        sigma = float(np.std(ycal - pred_cal, ddof=1)) if len(ycal) > 2 else float("nan")

        cls_rows = []
        for thr in ev["threshold_sweep_pic50"]:
            y_bin = (yte >= thr).astype(int)
            probs = probabilities_from_regression(pred_te, sigma, thr)
            row = classification_metrics(y_bin, pred_te, threshold_score=thr,
                                         n_calibration_bins=ev["calibration_bins"],
                                         enrichment_frac=ev["enrichment_fraction"],
                                         probabilities=probs)
            row["threshold_pic50"] = thr
            row["threshold_um"] = round(10 ** (6 - thr), 3)
            cls_rows.append(row)

        primary_thr = ev["active_threshold_pic50"]
        calib_tbl = calibration_table(
            (yte >= primary_thr).astype(int),
            probabilities_from_regression(pred_te, sigma, primary_thr),
            n_bins=ev["calibration_bins"],
        )

        ebs = error_by_similarity(yte, pred_te, sim_te, bins_te, edges, widths=iv_mondrian.width)

        reg = regression_metrics(yte, pred_te)
        for metric_name, fn in (("rmse", rmse), ("spearman", spearman)):
            point, lo, hi = bootstrap_ci(yte, pred_te, fn, n_boot=ev["n_bootstrap"],
                                         seed=split.seed)
            reg[f"{metric_name}_lo"], reg[f"{metric_name}_hi"] = lo, hi

        results.append(ModelResult(
            protocol=split.protocol, seed=split.seed, model=name, fit_seconds=fit_s,
            regression=reg, conformal=cov, classification=cls_rows, calibration=calib_tbl,
            error_by_similarity=ebs,
            test_predictions=pd.DataFrame({
                "inchikey_skeleton": meta["inchikey_skeleton"].to_numpy()[te],
                "parent_smiles": meta["parent_smiles"].to_numpy()[te],
                "y_true": yte, "y_pred": pred_te,
                "lower": iv_mondrian.lower, "upper": iv_mondrian.upper,
                "nn_similarity_to_train": sim_te, "similarity_bin": bins_te,
            }),
            extra={"q_hat_pooled": q_pooled, "sigma_calib": sigma,
                   "n_train": len(tr), "n_calib": len(cal), "n_test": len(te),
                   "epochs_run": float(getattr(model, "epochs_run_", np.nan))},
        ))
        log.info("%-9s seed %d | %-14s rmse %.3f  spearman %.3f  (%.1fs)",
                 split.protocol, split.seed, name, reg["rmse"], reg["spearman"], fit_s)
    return results


def summarize(results: list[ModelResult]) -> pd.DataFrame:
    """One row per (protocol, seed, model): the regression table."""
    rows = []
    for r in results:
        row = {"protocol": r.protocol, "seed": r.seed, "model": r.model,
               "fit_seconds": round(r.fit_seconds, 2)}
        row.update({k: v for k, v in r.regression.items()})
        row.update({k: v for k, v in r.extra.items()})
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_across_seeds(table: pd.DataFrame) -> pd.DataFrame:
    """Mean +/- SD over seeds. One lucky split is not a result."""
    agg = table.groupby(["protocol", "model"]).agg(
        n_seeds=("seed", "nunique"),
        rmse_mean=("rmse", "mean"), rmse_sd=("rmse", "std"),
        mae_mean=("mae", "mean"),
        spearman_mean=("spearman", "mean"), spearman_sd=("spearman", "std"),
        r2_mean=("r2", "mean"),
        n_test=("n", "mean"),
        fit_seconds=("fit_seconds", "mean"),
    ).reset_index()
    return agg.round(4)


def classification_table(results: list[ModelResult]) -> pd.DataFrame:
    rows = []
    for r in results:
        for row in r.classification:
            rows.append({"protocol": r.protocol, "seed": r.seed, "model": r.model, **row})
    return pd.DataFrame(rows)


def conformal_table(results: list[ModelResult]) -> pd.DataFrame:
    return pd.concat(
        [r.conformal.assign(protocol=r.protocol, seed=r.seed, model=r.model) for r in results],
        ignore_index=True,
    )


def similarity_table(results: list[ModelResult]) -> pd.DataFrame:
    return pd.concat(
        [r.error_by_similarity.assign(protocol=r.protocol, seed=r.seed, model=r.model)
         for r in results],
        ignore_index=True,
    )


def model_comparisons(results: list[ModelResult], baseline: str, n_boot: int,
                      seed: int = 0) -> pd.DataFrame:
    """Paired bootstrap of RMSE differences against a named baseline model.

    Negative delta = the model beats the baseline (lower RMSE). If the CI crosses zero,
    the difference is not resolvable with this test set, and the table says so instead of
    letting a reader assume a 0.01 improvement is real.
    """
    rows = []
    by_split: dict[tuple[str, int], dict[str, ModelResult]] = {}
    for r in results:
        by_split.setdefault((r.protocol, r.seed), {})[r.model] = r
    for (protocol, s), models in by_split.items():
        if baseline not in models:
            continue
        base = models[baseline]
        for name, r in models.items():
            if name == baseline:
                continue
            d = paired_bootstrap_delta(
                r.test_predictions["y_true"].to_numpy(),
                r.test_predictions["y_pred"].to_numpy(),
                base.test_predictions["y_pred"].to_numpy(),
                rmse, n_boot=n_boot, seed=seed,
            )
            rows.append({"protocol": protocol, "seed": s, "model": name, "vs": baseline,
                         "delta_rmse": round(d["delta"], 4), "lo": round(d["lo"], 4),
                         "hi": round(d["hi"], 4),
                         "resolvable": not d["crosses_zero"]})
    return pd.DataFrame(rows)


def shuffled_label_control(split: Split, features: FeatureMatrix, y: NDArray[np.float64],
                           cfg: dict, model_name: str = "hist_gb") -> dict[str, float]:
    """Refit the strongest model on SHUFFLED labels. R^2 must collapse to ~0.

    This is the only positive evidence that the harness has no leakage. Asserting "there
    is no leakage" is a claim; shuffling the labels and watching the signal disappear is
    a measurement. If a model still scores well here, something in the pipeline is
    passing information from test rows into training - and every other number in the
    repo is void.
    """
    rng = np.random.default_rng(cfg["seed"] + 999)
    y_shuffled = y.copy()
    y_shuffled[split.train_idx] = rng.permutation(y[split.train_idx])

    sub_cfg = {**cfg, "models": {**cfg["models"], "enabled": [model_name]}}
    model = build_models(sub_cfg, seed=split.seed)[model_name]
    model.fit(features.subset(split.train_idx), y_shuffled[split.train_idx])
    pred = model.predict(features.subset(split.test_idx))
    m = regression_metrics(y[split.test_idx], pred)
    return {"protocol": split.protocol, "seed": split.seed, "model": model_name,
            "rmse": m["rmse"], "r2": m["r2"], "spearman": m["spearman"], "n": m["n"]}
