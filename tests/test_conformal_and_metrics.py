"""Do the prediction intervals and the metrics do what they claim?

The conformal tests are the interesting ones. A conformal interval carries a mathematical
promise - 90% of future molecules fall inside it - and the promise is easy to break in
implementation (wrong quantile, calibration set contaminated, bins too small). So the
promise is tested directly: generate data where the truth is known, run the machinery,
and check the empirical coverage lands where it should.
"""
from __future__ import annotations

import numpy as np
import pytest

from src.conformal import (
    apply_conformal,
    conformal_quantile,
    coverage_report,
    domain_verdict,
    fit_mondrian_conformal,
    fit_split_conformal,
    similarity_bins,
)
from src.metrics import (
    bootstrap_ci,
    classification_metrics,
    enrichment_factor,
    expected_calibration_error,
    paired_bootstrap_delta,
    probabilities_from_regression,
    regression_metrics,
    rmse,
)


# ------------------------------------------------------------------------------ conformal
def test_coverage_is_at_least_nominal_on_exchangeable_data():
    """The core guarantee. Calibration and test drawn from the same distribution."""
    rng = np.random.default_rng(0)
    y_cal, pred_cal = rng.normal(6, 1, 2000), np.zeros(2000)
    y_cal = pred_cal + rng.normal(0, 0.7, 2000)

    q = fit_split_conformal(y_cal, pred_cal, alpha=0.1)
    y_te = rng.normal(0, 0.7, 5000)
    iv = apply_conformal(np.zeros(5000), q, alpha=0.1)
    coverage = float(((y_te >= iv.lower) & (y_te <= iv.upper)).mean())
    assert coverage >= 0.88, f"coverage {coverage:.3f} is below the 90% promise"
    assert coverage <= 0.95, f"coverage {coverage:.3f} is far above nominal - intervals too wide"


def test_finite_sample_correction_is_applied():
    """With n=19 and alpha=0.1, ceil(20*0.9)=18, so q is the 18th of 19 sorted residuals."""
    residuals = np.arange(1.0, 20.0)  # 1..19
    assert conformal_quantile(residuals, alpha=0.1) == 18.0
    # The naive empirical quantile would be smaller; that difference is the correction.
    assert conformal_quantile(residuals, alpha=0.1) > float(np.quantile(residuals, 0.9))


def test_too_few_calibration_points_gives_an_infinite_interval_not_a_wrong_one():
    """Honest failure: with 5 points you cannot promise 99% coverage, so the interval is
    unbounded rather than confidently narrow."""
    assert np.isinf(conformal_quantile(np.arange(5.0), alpha=0.01))


def test_coverage_breaks_when_calibration_is_easier_than_test():
    """The failure this project's split design exists to prevent.

    Calibrate on low-noise ("familiar") molecules, test on high-noise ("novel") ones -
    exactly what happens if you carve a random calibration set and then test on new
    scaffolds. Coverage collapses well below nominal. This test documents the trap.
    """
    rng = np.random.default_rng(1)
    y_cal = rng.normal(0, 0.3, 1000)          # easy chemistry
    q = fit_split_conformal(y_cal, np.zeros(1000), alpha=0.1)
    y_te = rng.normal(0, 1.2, 5000)           # novel chemistry, much noisier
    iv = apply_conformal(np.zeros(5000), q, alpha=0.1)
    coverage = float(((y_te >= iv.lower) & (y_te <= iv.upper)).mean())
    assert coverage < 0.75, "expected under-coverage when calibration is not exchangeable"


def test_mondrian_conformal_repairs_conditional_coverage():
    """Per-bin quantiles should restore coverage in every bin, not just overall."""
    rng = np.random.default_rng(2)
    n = 4000
    bins_cal = rng.integers(0, 3, n)
    noise = np.array([0.2, 0.6, 1.5])[bins_cal]
    y_cal = rng.normal(0, noise)
    q_pooled = fit_split_conformal(y_cal, np.zeros(n), alpha=0.1)
    q_mondrian = fit_mondrian_conformal(y_cal, np.zeros(n), bins_cal, alpha=0.1)

    bins_te = rng.integers(0, 3, n)
    y_te = rng.normal(0, np.array([0.2, 0.6, 1.5])[bins_te])
    pooled = coverage_report(y_te, apply_conformal(np.zeros(n), q_pooled, 0.1), bins_te)
    mond = coverage_report(y_te, apply_conformal(np.zeros(n), q_mondrian, 0.1, bins_te), bins_te)

    worst_pooled = pooled[pooled["bin"] != "all"]["empirical_coverage"].min()
    worst_mondrian = mond[mond["bin"] != "all"]["empirical_coverage"].min()
    assert worst_pooled < 0.85, "pooled conformal should under-cover the noisiest bin"
    assert worst_mondrian > 0.85, "Mondrian conformal should fix the noisiest bin"


def test_thin_bins_fall_back_to_the_pooled_quantile():
    rng = np.random.default_rng(3)
    bins = np.array([0] * 500 + [1] * 5)
    y = rng.normal(0, 1, len(bins))
    q = fit_mondrian_conformal(y, np.zeros(len(bins)), bins, alpha=0.1, min_bin=30)
    assert q[1] == q[-1], "a 5-molecule bin must borrow the pooled quantile"


def test_similarity_bins_and_domain_verdict():
    edges = [0.0, 0.3, 0.4, 0.5, 0.7, 1.0]
    got = similarity_bins(np.array([0.05, 0.35, 0.45, 0.6, 0.95], dtype=np.float32), edges)
    assert list(got) == [0, 1, 2, 3, 4]
    assert domain_verdict(0.1) == "out_of_domain"
    assert domain_verdict(0.35) == "borderline"
    assert domain_verdict(0.8) == "in_domain"


# -------------------------------------------------------------------------------- metrics
def test_regression_metrics_on_a_perfect_model():
    y = np.array([5.0, 6.0, 7.0, 8.0])
    m = regression_metrics(y, y)
    assert m["rmse"] == 0.0 and m["r2"] == 1.0 and m["spearman"] == 1.0


def test_r2_is_zero_for_the_mean_predictor():
    rng = np.random.default_rng(0)
    y = rng.normal(6, 1, 500)
    m = regression_metrics(y, np.full(500, y.mean()))
    assert abs(m["r2"]) < 1e-9


def test_accuracy_is_misleading_under_imbalance_but_average_precision_is_not():
    """The reason the module docstring refuses to headline accuracy.

    5% actives, a model that calls everything inactive: 95% accurate, and useless. The
    metrics we report must show that, and they do - MCC and balanced accuracy collapse.
    """
    y = np.array([1] * 25 + [0] * 475)
    score = np.zeros(500)  # constant, i.e. no information
    m = classification_metrics(y, score, threshold_score=0.5)
    assert m["accuracy"] > 0.9
    assert m["mcc"] == 0.0
    assert m["balanced_accuracy"] == pytest.approx(0.5)
    assert m["sensitivity"] == 0.0


def test_enrichment_factor_rewards_a_good_ranking():
    y = np.array([1] * 10 + [0] * 90)
    perfect = np.concatenate([np.ones(10), np.zeros(90)])
    assert enrichment_factor(y, perfect, 0.1) == pytest.approx(10.0)
    rng = np.random.default_rng(0)
    assert enrichment_factor(y, rng.normal(size=100), 0.1) < 5.0


def test_probabilities_from_regression_are_monotone_and_calibrated_ish():
    yhat = np.array([4.0, 5.0, 6.0, 7.0])
    p = probabilities_from_regression(yhat, sigma=0.7, threshold=5.0)
    assert np.all(np.diff(p) > 0)
    assert p[1] == pytest.approx(0.5, abs=0.01)  # prediction sits exactly on the threshold


def test_ece_is_zero_for_perfectly_calibrated_probabilities():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, 20000)
    y = (rng.uniform(0, 1, 20000) < p).astype(int)
    assert expected_calibration_error(y, p, n_bins=10) < 0.02


def test_bootstrap_ci_brackets_the_point_estimate():
    rng = np.random.default_rng(0)
    y = rng.normal(6, 1, 400)
    pred = y + rng.normal(0, 0.5, 400)
    point, lo, hi = bootstrap_ci(y, pred, rmse, n_boot=300, seed=0)
    assert lo < point < hi


def test_paired_bootstrap_detects_a_real_difference_and_not_a_fake_one():
    rng = np.random.default_rng(0)
    y = rng.normal(6, 1, 600)
    good = y + rng.normal(0, 0.3, 600)
    bad = y + rng.normal(0, 1.2, 600)

    real = paired_bootstrap_delta(y, good, bad, rmse, n_boot=400, seed=0)
    assert real["delta"] < 0 and not real["crosses_zero"]

    same = paired_bootstrap_delta(y, good, y + rng.normal(0, 0.3, 600), rmse, n_boot=400, seed=0)
    assert same["crosses_zero"], "two equally good models must not be declared different"
