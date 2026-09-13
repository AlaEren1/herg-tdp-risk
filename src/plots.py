"""Figures. Every one of them is generated from the result tables, never hand-drawn.

The noise floor is drawn on every error plot, because a model that is within measurement
noise of the data has hit the ceiling of what this dataset can support, and a reader
should see that at a glance rather than infer it from a table.
"""
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display on a CI runner or a headless laptop session
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

log = logging.getLogger(__name__)

PALETTE = {
    "global_mean": "#9aa0a6",
    "physchem_ridge": "#e8710a",
    "knn_tanimoto": "#1a73e8",
    "random_forest": "#0f9d58",
    "hist_gb": "#7b1fa2",
    "mlp": "#d81b60",
}


def _save(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    log.info("figure -> %s", path.name)
    return path


def model_comparison(summary: pd.DataFrame, noise_floor: float, out: Path) -> Path:
    """RMSE per model per split protocol, with the experimental noise floor as a line."""
    protocols = list(dict.fromkeys(summary["protocol"]))
    models = [m for m in PALETTE if m in set(summary["model"])]
    fig, ax = plt.subplots(figsize=(1.6 + 1.9 * len(protocols), 4.2))
    width = 0.8 / max(len(models), 1)
    x = np.arange(len(protocols))
    for i, model in enumerate(models):
        sub = summary[summary["model"] == model].set_index("protocol")
        vals = [sub["rmse_mean"].get(p, np.nan) for p in protocols]
        errs = [np.nan_to_num(sub["rmse_sd"].get(p, 0.0)) for p in protocols]
        ax.bar(x + i * width - 0.4 + width / 2, vals, width, yerr=errs, capsize=3,
               label=model, color=PALETTE[model], edgecolor="white", linewidth=0.6)
    if np.isfinite(noise_floor):
        ax.axhline(noise_floor, color="#202124", ls="--", lw=1.4)
        ax.text(len(protocols) - 0.45, noise_floor, f"  experimental noise floor ({noise_floor:.2f})",
                va="bottom", ha="right", fontsize=8.5, color="#202124")
    ax.set_xticks(x, protocols)
    ax.set_ylabel("test RMSE (pIC50 units)   lower is better")
    ax.set_title("Does the complicated model beat the simple one?", loc="left", fontsize=11)
    ax.legend(fontsize=8, ncols=3, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    return _save(fig, out)


def parity(preds: pd.DataFrame, model: str, protocol: str, noise_floor: float, out: Path) -> Path:
    """Predicted vs measured, coloured by how similar the molecule is to training data."""
    fig, ax = plt.subplots(figsize=(5.0, 4.6))
    sc = ax.scatter(preds["y_true"], preds["y_pred"], c=preds["nn_similarity_to_train"],
                    cmap="viridis", s=12, alpha=0.75, vmin=0, vmax=1)
    lims = [min(preds["y_true"].min(), preds["y_pred"].min()) - 0.3,
            max(preds["y_true"].max(), preds["y_pred"].max()) + 0.3]
    ax.plot(lims, lims, color="#202124", lw=1)
    if np.isfinite(noise_floor):
        ax.fill_between(lims, [v - noise_floor for v in lims], [v + noise_floor for v in lims],
                        color="#202124", alpha=0.08, lw=0,
                        label=f"+/- experimental noise ({noise_floor:.2f})")
        ax.legend(fontsize=8, frameon=False, loc="upper left")
    ax.set_xlim(lims), ax.set_ylim(lims)
    ax.set_xlabel("measured pIC50"), ax.set_ylabel("predicted pIC50")
    ax.set_title(f"{model} on the {protocol} split", loc="left", fontsize=11)
    fig.colorbar(sc, ax=ax, label="Tanimoto to nearest training molecule")
    ax.spines[["top", "right"]].set_visible(False)
    return _save(fig, out)


def error_vs_similarity(table: pd.DataFrame, model: str, protocol: str, out: Path) -> Path:
    """The applicability-domain figure: error and interval width vs novelty."""
    sub = (table[(table["model"] == model) & (table["protocol"] == protocol)]
           .groupby("similarity_range", as_index=False)
           .agg(rmse=("rmse", "mean"), n=("n", "sum"),
                width=("mean_interval_width", "mean")))
    fig, ax = plt.subplots(figsize=(5.6, 4.0))
    x = np.arange(len(sub))
    ax.bar(x, sub["rmse"], 0.6, color="#1a73e8", label="RMSE", edgecolor="white")
    if "width" in sub and sub["width"].notna().any():
        ax.plot(x, sub["width"], "o--", color="#d81b60", lw=1.4, label="90% interval width")
    for xi, n in zip(x, sub["n"]):
        ax.text(xi, 0.02, f"n={int(n)}", ha="center", va="bottom", fontsize=8, color="white")
    ax.set_xticks(x, sub["similarity_range"], fontsize=9)
    ax.set_xlabel("Tanimoto similarity to the nearest training molecule")
    ax.set_ylabel("pIC50 units")
    ax.set_title("Predictions get worse - and intervals wider - on novel chemistry",
                 loc="left", fontsize=11)
    ax.legend(fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    return _save(fig, out)


def coverage(table: pd.DataFrame, model: str, protocol: str, out: Path) -> Path:
    """Did the 90% intervals actually cover 90%? Pooled vs Mondrian, per similarity bin."""
    sub = table[(table["model"] == model) & (table["protocol"] == protocol)
                & (table["bin"] != "all")]
    if sub.empty:
        return out
    fig, ax = plt.subplots(figsize=(5.6, 4.0))
    for method, colour in (("split_conformal", "#9aa0a6"), ("mondrian", "#0f9d58")):
        s = sub[sub["method"] == method].groupby("bin", as_index=False)["empirical_coverage"].mean()
        ax.plot(s["bin"], s["empirical_coverage"], "o-", color=colour, label=method, lw=1.6)
    nominal = float(sub["nominal_coverage"].iloc[0])
    ax.axhline(nominal, color="#202124", ls="--", lw=1.2, label=f"nominal ({nominal:.0%})")
    ax.set_xlabel("similarity bin (0 = most novel chemistry)")
    ax.set_ylabel("empirical coverage")
    ax.set_ylim(0, 1.02)
    ax.set_title("Marginal coverage can hide conditional failure", loc="left", fontsize=11)
    ax.legend(fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    return _save(fig, out)


def calibration(table: pd.DataFrame, out: Path, title: str) -> Path:
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    ax.plot([0, 1], [0, 1], ls="--", color="#202124", lw=1, label="perfect")
    ax.plot(table["mean_predicted"], table["observed_rate"], "o-", color="#7b1fa2", lw=1.6,
            label="model")
    ax.set_xlabel("predicted P(hERG active)"), ax.set_ylabel("observed fraction active")
    ax.set_title(title, loc="left", fontsize=11)
    ax.legend(fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    return _save(fig, out)


def assay_offset(paired: pd.DataFrame, out: Path) -> Path:
    """Bland-Altman: the systematic offset between IC50 and Ki/Kd for the same compounds.

    This is the evidence behind the decision not to pool them into one target.
    """
    if paired.empty:
        return out
    fig, ax = plt.subplots(figsize=(5.4, 4.0))
    ax.scatter(paired["mean_of_pair"], paired["difference"], s=14, alpha=0.6, color="#e8710a")
    md = float(paired["difference"].mean())
    sd = float(paired["difference"].std(ddof=1))
    ax.axhline(md, color="#202124", lw=1.3, label=f"mean difference {md:+.2f}")
    for k in (-1.96, 1.96):
        ax.axhline(md + k * sd, color="#202124", ls="--", lw=1,
                   label="95% limits of agreement" if k > 0 else None)
    ax.axhline(0, color="#9aa0a6", lw=0.8)
    ax.set_xlabel("mean of the pair (pIC50 / pKi)")
    ax.set_ylabel("pIC50 minus pKi/pKd")
    ax.set_title(f"IC50 and Ki are not interchangeable (n={len(paired)} compounds)",
                 loc="left", fontsize=11)
    ax.legend(fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    return _save(fig, out)


def cipa_ranking(df: pd.DataFrame, score_col: str, risk_order: list[str], out: Path,
                 title: str, ylabel: str) -> Path:
    """Per-drug scores grouped by clinical TdP risk category, with the drugs named.

    Naming them is the point: the interesting part of this figure is which specific
    drugs sit in the wrong group and why (verapamil, ranolazine, sotalol).
    """
    sub = df[df[score_col].notna()].copy()
    if sub.empty:
        return out
    colours = {"low": "#0f9d58", "intermediate": "#e8710a", "high": "#d93025"}
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    rng = np.random.default_rng(0)
    for i, cat in enumerate(risk_order):
        s = sub[sub["tdp_category"].str.lower() == cat]
        if s.empty:
            continue
        x = i + rng.uniform(-0.16, 0.16, len(s))
        ax.scatter(x, s[score_col], s=44, color=colours.get(cat, "#1a73e8"),
                   edgecolor="white", zorder=3)
        for xi, yi, name in zip(x, s[score_col], s["drug"]):
            ax.annotate(name, (xi, yi), textcoords="offset points", xytext=(6, 0),
                        fontsize=7.2, va="center", color="#3c4043")
        ax.hlines(s[score_col].median(), i - 0.28, i + 0.28, color="#202124", lw=1.6, zorder=2)
    ax.set_xticks(range(len(risk_order)), [c.capitalize() for c in risk_order])
    ax.set_xlabel("clinical TdP risk category (CiPA)")
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    return _save(fig, out)


def shuffled_control(real: pd.DataFrame, shuffled: pd.DataFrame, out: Path) -> Path:
    """Real vs shuffled-label R^2. The shuffled bars must sit at zero."""
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    protocols = list(dict.fromkeys(real["protocol"]))
    x = np.arange(len(protocols))
    r = [real[real["protocol"] == p]["r2"].mean() for p in protocols]
    s = [shuffled[shuffled["protocol"] == p]["r2"].mean() for p in protocols]
    ax.bar(x - 0.2, r, 0.4, label="real labels", color="#0f9d58", edgecolor="white")
    ax.bar(x + 0.2, s, 0.4, label="shuffled labels", color="#9aa0a6", edgecolor="white")
    ax.axhline(0, color="#202124", lw=1)
    ax.set_xticks(x, protocols)
    ax.set_ylabel("test R^2")
    ax.set_title("Negative control: shuffle the labels, the signal must vanish",
                 loc="left", fontsize=11)
    ax.legend(fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    return _save(fig, out)
