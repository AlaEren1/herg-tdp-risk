"""Turn the result CSVs into the markdown tables the report shows.

    python -m src.report_tables > docs/RESULTS.md

The point of this module is that no number in the report is typed by a human. If a table
in the report disagrees with `results/tables/`, the report is stale and regenerating it
fixes it - there is no third possibility where someone mistyped a digit.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

from .config import load_config, paths

pd.set_option("display.width", 200)


def _read(p: Path) -> pd.DataFrame:
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


def _md(df: pd.DataFrame) -> str:
    return df.to_markdown(index=False) if len(df) else "_(table not produced by this run)_"


MODEL_ORDER = ["global_mean", "physchem_ridge", "knn_tanimoto", "random_forest", "hist_gb", "mlp"]
MODEL_LABEL = {
    "global_mean": "Global mean (R² = 0 anchor)",
    "physchem_ridge": "Ridge on physicochemical descriptors",
    "knn_tanimoto": "Tanimoto k-NN (k=5)",
    "random_forest": "Random forest",
    "hist_gb": "Histogram gradient boosting",
    "mlp": "PyTorch MLP on fingerprints",
}


def headline(tables: Path, notes: dict) -> str:
    s = _read(tables / "metrics_summary.csv")
    if s.empty:
        return "_(no metrics table)_"
    s["order"] = s["model"].apply(lambda m: MODEL_ORDER.index(m) if m in MODEL_ORDER else 99)
    s = s.sort_values(["order", "protocol"])
    wide = s.pivot_table(index="model", columns="protocol", values="rmse_mean").reindex(MODEL_ORDER)
    sd = s.pivot_table(index="model", columns="protocol", values="rmse_sd").reindex(MODEL_ORDER)
    rho = s.pivot_table(index="model", columns="protocol", values="spearman_mean").reindex(MODEL_ORDER)

    def _sd(model: str, proto: str) -> float:
        # A protocol run at a single seed has no SD, and pandas drops that all-NaN
        # column from the pivot entirely - hence the lookup rather than direct indexing.
        if proto not in sd.columns or model not in sd.index:
            return float("nan")
        return sd.loc[model, proto]

    out = pd.DataFrame(index=wide.index)
    out.insert(0, "Model", [MODEL_LABEL.get(m, m) for m in wide.index])
    for proto in ("random", "scaffold", "temporal"):
        if proto in wide:
            out[f"RMSE ({proto})"] = [
                "n/a" if pd.isna(v) else
                f"{v:.3f}" + (f" ± {_sd(i, proto):.3f}" if pd.notna(_sd(i, proto)) else "")
                for i, v in wide[proto].items()
            ]
    for proto in ("random", "scaffold", "temporal"):
        if proto in rho:
            out[f"Spearman ({proto})"] = [
                "n/a" if pd.isna(v) else f"{v:.3f}" for v in rho[proto]
            ]
    floor = notes.get("noise_floor", {}).get("implied_rmse_floor")
    text = _md(out.reset_index(drop=True))
    if floor:
        text += (f"\n\n**Experimental noise floor: {floor:.3f} pIC50 units.** "
                 "No model trained on this data can beat it, because independent "
                 "measurements of the same compound disagree by that much.")
    return text


def split_difficulty(tables: Path) -> str:
    a = _read(tables / "split_audit.csv")
    if a.empty:
        return "_(no split audit)_"
    cols = {"protocol": "Protocol", "n_train": "Train", "n_calib": "Calib", "n_test": "Test",
            "median_nn_tanimoto": "Median NN Tanimoto (test→train)",
            "frac_nn_above_0.7": "Fraction with a neighbour > 0.7",
            "key_overlap": "Compound overlap (must be 0)"}
    g = (a.groupby("protocol", as_index=False)
         .agg({"n_train": "mean", "n_calib": "mean", "n_test": "mean",
               "median_nn_tanimoto": "mean", "frac_nn_above_0.7": "mean",
               "key_overlap": "max"}))
    g[["n_train", "n_calib", "n_test"]] = g[["n_train", "n_calib", "n_test"]].round(0).astype(int)
    g["median_nn_tanimoto"] = g["median_nn_tanimoto"].round(3)
    g["frac_nn_above_0.7"] = g["frac_nn_above_0.7"].round(3)
    return _md(g.rename(columns=cols)[list(cols.values())])


def comparisons(tables: Path) -> str:
    c = _read(tables / "model_comparisons.csv")
    if c.empty:
        return "_(no comparison table)_"
    # Averaging the CI bounds across seeds and then asking whether *every* seed resolved
    # the difference gives a table that contradicts itself ("CI crosses zero" printed
    # next to a CI that plainly does not). So report both, explicitly: the mean interval,
    # and in how many individual seeds the difference was resolvable.
    g = (c.groupby(["protocol", "model", "vs"], as_index=False)
         .agg(delta_rmse=("delta_rmse", "mean"), lo=("lo", "mean"), hi=("hi", "mean"),
              n_resolved=("resolvable", "sum"), n_seeds=("resolvable", "count")))
    g["Δ RMSE (95% CI), mean over seeds"] = [
        f"{r.delta_rmse:+.3f} ({r.lo:+.3f}, {r.hi:+.3f})" for r in g.itertuples()]
    g["Difference resolvable"] = [
        f"{int(r.n_resolved)}/{int(r.n_seeds)} seeds" + ("" if r.n_resolved == r.n_seeds
                                                         else "  ← not in every seed")
        for r in g.itertuples()]
    return _md(g[["protocol", "model", "vs", "Δ RMSE (95% CI), mean over seeds",
                  "Difference resolvable"]]
               .rename(columns={"protocol": "Split", "model": "Model", "vs": "Baseline"}))


def coverage(tables: Path) -> str:
    c = _read(tables / "conformal_coverage.csv")
    if c.empty:
        return "_(no coverage table)_"
    overall = c[c["bin"].astype(str) == "all"]
    g = (overall.groupby(["protocol", "method"], as_index=False)
         .agg(nominal=("nominal_coverage", "mean"),
              empirical=("empirical_coverage", "mean"),
              mean_width=("mean_width", "mean")))
    g["nominal"] = g["nominal"].round(2)
    g["empirical"] = g["empirical"].round(3)
    g["mean_width"] = g["mean_width"].round(3)
    return _md(g.rename(columns={"protocol": "Split", "method": "Method",
                                 "nominal": "Nominal", "empirical": "Empirical coverage",
                                 "mean_width": "Mean interval width (pIC50)"}))


def similarity(tables: Path) -> str:
    s = _read(tables / "error_by_similarity.csv")
    if s.empty:
        return "_(no similarity table)_"
    primary = s[s["protocol"] == "scaffold"] if "scaffold" in set(s["protocol"]) else s
    best = primary.groupby("model")["rmse"].mean().idxmin()
    g = (primary[primary["model"] == best]
         .groupby("similarity_range", as_index=False)
         .agg(n=("n", "sum"), rmse=("rmse", "mean"),
              width=("mean_interval_width", "mean")))
    g["rmse"] = g["rmse"].round(3)
    g["width"] = g["width"].round(3)
    return (f"Model: `{best}`, scaffold split.\n\n"
            + _md(g.rename(columns={"similarity_range": "Tanimoto to nearest training molecule",
                                    "n": "n", "rmse": "RMSE",
                                    "width": "Mean 90% interval width"})))


def classification(tables: Path) -> str:
    c = _read(tables / "classification.csv")
    if c.empty:
        return "_(no classification table)_"
    primary = c[c["protocol"] == "scaffold"] if "scaffold" in set(c["protocol"]) else c
    best = primary.groupby("model")["average_precision"].mean().idxmax()
    g = (primary[primary["model"] == best]
         .groupby("threshold_um", as_index=False)
         .agg(prevalence=("prevalence", "mean"), ap=("average_precision", "mean"),
              roc=("roc_auc", "mean"), sens=("sensitivity", "mean"),
              spec=("specificity", "mean"), ppv=("ppv", "mean"), mcc=("mcc", "mean"),
              acc=("accuracy", "mean"), ef=("enrichment_factor_top10pct", "mean"),
              brier=("brier", "mean"), ece=("ece", "mean")))
    for col in g.columns[1:]:
        g[col] = g[col].round(3)
    return (f"Model: `{best}`, scaffold split. Threshold sweep; 10 µM is the "
            "pre-registered primary cut.\n\n"
            + _md(g.rename(columns={
                "threshold_um": "Cut (µM)", "prevalence": "Prevalence (actives)",
                "ap": "Average precision", "roc": "ROC-AUC", "sens": "Sensitivity",
                "spec": "Specificity", "ppv": "PPV", "mcc": "MCC",
                "acc": "Accuracy (not a headline)", "ef": "Enrichment @10%",
                "brier": "Brier", "ece": "ECE"})))


def cipa(tables: Path) -> str:
    r = _read(tables / "cipa_ranking.csv")
    if r.empty:
        return "_(CiPA stage not run)_"
    label = {"predicted_pic50": "Predicted hERG potency (pIC50)",
             "predicted_safety_margin_log": "Predicted safety margin, log10(IC50 / free Cmax)"}
    r = r.copy()
    r["Score"] = r["score"].map(label).fillna(r["score"])
    r["Spearman vs risk (95% CI)"] = [
        f"{x.spearman:+.3f} ({x.spearman_lo:+.3f}, {x.spearman_hi:+.3f})" for x in r.itertuples()]
    r["AUC high vs rest (95% CI)"] = [
        f"{x.auc_high_vs_rest:.3f} ({x.auc_lo:.3f}, {x.auc_hi:.3f})" for x in r.itertuples()]
    out = r[["Score", "exclusion_radius", "n", "Spearman vs risk (95% CI)",
             "AUC high vs rest (95% CI)", "kruskal_p", "n_train_compounds"]]
    out = out.rename(columns={"exclusion_radius": "Analogue exclusion radius",
                              "n": "Drugs", "kruskal_p": "Kruskal-Wallis p",
                              "n_train_compounds": "Training compounds left"})
    out["Kruskal-Wallis p"] = out["Kruskal-Wallis p"].round(4)
    return _md(out)


def cipa_per_drug(tables: Path) -> str:
    d = _read(tables / "cipa_per_drug_default_radius.csv")
    if d.empty:
        return "_(not produced)_"
    d = d.copy()
    for c in d.columns:
        if d[c].dtype.kind == "f":
            d[c] = d[c].round(3)
    return _md(d.rename(columns={
        "drug": "Drug", "cipa_set": "CiPA set", "tdp_category": "Clinical TdP risk",
        "predicted_pic50": "Predicted pIC50",
        "predicted_safety_margin_log": "log10(IC50 / free Cmax)",
        "nn_similarity_to_train": "Tanimoto to nearest training molecule"}))


def waterfall(tables: Path) -> str:
    return _md(_read(tables / "curation_waterfall.csv").rename(columns={
        "step": "Step", "reason": "Why", "rows_in": "Rows in", "rows_out": "Rows out",
        "rows_dropped": "Dropped"}))


def shuffled(tables: Path) -> str:
    s = _read(tables / "shuffled_label_control.csv")
    real = _read(tables / "metrics_per_run.csv")
    if s.empty:
        return "_(control not run)_"
    g = s.groupby("protocol", as_index=False).agg(r2_shuffled=("r2", "mean"),
                                                  rmse_shuffled=("rmse", "mean"))
    if not real.empty:
        model = s["model"].iloc[0]
        rg = (real[real["model"] == model].groupby("protocol", as_index=False)
              .agg(r2_real=("r2", "mean"), rmse_real=("rmse", "mean")))
        g = g.merge(rg, on="protocol", how="left")
    for c in g.columns[1:]:
        g[c] = g[c].round(3)
    return _md(g.rename(columns={"protocol": "Split", "r2_real": "R² (real labels)",
                                 "r2_shuffled": "R² (shuffled labels)",
                                 "rmse_real": "RMSE (real)",
                                 "rmse_shuffled": "RMSE (shuffled)"}))


def main() -> int:
    cfg = load_config()
    p = paths(cfg)
    tables = p.results / "tables"
    notes_path = tables / "curation_notes.json"
    notes = json.loads(notes_path.read_text(encoding="utf-8")) if notes_path.exists() else {}
    info_path = p.results / "run_info.json"
    info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {}

    sections = [
        ("Run provenance", f"""
- ChEMBL release: `{info.get('chembl_manifest', {}).get('chembl_release', 'n/a')}`
  (retrieved {info.get('chembl_manifest', {}).get('retrieved_at_utc', 'n/a')})
- Raw activity rows: {info.get('chembl_manifest', {}).get('n_rows', 'n/a')}
- Compounds modelled: {info.get('n_compounds_modelled', 'n/a')}
- Seed: {info.get('seed', 'n/a')} · runtime {info.get('runtime_seconds', 'n/a')} s
- Git commit: `{info.get('git_commit', 'n/a')}`
"""),
        ("Curation waterfall", waterfall(tables)),
        ("Negative control: shuffled labels", shuffled(tables)),
        ("How hard is each split?", split_difficulty(tables)),
        ("Headline: regression performance", headline(tables, notes)),
        ("Is the difference real? Paired bootstrap vs the k-NN baseline", comparisons(tables)),
        ("Do the 90% prediction intervals cover 90%?", coverage(tables)),
        ("Applicability domain: error vs similarity to training data", similarity(tables)),
        ("Classification view, with the threshold sweep", classification(tables)),
        ("The clinical question: does the prediction rank TdP risk?", cipa(tables)),
        ("Per-drug CiPA predictions", cipa_per_drug(tables)),
    ]
    print("# Generated results\n")
    print("_Every table here is produced by `python -m src.report_tables` from the CSVs in "
          "`results/tables/`. Nothing is typed by hand._\n")
    for title, body in sections:
        print(f"## {title}\n\n{body}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
