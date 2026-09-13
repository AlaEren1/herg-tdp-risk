"""One command, one set of results.

    python -m src.run_pipeline --quick        # smoke run on a subsample (~2 min)
    python -m src.run_pipeline                # the full run reported in docs/REPORT.md
    python -m src.run_pipeline --refresh-data # re-pull ChEMBL (new release = new numbers)

Everything written under results/ is generated here: no number in the report is typed by
hand. `results/run_info.json` records the config, the seed, the git commit, the package
versions and the ChEMBL release, so any table can be traced back to the run that made it.
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import plots
from .chembl import download_activities
from .cipa import (
    exclude_cipa_neighbourhood,
    load_reference,
    per_drug_table,
    rank_against_risk,
    safety_margin_log,
)
from .config import load_config, paths, set_seeds, write_run_info
from .conformal import apply_conformal, fit_mondrian_conformal, similarity_bins
from .curate import assay_technology_offset, curate
from .evaluate import (
    classification_table,
    conformal_table,
    model_comparisons,
    run_split,
    shuffled_label_control,
    similarity_table,
    summarize,
    summarize_across_seeds,
)
from .features import featurize, murcko_scaffold, nearest_neighbour_similarity, topk_tanimoto
from .models import build_models
from .splits import audit_split, build_splits, scaffold_split

log = logging.getLogger("pipeline")


def _quick(cfg: dict) -> dict:
    """Shrink everything so the whole pipeline runs end to end in a couple of minutes.

    A smoke mode that exercises every stage is what keeps a project like this
    maintainable: you find the bug in the CiPA stage without waiting for the full run.
    """
    cfg = json.loads(json.dumps({k: v for k, v in cfg.items() if not k.startswith("_")}))
    cfg["splits"]["n_seeds"] = 1
    cfg["models"]["enabled"] = ["global_mean", "physchem_ridge", "knn_tanimoto", "hist_gb", "mlp"]
    cfg["models"]["hist_gb"]["max_iter"] = 120
    cfg["models"]["mlp"]["max_epochs"] = 12
    cfg["models"]["mlp"]["patience"] = 4
    cfg["evaluation"]["n_bootstrap"] = 100
    cfg["cipa"]["analogue_tanimoto_sweep"] = [1.0, 0.6]
    cfg["_quick_subsample"] = 900
    return cfg


def _load_dataset(cfg: dict, refresh: bool) -> tuple[pd.DataFrame, pd.DataFrame, dict, object]:
    raw, manifest = download_activities(cfg, force_refresh=refresh)
    compounds, censored, report, aux = curate(raw, cfg)

    p = paths(cfg)
    report.to_frame().to_csv(p.results / "tables" / "curation_waterfall.csv", index=False)
    (p.results / "tables" / "curation_notes.json").write_text(
        json.dumps(report.notes, indent=2, default=str), encoding="utf-8")
    compounds.to_parquet(p.processed / "herg_curated.parquet", index=False)
    censored.to_parquet(p.processed / "herg_censored.parquet", index=False)

    # Evidence for the "do not pool IC50 with Ki/Kd" decision, kept as a figure rather
    # than asserted in prose.
    offsets = aux["assay_offsets"]
    if len(offsets):
        offsets.to_csv(p.results / "tables" / "assay_technology_offset.csv", index=False)
        plots.assay_offset(offsets, p.results / "figures" / "assay_offset.png")
    return compounds, censored, report.notes, manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="subsample + tiny models: a smoke run")
    ap.add_argument("--refresh-data", action="store_true", help="re-download from ChEMBL")
    ap.add_argument("--skip-cipa", action="store_true", help="stop after the model evaluation")
    ap.add_argument("--config", default=None)
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s",
                        datefmt="%H:%M:%S")
    t_start = time.perf_counter()

    cfg_full = load_config(args.config)
    p = paths(cfg_full).ensure()
    cfg = {**_quick(cfg_full), "_paths": p, "_config_path": cfg_full["_config_path"]} if args.quick \
        else cfg_full
    set_seeds(cfg["seed"])
    log.info("run mode: %s | seed %d", "QUICK" if args.quick else "FULL", cfg["seed"])

    # ---------------------------------------------------------------- data
    compounds, censored, notes, manifest = _load_dataset(cfg, args.refresh_data)
    noise_floor = float(notes.get("noise_floor", {}).get("implied_rmse_floor", float("nan")))
    log.info("curated %d compounds (%d censored-only). experimental noise floor: %.3f pIC50 units",
             len(compounds), len(censored), noise_floor)

    if cfg.get("_quick_subsample"):
        compounds = compounds.sample(n=min(cfg["_quick_subsample"], len(compounds)),
                                     random_state=cfg["seed"]).reset_index(drop=True)
        log.info("quick mode: subsampled to %d compounds", len(compounds))

    # ------------------------------------------------------- featurisation
    features = featurize(compounds["parent_smiles"].tolist(), cfg)
    if len(features) != len(compounds):  # featurisation drops nothing post-curation, but check
        raise RuntimeError("featurisation lost rows; curation should have removed unparseable SMILES")
    y = compounds["pic50"].to_numpy(dtype=np.float64)
    compounds["scaffold"] = [murcko_scaffold(s) for s in compounds["parent_smiles"]]

    # -------------------------------------------------------------- splits
    splits = build_splits(compounds, compounds["scaffold"].tolist(), cfg)
    audits = [audit_split(s, compounds, features.bitvects,
                          compounds[cfg["splits"]["dedup_key"]].tolist(),
                          compounds["scaffold"].tolist()) for s in splits]
    audit_df = pd.DataFrame([a.as_row() for a in audits])
    audit_df.to_csv(p.results / "tables" / "split_audit.csv", index=False)
    log.info("split audit:\n%s", audit_df.to_string(index=False))

    # ------------------------------------------------------------ evaluate
    results = []
    for split in splits:
        results.extend(run_split(split, features, y, compounds, cfg))

    per_run = summarize(results)
    per_run.to_csv(p.results / "tables" / "metrics_per_run.csv", index=False)
    summary = summarize_across_seeds(per_run)
    summary["noise_floor_rmse"] = round(noise_floor, 4)
    summary.to_csv(p.results / "tables" / "metrics_summary.csv", index=False)
    log.info("headline table:\n%s", summary.to_string(index=False))

    classification_table(results).to_csv(p.results / "tables" / "classification.csv", index=False)
    conformal_table(results).to_csv(p.results / "tables" / "conformal_coverage.csv", index=False)
    sim_tbl = similarity_table(results)
    sim_tbl.to_csv(p.results / "tables" / "error_by_similarity.csv", index=False)
    comparisons = model_comparisons(results, baseline="knn_tanimoto",
                                    n_boot=cfg["evaluation"]["n_bootstrap"], seed=cfg["seed"])
    comparisons.to_csv(p.results / "tables" / "model_comparisons.csv", index=False)

    # ----------------------------------------------- negative control
    # The only positive evidence that the harness does not leak.
    strongest = "hist_gb" if "hist_gb" in cfg["models"]["enabled"] else cfg["models"]["enabled"][-1]
    shuffled = pd.DataFrame([shuffled_label_control(s, features, y, cfg, strongest)
                             for s in splits])
    shuffled.to_csv(p.results / "tables" / "shuffled_label_control.csv", index=False)
    log.info("shuffled-label control (R^2 must be ~0):\n%s", shuffled.to_string(index=False))

    # ------------------------------------------------------------ figures
    fig_dir = p.results / "figures"
    plots.model_comparison(summary, noise_floor, fig_dir / "model_comparison.png")
    primary = cfg["splits"]["primary"]
    best = (summary[summary["protocol"] == primary]
            .sort_values("rmse_mean").iloc[0]["model"])
    best_res = next(r for r in results if r.protocol == primary and r.model == best)
    plots.parity(best_res.test_predictions, best, primary, noise_floor, fig_dir / "parity.png")
    plots.error_vs_similarity(sim_tbl, best, primary, fig_dir / "error_by_similarity.png")
    plots.coverage(conformal_table(results), best, primary, fig_dir / "conformal_coverage.png")
    plots.calibration(best_res.calibration, fig_dir / "calibration.png",
                      f"{best}: are the probabilities honest?")
    plots.shuffled_control(per_run, shuffled, fig_dir / "shuffled_label_control.png")
    log.info("best model on the %s split: %s", primary, best)

    # --------------------------------------------- the clinical bridge
    cipa_summary = pd.DataFrame()
    if not args.skip_cipa:
        cipa_summary = run_cipa(cfg, compounds, features, y, best, noise_floor)

    write_run_info(cfg, extra={
        "chembl_manifest": manifest.__dict__ if hasattr(manifest, "__dict__") else str(manifest),
        "curation_notes": notes,
        "n_compounds_modelled": int(len(compounds)),
        "best_model_primary_split": best,
        "runtime_seconds": round(time.perf_counter() - t_start, 1),
        "quick_mode": bool(args.quick),
    })
    log.info("done in %.1f min. results in %s", (time.perf_counter() - t_start) / 60, p.results)
    if not cipa_summary.empty:
        log.info("CiPA ranking:\n%s", cipa_summary.to_string(index=False))
    return 0


def run_cipa(cfg: dict, compounds: pd.DataFrame, features, y: np.ndarray, best_model: str,
             noise_floor: float) -> pd.DataFrame:
    """Train on everything except the CiPA neighbourhood, then predict the 28 drugs."""
    p = paths(cfg)
    ref = load_reference(Path(cfg["_paths"].root) / cfg["cipa"]["reference_file"])
    ref_feat = featurize(ref["parent_smiles"].dropna().tolist(), cfg)
    ref = ref[ref["parent_smiles"].notna()].reset_index(drop=True)

    ranking_rows, exclusion_rows, per_drug_frames = [], [], []
    for radius in cfg["cipa"]["analogue_tanimoto_sweep"]:
        keep, rep = exclude_cipa_neighbourhood(
            compounds, ref, features.bitvects, ref_feat.bitvects, radius,
            cfg["cipa"]["drop_shared_scaffolds"], cfg["cipa"]["drop_shared_documents"])
        exclusion_rows.append(rep.as_row())
        idx = np.flatnonzero(keep)
        if len(idx) < 200:
            log.warning("radius %.2f leaves only %d training compounds; skipping", radius, len(idx))
            continue

        # A calibration slice is carved out by scaffold, so the CiPA predictions get
        # prediction intervals built the same honest way as the main evaluation.
        sub = compounds.iloc[idx].reset_index(drop=True)
        sub_feat = features.subset(idx)
        inner = scaffold_split(sub["scaffold"].tolist(), (0.85, 0.15, 0.0), cfg["seed"])
        model = build_models({**cfg, "models": {**cfg["models"], "enabled": [best_model]}},
                             seed=cfg["seed"])[best_model]
        model.fit(sub_feat.subset(inner.train_idx), y[idx][inner.train_idx])

        cal_pred = model.predict(sub_feat.subset(inner.calib_idx))
        cal_y = y[idx][inner.calib_idx]
        cal_sim = nearest_neighbour_similarity(
            [sub_feat.bitvects[i] for i in inner.calib_idx],
            [sub_feat.bitvects[i] for i in inner.train_idx])
        edges = list(cfg["evaluation"]["similarity_bins"])
        q = fit_mondrian_conformal(cal_y, cal_pred, similarity_bins(cal_sim, edges),
                                   cfg["evaluation"]["conformal_alpha"])

        pred = model.predict(ref_feat)
        ref_sim = nearest_neighbour_similarity(
            ref_feat.bitvects, [sub_feat.bitvects[i] for i in inner.train_idx])
        iv = apply_conformal(pred, q, cfg["evaluation"]["conformal_alpha"],
                             similarity_bins(ref_sim, edges))

        out = ref.copy()
        out["predicted_pic50"] = pred
        out["pred_lower"], out["pred_upper"] = iv.lower, iv.upper
        out["nn_similarity_to_train"] = ref_sim
        out["exclusion_radius"] = radius
        out["predicted_safety_margin_log"] = [
            safety_margin_log(pi, e) for pi, e in zip(pred, out["eftpc_nm"])]

        scores = ["predicted_pic50", "predicted_safety_margin_log"]
        rank = rank_against_risk(out, scores, cfg["cipa"]["risk_order"], seed=cfg["seed"])
        rank["exclusion_radius"] = radius
        rank["n_train_compounds"] = int(len(inner.train_idx))
        ranking_rows.append(rank)
        per_drug_frames.append(out)

    if not per_drug_frames:
        return pd.DataFrame()

    pd.DataFrame(exclusion_rows).to_csv(p.results / "tables" / "cipa_exclusion.csv", index=False)
    per_drug = pd.concat(per_drug_frames, ignore_index=True)
    per_drug.to_csv(p.results / "tables" / "cipa_per_drug.csv", index=False)
    ranking = pd.concat(ranking_rows, ignore_index=True)
    ranking.to_csv(p.results / "tables" / "cipa_ranking.csv", index=False)

    # Figures use the default radius: the honest headline, not the most flattering one.
    default_radius = cfg["cipa"]["analogue_tanimoto_default"]
    shown = per_drug[per_drug["exclusion_radius"] == default_radius]
    if shown.empty:
        shown = per_drug[per_drug["exclusion_radius"] == per_drug["exclusion_radius"].min()]
    order = cfg["cipa"]["risk_order"]
    fig_dir = p.results / "figures"
    plots.cipa_ranking(shown, "predicted_pic50", order, fig_dir / "cipa_potency.png",
                       "Predicted hERG potency vs clinical TdP risk",
                       "predicted pIC50 (higher = more potent block)")
    plots.cipa_ranking(shown, "predicted_safety_margin_log", order, fig_dir / "cipa_margin.png",
                       "Predicted safety margin (potency relative to exposure) vs TdP risk",
                       "log10(predicted IC50 / free Cmax)")

    per_drug_table(shown, ["predicted_pic50", "predicted_safety_margin_log",
                           "nn_similarity_to_train"]).to_csv(
        p.results / "tables" / "cipa_per_drug_default_radius.csv", index=False)

    _save_app_bundle(cfg, compounds, features, y, best_model)
    return ranking


def _save_app_bundle(cfg: dict, compounds: pd.DataFrame, features, y: np.ndarray,
                     best_model: str) -> Path:
    """Freeze the model the Streamlit demo serves, with everything it needs to be honest.

    The bundle carries the training SMILES and measured values so the app can show the
    nearest training neighbours next to any prediction - which is the difference between
    a demo that looks confident and one that tells the user when not to trust it.
    """
    p = paths(cfg)
    inner = scaffold_split(compounds["scaffold"].tolist(), (0.85, 0.15, 0.0), cfg["seed"])
    model = build_models({**cfg, "models": {**cfg["models"], "enabled": [best_model]}},
                         seed=cfg["seed"])[best_model]
    model.fit(features.subset(inner.train_idx), y[inner.train_idx])
    cal_pred = model.predict(features.subset(inner.calib_idx))
    cal_sim = nearest_neighbour_similarity(
        [features.bitvects[i] for i in inner.calib_idx],
        [features.bitvects[i] for i in inner.train_idx])
    edges = list(cfg["evaluation"]["similarity_bins"])
    q = fit_mondrian_conformal(y[inner.calib_idx], cal_pred, similarity_bins(cal_sim, edges),
                               cfg["evaluation"]["conformal_alpha"])
    bundle = {
        "model": model,
        "model_name": best_model,
        "q_hat": q,
        "alpha": cfg["evaluation"]["conformal_alpha"],
        "similarity_bins": edges,
        "features_cfg": cfg["features"],
        "train_smiles": [features.smiles[i] for i in inner.train_idx],
        "train_pic50": y[inner.train_idx],
        "train_chembl_ids": compounds["molecule_chembl_id"].to_numpy()[inner.train_idx],
        "active_threshold_pic50": cfg["evaluation"]["active_threshold_pic50"],
        "n_train": int(len(inner.train_idx)),
    }
    out = p.results / "model_bundle.joblib"
    joblib.dump(bundle, out, compress=3)
    log.info("app bundle -> %s (%.1f MB)", out.name, out.stat().st_size / 1e6)
    return out


if __name__ == "__main__":
    raise SystemExit(main())
