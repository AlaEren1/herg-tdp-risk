"""From 40,000 raw ChEMBL rows to one honest row per compound.

Public bioactivity data is not a dataset; it is a pile of measurements made by different
labs, with different assays, in different units, some of them wrong. Curation is where
this project either earns its numbers or quietly invents them. Every rule below is
recorded in a waterfall table (`results/tables/curation_waterfall.csv`) with an
accounting invariant - rows_in == rows_out + rows_dropped at every single step - so a
reader can see exactly how 40k became ~10k and disagree with any one decision.

Decisions worth arguing about, and the argument:

1. IC50 only for the regression target. Ki and Kd come from radioligand binding, IC50
   from functional patch-clamp or flux assays. They measure related but different things
   and carry systematic offsets of roughly half a log unit. Pooling them would add rows
   and add bias. They are kept aside to *measure* that offset (Bland-Altman figure).

2. Censored values (">30000 nM") are kept, not dropped. A ">" record is a confident
   statement that the compound is inactive. It has no exact pIC50, so it cannot enter a
   regression target - inventing 30000 as a number would be fabrication - but at a 10 uM
   classification threshold it is a perfectly good negative. So: excluded from the
   regression set, used in the classification view, and flagged either way.

3. Replicates are aggregated by median, not mean. One transcription error in one paper
   should not move a compound by two log units.

4. The spread between independent measurements of the same compound is the
   EXPERIMENTAL NOISE FLOOR. It is the single most important number in this repo: no
   model can beat it, so a model whose error approaches it has hit the data ceiling, not
   a modelling ceiling. It is printed in every results table and drawn on every error
   plot. (Kalliokoski et al. 2013 found ~0.6-0.7 log units for heterogeneous public
   IC50 data; this pipeline measures it for its own data rather than quoting theirs.)
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from .standardize import standardize_frame

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class CurationStep:
    name: str
    reason: str
    rows_in: int
    rows_out: int

    @property
    def rows_dropped(self) -> int:
        return self.rows_in - self.rows_out


@dataclass
class CurationReport:
    """The waterfall. `assert_accounting` is what makes it trustworthy."""

    steps: list[CurationStep] = field(default_factory=list)
    notes: dict[str, Any] = field(default_factory=dict)

    def add(self, name: str, reason: str, rows_in: int, rows_out: int) -> None:
        self.steps.append(CurationStep(name, reason, rows_in, rows_out))
        log.info("curate | %-28s %6d -> %6d (-%d)", name, rows_in, rows_out, rows_in - rows_out)

    def assert_accounting(self) -> None:
        for i, s in enumerate(self.steps):
            if s.rows_out > s.rows_in:
                raise AssertionError(f"step {s.name} produced more rows than it received")
            if i and s.rows_in != self.steps[i - 1].rows_out:
                raise AssertionError(
                    f"waterfall broken at {s.name}: {s.rows_in} in, previous step "
                    f"emitted {self.steps[i - 1].rows_out}"
                )

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            [{"step": s.name, "reason": s.reason, "rows_in": s.rows_in,
              "rows_out": s.rows_out, "rows_dropped": s.rows_dropped} for s in self.steps]
        )


@dataclass(frozen=True)
class NoiseFloor:
    """Disagreement between independent measurements of the same compound."""

    n_compounds_with_replicates: int
    n_measurements_in_those: int
    pooled_sd_log: float          # SD within compound, pooled across compounds
    median_abs_deviation: float
    p95_spread_log: float
    implied_rmse_floor: float     # what a perfect model would still score, in pIC50 units

    def as_dict(self) -> dict[str, float | int]:
        return {
            "n_compounds_with_replicates": self.n_compounds_with_replicates,
            "n_measurements_in_those": self.n_measurements_in_those,
            "pooled_sd_log": round(self.pooled_sd_log, 4),
            "median_abs_deviation": round(self.median_abs_deviation, 4),
            "p95_spread_log": round(self.p95_spread_log, 4),
            "implied_rmse_floor": round(self.implied_rmse_floor, 4),
        }


def to_pic50(value_nm: pd.Series) -> pd.Series:
    """pIC50 = -log10(IC50 in mol/L) = 9 - log10(IC50 in nM)."""
    return 9.0 - np.log10(value_nm.astype(float))


def _unit_normalise(df: pd.DataFrame) -> pd.DataFrame:
    """Convert the handful of non-nM units ChEMBL reports into nM; drop the rest.

    Only unambiguous concentration units are converted. Anything expressed per mass
    (ug/mL) needs a molecular weight per compound and a different error model, so those
    rows are dropped rather than silently converted.
    """
    factors = {"nM": 1.0, "uM": 1e3, "µM": 1e3, "mM": 1e6, "M": 1e9, "pM": 1e-3}
    out = df.copy()
    out["_unit_factor"] = out["standard_units"].map(factors)
    out = out[out["_unit_factor"].notna()].copy()
    out["value_nm"] = out["standard_value"].astype(float) * out["_unit_factor"]
    return out.drop(columns=["_unit_factor"])


def estimate_noise_floor(exact: pd.DataFrame, key: str) -> NoiseFloor:
    """Measure how much two independent papers disagree about the same compound.

    Pooled within-compound SD is the right statistic here: it is exactly the standard
    deviation of a single measurement around the compound's true value. If a model
    predicts the true value perfectly, its RMSE against a single measured value is still
    that SD - hence `implied_rmse_floor`.
    """
    grp = exact.groupby(key)["pic50"]
    sizes = grp.size()
    multi = sizes[sizes > 1].index
    sub = exact[exact[key].isin(multi)]
    if sub.empty:
        return NoiseFloor(0, 0, float("nan"), float("nan"), float("nan"), float("nan"))

    g = sub.groupby(key)["pic50"]
    # Pooled variance: sum of (n_i - 1) * var_i over sum of (n_i - 1).
    var = g.var(ddof=1)
    n = g.size()
    pooled_var = float((var * (n - 1)).sum() / (n - 1).sum())
    pooled_sd = float(np.sqrt(pooled_var))
    devs = (sub["pic50"] - sub.groupby(key)["pic50"].transform("median")).abs()
    spread = (g.max() - g.min())
    return NoiseFloor(
        n_compounds_with_replicates=int(len(multi)),
        n_measurements_in_those=int(len(sub)),
        pooled_sd_log=pooled_sd,
        median_abs_deviation=float(devs.median()),
        p95_spread_log=float(np.percentile(spread, 95)),
        implied_rmse_floor=pooled_sd,
    )


def assay_technology_offset(df: pd.DataFrame, key: str) -> pd.DataFrame:
    """Paired IC50 vs Ki/Kd values for compounds measured by both (Bland-Altman input).

    This is the evidence for decision 1 above: rather than asserting that IC50 and Ki
    should not be pooled, the pipeline shows the offset it would have introduced.
    """
    ic50 = df[df["standard_type"] == "IC50"].groupby(key)["pic50"].median().rename("pic50_ic50")
    other = df[df["standard_type"].isin(["Ki", "Kd"])].groupby(key)["pic50"].median().rename("pic50_ki_kd")
    paired = pd.concat([ic50, other], axis=1).dropna()
    paired["mean_of_pair"] = paired.mean(axis=1)
    paired["difference"] = paired["pic50_ic50"] - paired["pic50_ki_kd"]
    return paired.reset_index()


def curate(
    raw: pd.DataFrame, cfg: dict[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame, CurationReport, dict[str, pd.DataFrame]]:
    """Run the whole waterfall.

    Returns
    -------
    compounds : one row per compound, with an exact `pic50` (the regression dataset)
    censored  : one row per compound that is only known to be inactive (classification only)
    report    : the waterfall, the noise floor, and counts for every decision
    aux       : side tables worth keeping - currently the paired IC50 vs Ki/Kd values
    """
    c = cfg["curate"]
    key = cfg["splits"]["dedup_key"]
    rep = CurationReport()
    n0 = len(raw)
    df = raw.copy()
    rep.add("raw_download", "everything ChEMBL returned for the target", n0, len(df))

    # --- filters that apply to every record, regardless of type ------------------------
    before = len(df)
    df = df[df["target_chembl_id"] == cfg["chembl"]["target"]]
    rep.add("target_exact", "guard against aggregate/ortholog targets in the response", before, len(df))

    before = len(df)
    df = df[df["canonical_smiles"].notna() & df["standard_value"].notna()]
    rep.add("has_structure_and_value", "a record without a structure or a number is unusable",
            before, len(df))

    if c["drop_with_validity_comment"]:
        before = len(df)
        df = df[df["data_validity_comment"].isna()]
        rep.add("no_validity_comment",
                "ChEMBL flags these itself (outside typical range, transcription error)",
                before, len(df))

    before = len(df)
    df = df[df["assay_type"].isin(c["allowed_assay_types"])]
    rep.add("assay_type_B_or_F", "binding or functional; excludes ADMET/toxicity summaries",
            before, len(df))

    before = len(df)
    df = _unit_normalise(df)
    rep.add("convertible_units", "nM/uM/mM/M/pM converted; mass-based units dropped",
            before, len(df))

    before = len(df)
    df = df[df["value_nm"] > 0]
    rep.add("positive_concentration", "log of a non-positive concentration is undefined",
            before, len(df))

    df["pic50"] = to_pic50(df["value_nm"])
    before = len(df)
    df = df[df["pic50"].between(c["min_pic50"], c["max_pic50"])]
    rep.add("pic50_in_window",
            f"outside [{c['min_pic50']}, {c['max_pic50']}] is almost always a unit error",
            before, len(df))

    before = len(df)
    df = standardize_frame(df, canonical_tautomer=c["canonical_tautomer"])
    df = df[df["failure_reason"].isna()]
    rep.add("standardized", "RDKit parent structure: desalt, disconnect metals, neutralise",
            before, len(df))

    before = len(df)
    dl = c["drug_like"]
    df = df[(df["mol_wt"].between(dl["min_mw"], dl["max_mw"]))
            & (df["heavy_atoms"] <= dl["max_heavy_atoms"])]
    rep.add("drug_like_size", f"MW {dl['min_mw']}-{dl['max_mw']}, <= {dl['max_heavy_atoms']} heavy atoms",
            before, len(df))

    # --- the assay-technology evidence, computed before IC50 is isolated ---------------
    offsets = assay_technology_offset(df, key)
    rep.notes["assay_offset_n_paired"] = int(len(offsets))
    if len(offsets):
        rep.notes["assay_offset_median_pic50"] = round(float(offsets["difference"].median()), 4)

    before = len(df)
    df = df[df["standard_type"] == c["endpoint_type"]]
    rep.add("endpoint_is_IC50",
            "Ki/Kd measure binding, not block; pooling them would add systematic bias",
            before, len(df))

    # --- split exact from censored -----------------------------------------------------
    exact = df[df["standard_relation"].isin(c["exact_relations"])].copy()
    censored = df[df["standard_relation"].isin(c["censored_relations"])].copy()
    rep.notes["n_exact_rows"] = int(len(exact))
    rep.notes["n_censored_rows"] = int(len(censored))
    rep.add("exact_relation_only",
            "'>' records carry real information (inactive) but no number; kept separately",
            len(df), len(exact))

    # --- the noise floor, measured on replicate rows before they are collapsed --------
    floor = estimate_noise_floor(exact, key)
    rep.notes["noise_floor"] = floor.as_dict()

    # --- aggregate to one row per compound --------------------------------------------
    before = len(exact)
    compounds = _aggregate(exact, key, method=c["aggregate"])
    rep.add("aggregate_replicates",
            f"{c['aggregate']} across papers; one row per {key}", before, len(compounds))

    before = len(compounds)
    conflicted = compounds[compounds["pic50_spread"] > c["max_replicate_spread_log"]]
    rep.notes["n_conflicting_compounds"] = int(len(conflicted))
    rep.notes["conflicting_examples"] = conflicted.nlargest(10, "pic50_spread")[
        ["pic50_spread", "pic50_range", "n_measurements"]].round(2).to_dict("index")
    compounds = compounds[compounds["pic50_spread"] <= c["max_replicate_spread_log"]]
    rep.add("drop_conflicting",
            f"robust spread (IQR, or range if <4 measurements) >"
            f"{c['max_replicate_spread_log']} log units means the papers cannot both be right",
            before, len(compounds))

    # Censored compounds: keep only those with no exact measurement anywhere, otherwise
    # the exact value is strictly more informative.
    censored_only = _aggregate_censored(censored, key)
    censored_only = censored_only[~censored_only.index.isin(compounds.index)]
    rep.notes["n_censored_only_compounds"] = int(len(censored_only))

    rep.assert_accounting()
    return compounds.reset_index(), censored_only.reset_index(), rep, {"assay_offsets": offsets}


def _robust_spread(values: pd.Series) -> float:
    """How much do independent measurements of one compound disagree, robustly?

    The obvious choice, max minus min, is wrong here, and the pipeline originally used it:
    the range grows with the number of measurements by construction, so a compound measured
    in 20 papers is *more* likely to be thrown out as "inconsistent" than one measured
    twice, purely because it has been studied more. Dofetilide - one of the best
    characterised hERG blockers there is - was being discarded for exactly that reason.

    So: interquartile range once there are enough measurements for quartiles to mean
    something, and the range only when there are too few. Both are in pIC50 units, so the
    same threshold applies to either.
    """
    v = values.dropna()
    if len(v) < 2:
        return 0.0
    if len(v) >= 4:
        return float(v.quantile(0.75) - v.quantile(0.25))
    return float(v.max() - v.min())


def _aggregate(exact: pd.DataFrame, key: str, method: str) -> pd.DataFrame:
    """Collapse replicate measurements to one row per compound, keeping provenance.

    `first_document_year` (not the median or the max) is what the temporal split uses:
    a compound first disclosed in 2008 and remeasured in 2019 is not new chemistry in
    2019, and treating it as such would make the temporal split look harder than it is.
    """
    g = exact.groupby(key)
    agg = pd.DataFrame({
        "pic50": g["pic50"].median() if method == "median" else g["pic50"].mean(),
        "pic50_sd": g["pic50"].std(ddof=1),
        "pic50_range": g["pic50"].max() - g["pic50"].min(),
        "pic50_spread": g["pic50"].apply(_robust_spread),
        "n_measurements": g["pic50"].size(),
        "n_documents": g["document_chembl_id"].nunique(),
        "first_document_year": g["document_year"].min(),
        "parent_smiles": g["parent_smiles"].first(),
        "inchikey": g["inchikey"].first(),
        "molecule_chembl_id": g["molecule_chembl_id"].first(),
        "document_ids": g["document_chembl_id"].apply(lambda s: ";".join(sorted(set(s.dropna())))),
        "assay_types": g["assay_type"].apply(lambda s: "".join(sorted(set(s.dropna())))),
    })
    agg["pic50_sd"] = agg["pic50_sd"].fillna(0.0)
    agg["pic50_spread"] = agg["pic50_spread"].fillna(0.0)
    agg["pic50_range"] = agg["pic50_range"].fillna(0.0)
    agg["is_censored"] = False
    return agg


def _aggregate_censored(censored: pd.DataFrame, key: str) -> pd.DataFrame:
    """Compounds only ever reported as inactive. `pic50` stays NaN - on purpose.

    `pic50_lower_bound` records what we do know: the compound's true pIC50 is below the
    tested concentration. That is enough to label it a negative at a threshold above the
    bound, and nothing more.
    """
    if censored.empty:
        return pd.DataFrame(
            columns=["pic50", "pic50_lower_bound", "n_measurements", "first_document_year",
                     "parent_smiles", "inchikey", "molecule_chembl_id", "document_ids", "is_censored"]
        ).rename_axis(key)
    g = censored.groupby(key)
    out = pd.DataFrame({
        "pic50": np.nan,
        "pic50_lower_bound": g["pic50"].max(),  # highest concentration tested without an effect
        "n_measurements": g["pic50"].size(),
        "first_document_year": g["document_year"].min(),
        "parent_smiles": g["parent_smiles"].first(),
        "inchikey": g["inchikey"].first(),
        "molecule_chembl_id": g["molecule_chembl_id"].first(),
        "document_ids": g["document_chembl_id"].apply(lambda s: ";".join(sorted(set(s.dropna())))),
    })
    out["is_censored"] = True
    return out
