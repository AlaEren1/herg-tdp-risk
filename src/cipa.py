"""The clinical bridge: does predicted hERG block rank real drugs by torsades risk?

This is the part that makes the project a pharmacology project rather than a benchmark
exercise, and it is also the part with the most ways to fool yourself.

BACKGROUND. Blocking the hERG potassium channel prolongs cardiac repolarisation (a
longer QT interval) and can trigger torsades de pointes (TdP), a polymorphic ventricular
tachycardia that sometimes degenerates into fibrillation. Terfenadine, astemizole and
cisapride were all withdrawn for it. Regulators responded with ICH S7B/E14, which made
hERG block a gatekeeping assay - and that turned out to be too blunt: it flags drugs that
are safe in practice. The CiPA initiative (Comprehensive in vitro Proarrhythmia Assay)
replaced "is it a hERG blocker?" with a mechanistic model over several currents.

THE QUESTION HERE. Given a model that predicts hERG IC50 from structure alone, does that
prediction rank the CiPA reference drugs by their clinically assigned TdP risk? There are
two well-understood reasons to expect that it does not, and separating them is the point:

  (1) Multi-channel pharmacology. Verapamil is a potent hERG blocker with low clinical
      TdP risk, because it also blocks L-type calcium current, which shortens the action
      potential and offsets the hERG effect. Ranolazine blocks late sodium current with
      the same net effect. A hERG-only view cannot see either.

  (2) Exposure. This one is usually underrated and probably matters more. Potency is not
      risk; potency relative to the concentration the drug actually reaches in plasma is
      risk. Sotalol is high-risk with a weak hERG IC50, because it is dosed to high free
      plasma concentrations. Terfenadine was tolerated until a CYP3A4 inhibitor raised
      its exposure. Redfern et al. (2003) showed that IC50 divided by the effective free
      therapeutic plasma concentration (EFTPC) separates risk classes far better than
      IC50 alone. So the analysis compares three scores:
          a. predicted pIC50                      (potency only)
          b. predicted safety margin = IC50 / EFTPC   (potency relative to exposure)
          c. measured hERG pIC50, where available (how much of any failure is the model's
             fault versus hERG's)

CIRCULARITY, AND WHAT IS DONE ABOUT IT. Every CiPA drug is in ChEMBL, most of them many
times over, and the papers that measured them also measured their analogues. Predicting
them with a model trained on that data would be memorisation dressed up as validation.
So before prediction, the training set loses:
      - the exact compounds (by InChIKey skeleton),
      - every compound above a Tanimoto radius of any CiPA drug,
      - every compound sharing a Bemis-Murcko scaffold with one,
      - every compound from the same ChEMBL documents (those papers are SAR series built
        around these very drugs).
The radius is not argued, it is SWEPT (1.0 / 0.8 / 0.6 / 0.4), and the clinical result is
reported as a function of it. A judgement call becomes a sensitivity analysis.

A caveat that has to be said out loud: n = 28. Any conclusion drawn from ranking 28 drugs
across 3 ordinal categories is underpowered, confidence intervals are wide, and this
panel cannot establish an effect size. It can only show whether the ranking is good or
poor. There is also mild circularity in the labels themselves: the CiPA risk categories
are an expert consensus assigned by people who had already seen the hERG data.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy import stats

from .features import bulk_tanimoto, murcko_scaffold
from .standardize import standardize_smiles

log = logging.getLogger(__name__)


@dataclass
class ExclusionReport:
    tanimoto_radius: float
    n_train_before: int
    n_train_after: int
    n_exact: int = 0
    n_analogue: int = 0
    n_shared_scaffold: int = 0
    n_shared_document: int = 0
    excluded_examples: list[str] = field(default_factory=list)

    def as_row(self) -> dict[str, float | int]:
        return {
            "tanimoto_radius": self.tanimoto_radius,
            "n_train_before": self.n_train_before,
            "n_train_after": self.n_train_after,
            "n_removed": self.n_train_before - self.n_train_after,
            "n_exact": self.n_exact, "n_analogue": self.n_analogue,
            "n_shared_scaffold": self.n_shared_scaffold,
            "n_shared_document": self.n_shared_document,
        }


def load_reference(path: str | Path) -> pd.DataFrame:
    """Read the committed, cited CiPA table and standardise its structures.

    The CSV is built by an API-driven script, not typed by hand: SMILES come from
    PubChem by name lookup and are cross-referenced to ChEMBL by InChIKey. See
    data/reference/cipa_drugs.source.md for exactly which URL produced which column,
    and which cells are empty because no primary source could be read.
    """
    df = pd.read_csv(path)
    required = {"drug", "tdp_category", "smiles"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CiPA reference file is missing columns: {sorted(missing)}")

    std = [standardize_smiles(s) for s in df["smiles"].astype(str)]
    df["parent_smiles"] = [r.parent_smiles for r in std]
    df["inchikey_skeleton"] = [r.inchikey_skeleton for r in std]
    df["standardization_error"] = [r.failure_reason for r in std]
    bad = df[df["parent_smiles"].isna()]
    if len(bad):
        log.warning("CiPA reference: %d structures failed standardisation: %s",
                    len(bad), bad["drug"].tolist())
    return df


def exclude_cipa_neighbourhood(
    train: pd.DataFrame,
    reference: pd.DataFrame,
    train_bitvects: list,
    ref_bitvects: list,
    tanimoto_radius: float,
    drop_shared_scaffolds: bool = True,
    drop_shared_documents: bool = True,
) -> tuple[NDArray[np.bool_], ExclusionReport]:
    """Return a keep-mask over `train` plus a report of what was removed and why."""
    rep = ExclusionReport(tanimoto_radius=tanimoto_radius, n_train_before=len(train),
                          n_train_after=0)
    remove = np.zeros(len(train), dtype=bool)

    ref_keys = set(reference["inchikey_skeleton"].dropna())
    exact = train["inchikey_skeleton"].isin(ref_keys).to_numpy()
    rep.n_exact = int(exact.sum())
    remove |= exact

    if tanimoto_radius < 1.0 and len(ref_bitvects):
        sims = bulk_tanimoto(train_bitvects, ref_bitvects)
        analogue = (sims.max(axis=1) >= tanimoto_radius) & ~remove
        rep.n_analogue = int(analogue.sum())
        remove |= analogue

    if drop_shared_scaffolds:
        ref_scaffolds = {murcko_scaffold(s) for s in reference["parent_smiles"].dropna()}
        ref_scaffolds.discard("")
        train_scaffolds = train["scaffold"] if "scaffold" in train.columns else pd.Series(
            [murcko_scaffold(s) for s in train["parent_smiles"]], index=train.index)
        shared = train_scaffolds.isin(ref_scaffolds).to_numpy() & ~remove
        rep.n_shared_scaffold = int(shared.sum())
        remove |= shared

    if drop_shared_documents and "document_ids" in train.columns:
        ref_docs: set[str] = set()
        # A CiPA drug's own ChEMBL records tell us which papers measured it; every other
        # compound in those papers is part of the same SAR series.
        cipa_rows = train[exact]
        for docs in cipa_rows["document_ids"].dropna():
            ref_docs.update(str(docs).split(";"))
        ref_docs.discard("")
        if ref_docs:
            same_doc = train["document_ids"].fillna("").apply(
                lambda d: bool(set(str(d).split(";")) & ref_docs)).to_numpy() & ~remove
            rep.n_shared_document = int(same_doc.sum())
            remove |= same_doc

    keep = ~remove
    rep.n_train_after = int(keep.sum())
    rep.excluded_examples = train.loc[remove, "molecule_chembl_id"].head(10).tolist() \
        if "molecule_chembl_id" in train.columns else []
    log.info("CiPA exclusion @ radius %.2f: %d -> %d training compounds (%s)",
             tanimoto_radius, rep.n_train_before, rep.n_train_after,
             f"exact={rep.n_exact}, analogue={rep.n_analogue}, "
             f"scaffold={rep.n_shared_scaffold}, document={rep.n_shared_document}")
    return keep, rep


def safety_margin_log(pic50: float, eftpc_nm: float) -> float:
    """log10(IC50 / EFTPC), both in the same units. Higher = safer.

    Redfern et al. 2003: drugs with a margin below ~30-fold are the ones associated with
    TdP in the clinic. Expressing it as a log keeps it on the same scale as pIC50.
    """
    if not np.isfinite(pic50) or not np.isfinite(eftpc_nm) or eftpc_nm <= 0:
        return float("nan")
    ic50_nm = 10.0 ** (9.0 - pic50)
    return float(np.log10(ic50_nm / eftpc_nm))


def _ordinal(categories: pd.Series, order: list[str]) -> pd.Series:
    mapping = {c: i for i, c in enumerate(order)}
    return categories.str.lower().str.strip().map(mapping)


def rank_against_risk(df: pd.DataFrame, score_cols: list[str], risk_order: list[str],
                      risk_col: str = "tdp_category", n_boot: int = 2000,
                      seed: int = 0) -> pd.DataFrame:
    """For each candidate score, how well does it order the drugs by clinical risk?

    Reported per score:
      spearman            rank correlation with the ordinal risk category
      auc_high_vs_rest    can the score separate high-risk drugs from the others?
      kruskal_p           is there any difference in score between the three groups?
    Every number carries a bootstrap CI, because n = 28 and a point estimate here would
    be actively misleading. A lower score is expected to mean higher risk for a safety
    margin, so `sign` records the direction each score is scored in.
    """
    rng = np.random.default_rng(seed)
    risk = _ordinal(df[risk_col], risk_order)
    rows = []
    for col in score_cols:
        sub = df[[col]].assign(risk=risk).dropna()
        if len(sub) < 5 or sub["risk"].nunique() < 2:
            rows.append({"score": col, "n": len(sub), "note": "too few usable rows"})
            continue
        s, r = sub[col].to_numpy(float), sub["risk"].to_numpy(float)

        # Higher potency (pIC50) should mean higher risk; a higher safety margin should
        # mean LOWER risk, so margins are negated before correlating.
        sign = -1.0 if "margin" in col else 1.0
        s_signed = sign * s

        rho = stats.spearmanr(s_signed, r).statistic
        high = (r == len(risk_order) - 1).astype(int)
        auc = _auc(high, s_signed) if len(np.unique(high)) == 2 else np.nan
        groups = [s_signed[r == g] for g in np.unique(r)]
        kw_p = stats.kruskal(*groups).pvalue if all(len(g) > 0 for g in groups) and len(groups) > 1 else np.nan

        rho_b, auc_b = np.empty(n_boot), np.empty(n_boot)
        for b in range(n_boot):
            idx = rng.integers(0, len(s_signed), len(s_signed))
            try:
                rho_b[b] = stats.spearmanr(s_signed[idx], r[idx]).statistic
                auc_b[b] = _auc(high[idx], s_signed[idx]) if len(np.unique(high[idx])) == 2 else np.nan
            except ValueError:
                rho_b[b] = auc_b[b] = np.nan
        rows.append({
            "score": col, "n": int(len(sub)), "direction": "higher=riskier" if sign > 0 else "lower=riskier",
            "spearman": float(rho),
            "spearman_lo": float(np.nanpercentile(rho_b, 2.5)),
            "spearman_hi": float(np.nanpercentile(rho_b, 97.5)),
            "auc_high_vs_rest": float(auc) if np.isfinite(auc) else np.nan,
            "auc_lo": float(np.nanpercentile(auc_b, 2.5)),
            "auc_hi": float(np.nanpercentile(auc_b, 97.5)),
            "kruskal_p": float(kw_p),
        })
    return pd.DataFrame(rows)


def _auc(y_bin: NDArray[np.int_], score: NDArray[np.float64]) -> float:
    """Mann-Whitney AUC, written out because sklearn's raises on single-class draws."""
    pos, neg = score[y_bin == 1], score[y_bin == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    u = stats.mannwhitneyu(pos, neg, alternative="two-sided").statistic
    return float(u / (len(pos) * len(neg)))


def per_drug_table(df: pd.DataFrame, score_cols: list[str]) -> pd.DataFrame:
    """Named, per-drug output, so the interesting failures can be discussed by name
    (verapamil and ranolazine being the classic ones)."""
    cols = ["drug", "cipa_set", "tdp_category"] + score_cols
    cols = [c for c in cols if c in df.columns]
    return df[cols].sort_values("tdp_category").reset_index(drop=True)
