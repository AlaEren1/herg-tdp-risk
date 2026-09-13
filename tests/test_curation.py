"""Unit tests for the steps that decide what the dataset is.

A bug in curation does not crash anything; it quietly changes every number downstream.
These tests pin the behaviour that the report's claims depend on.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from src.curate import _unit_normalise, curate, estimate_noise_floor, to_pic50
from src.standardize import standardize_smiles


@pytest.fixture(scope="module")
def cfg() -> dict:
    return load_config()


# --------------------------------------------------------------------------- standardisation
def test_salt_is_stripped_to_the_same_parent_as_the_free_base():
    """Diphenhydramine and its hydrochloride must collapse to one structure.

    This is the single most important guarantee in the pipeline: if salts do not
    collapse, the same drug sits in train and test and every metric is inflated.
    """
    free_base = standardize_smiles("CN(C)CCOC(c1ccccc1)c1ccccc1")
    hcl_salt = standardize_smiles("CN(C)CCOC(c1ccccc1)c1ccccc1.Cl")
    assert free_base.failure_reason is None and hcl_salt.failure_reason is None
    assert free_base.inchikey_skeleton == hcl_salt.inchikey_skeleton
    assert hcl_salt.was_desalted and not free_base.was_desalted


def test_charge_is_neutralised():
    """A protonated amine and its free base are the same compound.

    This matters because basic amines - the classic hERG pharmacophore - are exactly the
    compounds ChEMBL is most likely to record in both forms.
    """
    neutral = standardize_smiles("CN(C)CCOC(c1ccccc1)c1ccccc1")
    protonated = standardize_smiles("C[NH+](C)CCOC(c1ccccc1)c1ccccc1")
    assert neutral.failure_reason is None and protonated.failure_reason is None
    assert neutral.inchikey_skeleton == protonated.inchikey_skeleton
    assert protonated.was_neutralized


def test_tiny_fragments_are_rejected():
    """Ethylamine is not a drug candidate, and a desalting step that leaves a 3-atom
    fragment has eaten the molecule rather than cleaned it."""
    assert standardize_smiles("CCN").failure_reason == "too_few_heavy_atoms"


def test_enantiomers_share_a_skeleton_but_differ_in_full_inchikey():
    """The documented trade-off: stereoisomers are one row for splitting purposes."""
    r = standardize_smiles("C[C@H](N)C(=O)O")
    s = standardize_smiles("C[C@@H](N)C(=O)O")
    assert r.inchikey_skeleton == s.inchikey_skeleton
    assert r.inchikey != s.inchikey


def test_standardisation_is_idempotent():
    once = standardize_smiles("CN(C)CCOC(c1ccccc1)c1ccccc1.Cl")
    twice = standardize_smiles(once.parent_smiles)
    assert once.parent_smiles == twice.parent_smiles


@pytest.mark.parametrize("bad", ["", "not_a_smiles", "C(C(C", None])
def test_bad_input_never_raises(bad):
    result = standardize_smiles(bad)
    assert result.failure_reason is not None
    assert result.parent_smiles is None


def test_organometallic_is_rejected_rather_than_reduced_to_a_ligand():
    """Cisplatin must be rejected, not silently turned into ammonia.

    This was a real bug: disconnecting the metal first left [Pt] and two N fragments, and
    the largest-fragment rule then returned "N" as the parent compound - a 1-atom
    "molecule" carrying cisplatin's IC50. Metals bonded into the main fragment are now
    caught before disconnection.
    """
    result = standardize_smiles("[Pt](Cl)(Cl)(N)N")
    assert result.failure_reason == "organometallic_core"
    assert result.parent_smiles is None


def test_a_metal_counterion_is_stripped_not_rejected():
    """The other side of that rule: sodium diclofenac is a legitimate record."""
    salt = standardize_smiles("[Na+].[O-]C(=O)Cc1ccccc1Nc1c(Cl)cccc1Cl")
    free_acid = standardize_smiles("OC(=O)Cc1ccccc1Nc1c(Cl)cccc1Cl")
    assert salt.failure_reason is None
    assert salt.inchikey_skeleton == free_acid.inchikey_skeleton


# ------------------------------------------------------------------------------ conversions
def test_pic50_conversion_is_correct():
    # 1 uM = 1000 nM -> pIC50 6.0;  1 nM -> 9.0
    got = to_pic50(pd.Series([1000.0, 1.0, 10_000.0]))
    assert np.allclose(got, [6.0, 9.0, 5.0])


def test_units_are_converted_not_assumed():
    df = pd.DataFrame({
        "standard_value": [1000.0, 1.0, 1.0, 5.0],
        "standard_units": ["nM", "uM", "ug.mL-1", "mM"],
    })
    out = _unit_normalise(df)
    # The mass-based unit is dropped (it needs a molecular weight), the rest convert.
    assert len(out) == 3
    assert np.allclose(sorted(out["value_nm"]), [1000.0, 1000.0, 5_000_000.0])


# ------------------------------------------------------------------------------ noise floor
def test_noise_floor_recovers_a_known_measurement_spread():
    """Plant a known within-compound SD and check the estimator finds it.

    A noise-floor estimate that is wrong would either excuse a bad model or make a good
    one look impossible, so the estimator itself gets a test with a known answer.
    """
    rng = np.random.default_rng(0)
    true_sd = 0.4
    rows = []
    for i in range(400):
        true_value = rng.uniform(4.5, 8.5)
        for _ in range(3):
            rows.append({"key": f"C{i}", "pic50": true_value + rng.normal(0, true_sd)})
    floor = estimate_noise_floor(pd.DataFrame(rows), "key")
    assert floor.n_compounds_with_replicates == 400
    assert abs(floor.pooled_sd_log - true_sd) < 0.05


def test_noise_floor_handles_no_replicates():
    floor = estimate_noise_floor(pd.DataFrame({"key": ["a", "b"], "pic50": [5.0, 6.0]}), "key")
    assert floor.n_compounds_with_replicates == 0
    assert np.isnan(floor.pooled_sd_log)


# -------------------------------------------------------------------------------- waterfall
def _fake_raw(cfg: dict) -> pd.DataFrame:
    """A tiny raw table exercising every branch of the waterfall."""
    target = cfg["chembl"]["target"]
    base = dict(target_chembl_id=target, assay_type="B", data_validity_comment=None,
                standard_units="nM", standard_relation="=", standard_type="IC50",
                document_chembl_id="DOC1", document_year=2012, assay_chembl_id="A1",
                activity_comment=None, potential_duplicate=0, src_id=1,
                assay_description="patch clamp", pchembl_value=None)
    rows = [
        # two independent measurements of the same compound, one as a salt
        {**base, "molecule_chembl_id": "M1", "canonical_smiles": "CN(C)CCOC(c1ccccc1)c1ccccc1",
         "standard_value": 100.0},
        {**base, "molecule_chembl_id": "M1b", "canonical_smiles": "CN(C)CCOC(c1ccccc1)c1ccccc1.Cl",
         "standard_value": 300.0, "document_chembl_id": "DOC2", "document_year": 2018},
        # a censored record: inactive, no exact value
        {**base, "molecule_chembl_id": "M2", "canonical_smiles": "c1ccccc1CCN",
         "standard_value": 30000.0, "standard_relation": ">"},
        # dropped: ChEMBL's own validity flag
        {**base, "molecule_chembl_id": "M3", "canonical_smiles": "CCCCCCN",
         "standard_value": 500.0, "data_validity_comment": "Potential transcription error"},
        # dropped: a Ki, not an IC50
        {**base, "molecule_chembl_id": "M4", "canonical_smiles": "CCCCN",
         "standard_value": 500.0, "standard_type": "Ki"},
        # dropped: absurd value (unit error)
        {**base, "molecule_chembl_id": "M5", "canonical_smiles": "CCCN",
         "standard_value": 1e12},
        # dropped: wrong target sneaking into the response
        {**base, "molecule_chembl_id": "M6", "canonical_smiles": "CCN",
         "standard_value": 100.0, "target_chembl_id": "CHEMBL9999"},
    ]
    return pd.DataFrame(rows)


def test_waterfall_accounting_and_decisions(cfg):
    compounds, censored, report, aux = curate(_fake_raw(cfg), cfg)
    report.assert_accounting()  # rows_in == rows_out + dropped at every step

    # The salt and the free base became ONE compound with two measurements.
    assert len(compounds) == 1
    row = compounds.iloc[0]
    assert row["n_measurements"] == 2
    assert row["n_documents"] == 2
    # median of pIC50(100 nM)=7.0 and pIC50(300 nM)=6.52
    assert 6.5 < row["pic50"] < 7.1
    # The temporal split must see the EARLIEST year, not the latest.
    assert row["first_document_year"] == 2012

    # The censored compound is kept separately with no invented pIC50.
    assert len(censored) == 1
    assert np.isnan(censored.iloc[0]["pic50"])
    assert censored.iloc[0]["is_censored"]

    # Ki was not pooled into the target.
    assert "M4" not in set(compounds["molecule_chembl_id"])


def test_censored_records_never_get_a_number(cfg):
    _, censored, _, _ = curate(_fake_raw(cfg), cfg)
    assert censored["pic50"].isna().all(), "a '>' record must never be given an exact pIC50"
    assert censored["pic50_lower_bound"].notna().all()
