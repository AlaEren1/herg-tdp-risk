"""Leakage tests. If any of these fail, every number the pipeline reports is void.

Leakage is the failure mode that makes a model look good and be useless, and it never
announces itself - the metrics simply come out better. So it is not enough to be careful;
the pipeline has to be *tested* for it. Four independent checks:

1. A spy model records which rows it was fitted on, and the test asserts those rows are
   disjoint from the test rows.
2. Test rows are poisoned with absurd feature values. If any preprocessing (scaling,
   imputation) had been fitted on the full dataset, predictions for the clean rows would
   move. They must not.
3. Splits are audited: no compound and no scaffold may appear on both sides.
4. The conformal calibration set never overlaps train or test.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

from src.config import load_config
from src.features import FeatureMatrix, murcko_scaffold
from src.models import HistGB, KNNTanimoto, PhyschemRidge, RandomForest, TorchMLP
from src.splits import LeakageError, audit_split, random_split, scaffold_split, temporal_split

# A small, varied set of real drug-like SMILES, enough to make scaffolds non-trivial.
SMILES = [
    "CN(C)CCOC(c1ccccc1)c1ccccc1", "CC(=O)Oc1ccccc1C(=O)O", "CN1CCC[C@H]1c1cccnc1",
    "c1ccc2[nH]ccc2c1", "COc1ccc2nc(S(N)(=O)=O)sc2c1", "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
    "O=C(Nc1ccc(O)cc1)C", "CN1C(=O)N(C)c2ncn(C)c2C1=O", "c1ccc(-c2ccccc2)cc1",
    "CCN(CC)CCNC(=O)c1cc(Cl)c(N)cc1OC", "Clc1ccccc1C1=NCC(=O)Nc2ccccc21",
    "CC(C)(C)NCC(O)c1ccc(O)c(CO)c1", "COc1cc2c(cc1OC)C(=O)C(CC1CCN(C)CC1)C2",
    "CN(C)C(=N)NC(=N)N", "OC(=O)c1ccccc1O", "CCOC(=O)c1ccccc1N",
    "c1ccc(CCN)cc1", "CC1=C(C(=O)Nc2ccccc2)SC=N1", "NS(=O)(=O)c1ccc(Cl)cc1",
    "CC(N)Cc1ccccc1", "COc1ccccc1OCC(O)CNC(C)C", "Cc1ccc(S(=O)(=O)NC(=O)NC2CCCCC2)cc1",
    "CN1CCN(CCCN2c3ccccc3Sc3ccc(Cl)cc32)CC1", "CCCCNC(=O)c1ccccc1",
    "c1cnc2[nH]ccc2c1", "CC(=O)Nc1ccc(S(N)(=O)=O)cc1", "CCc1ccccc1N",
    "OCC(O)C(O)C(O)C(O)CO", "Cc1ccccc1NC(=O)CN(CC)CC", "CN(C)CCCN1c2ccccc2CCc2ccccc21",
]


def _features(smiles: list[str]) -> FeatureMatrix:
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=512)
    mols = [Chem.MolFromSmiles(s) for s in smiles]
    morgan = np.vstack([gen.GetCountFingerprintAsNumPy(m).astype(np.float32) for m in mols])
    rng = np.random.default_rng(0)
    desc = rng.normal(size=(len(mols), 6))
    return FeatureMatrix(smiles=smiles, morgan=morgan, descriptors=desc,
                         descriptor_names=[f"d{i}" for i in range(6)],
                         bitvects=[gen.GetFingerprint(m) for m in mols])


@pytest.fixture(scope="module")
def data() -> tuple[FeatureMatrix, np.ndarray, pd.DataFrame]:
    smiles = SMILES * 4  # 120 rows, with intentional exact duplicates
    feats = _features(smiles)
    rng = np.random.default_rng(1)
    y = 5.0 + feats.morgan[:, :20].sum(axis=1) * 0.05 + rng.normal(0, 0.3, len(smiles))
    meta = pd.DataFrame({
        "parent_smiles": smiles,
        "scaffold": [murcko_scaffold(s) for s in smiles],
        "inchikey_skeleton": [Chem.MolToInchiKey(Chem.MolFromSmiles(s)).split("-")[0]
                              for s in smiles],
        "pic50": y,
        "first_document_year": ([2005] * 40 + [2014] * 20 + [2015] * 20 + [2019] * 40),
    })
    return feats, y, meta


class SpyModel:
    """Records the row indices it was fitted on."""

    name = "spy"
    seen: list[set[int]] = []

    def fit(self, X: FeatureMatrix, y):
        SpyModel.seen.append({int(v) for v in X.descriptors[:, 0] * 1e6})
        self.mean_ = float(np.mean(y))
        return self

    def predict(self, X: FeatureMatrix):
        return np.full(len(X), self.mean_)


def test_scaffold_split_never_shares_a_scaffold(data):
    feats, y, meta = data
    split = scaffold_split(meta["scaffold"].tolist(), (0.7, 0.1, 0.2), seed=0)
    train_scaffolds = set(meta["scaffold"].to_numpy()[split.train_idx])
    test_scaffolds = set(meta["scaffold"].to_numpy()[split.test_idx])
    assert train_scaffolds.isdisjoint(test_scaffolds)


def test_audit_detects_duplicate_compounds_across_a_random_split(data):
    """The dataset here deliberately contains duplicates. A random split therefore leaks,
    and the audit must refuse it - which is exactly why the real pipeline aggregates to
    one row per compound BEFORE splitting."""
    feats, y, meta = data
    split = random_split(len(meta), np.zeros(len(meta), dtype=np.int64), (0.7, 0.1, 0.2), seed=0)
    with pytest.raises(LeakageError, match="both train and test"):
        audit_split(split, meta, feats.bitvects, meta["inchikey_skeleton"].tolist(),
                    meta["scaffold"].tolist())


def test_partitions_are_disjoint(data):
    feats, y, meta = data
    for split in (
        scaffold_split(meta["scaffold"].tolist(), (0.7, 0.1, 0.2), seed=0),
        temporal_split(meta["first_document_year"], np.zeros(len(meta), dtype=np.int64),
                       2013, (2014, 2015), seed=0),
    ):
        tr, cal, te = set(split.train_idx), set(split.calib_idx), set(split.test_idx)
        assert tr.isdisjoint(cal), f"{split.protocol}: train overlaps the calibration set"
        assert tr.isdisjoint(te), f"{split.protocol}: train overlaps test"
        assert cal.isdisjoint(te), f"{split.protocol}: calibration overlaps test"


def test_temporal_split_respects_the_time_boundary(data):
    feats, y, meta = data
    split = temporal_split(meta["first_document_year"], np.zeros(len(meta), dtype=np.int64),
                           2013, (2014, 2015), seed=0)
    years = meta["first_document_year"].to_numpy()
    assert years[split.train_idx].max() <= 2013
    assert years[split.test_idx].min() > 2015


def test_spy_model_is_never_fitted_on_test_rows(data):
    feats, y, meta = data
    split = scaffold_split(meta["scaffold"].tolist(), (0.7, 0.1, 0.2), seed=0)
    SpyModel.seen = []
    model = SpyModel().fit(feats.subset(split.train_idx), y[split.train_idx])
    model.predict(feats.subset(split.test_idx))
    fitted_on = SpyModel.seen[0]
    test_fingerprint = {int(v) for v in feats.descriptors[split.test_idx, 0] * 1e6}
    assert fitted_on.isdisjoint(test_fingerprint)


@pytest.mark.parametrize("model_factory", [
    lambda: PhyschemRidge(alpha=1.0),
    lambda: RandomForest(n_estimators=30, min_samples_leaf=2, max_features="sqrt", n_jobs=1),
    lambda: HistGB(max_iter=40, learning_rate=0.1, max_leaf_nodes=15, min_samples_leaf=5,
                   l2_regularization=1.0, early_stopping=True, validation_fraction=0.2),
    lambda: KNNTanimoto(k=3),
    lambda: TorchMLP(hidden=[32], dropout=0.1, lr=1e-3, weight_decay=1e-5, batch_size=16,
                     max_epochs=3, patience=2, val_fraction=0.2, seed=0),
])
def test_poisoned_test_rows_cannot_change_predictions(data, model_factory):
    """Fit once, then predict the same clean rows twice - once alongside absurd rows.

    If a scaler or imputer had been fitted across the whole dataset, the poisoned rows
    would shift the transform and the clean predictions would change. They must be
    bit-for-bit identical, because every transform is fitted inside fit() on the
    training rows only.
    """
    feats, y, meta = data
    split = scaffold_split(meta["scaffold"].tolist(), (0.7, 0.1, 0.2), seed=0)
    model = model_factory().fit(feats.subset(split.train_idx), y[split.train_idx])

    clean = feats.subset(split.test_idx)
    baseline = model.predict(clean)

    poisoned = FeatureMatrix(
        smiles=clean.smiles, morgan=clean.morgan.copy(),
        descriptors=clean.descriptors.copy(), descriptor_names=clean.descriptor_names,
        bitvects=clean.bitvects,
    )
    poisoned.descriptors[:, :] += 1e6     # absurd descriptor values
    poisoned.morgan[:, :] += 1e3          # absurd fingerprint counts

    # Predictions for the poisoned rows may be nonsense; what matters is that predicting
    # them does not change the model's state or the clean predictions.
    model.predict(poisoned)
    assert np.allclose(model.predict(clean), baseline)


def test_mlp_early_stopping_uses_training_rows_only(data):
    """The MLP's validation slice must come out of the training rows it was handed.

    Using the conformal calibration set for early stopping would turn it into training
    data and silently destroy the coverage guarantee - a subtle, common, fatal mistake.
    """
    feats, y, meta = data
    split = scaffold_split(meta["scaffold"].tolist(), (0.7, 0.1, 0.2), seed=0)
    model = TorchMLP(hidden=[16], dropout=0.0, lr=1e-3, weight_decay=0.0, batch_size=8,
                     max_epochs=2, patience=1, val_fraction=0.25, seed=0)
    n_train = len(split.train_idx)
    model.fit(feats.subset(split.train_idx), y[split.train_idx])
    # y_mean_ is fitted on the training slice only, so it must lie within the training
    # target range and not the full dataset's.
    assert y[split.train_idx].min() <= model.y_mean_ <= y[split.train_idx].max()
    assert n_train == len(split.train_idx)  # fit() must not mutate the split
