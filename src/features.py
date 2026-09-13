"""Turn molecules into numbers, and measure how similar molecules are to each other.

Three feature blocks, each with a different job:

1. Morgan / ECFP4 count fingerprints (2048 bits). Each bit records the presence of a
   circular atom environment up to two bonds out. This is the workhorse representation
   for small-molecule property prediction: cheap, deterministic, and strong at this data
   size. Bits collide (different substructures can hash to the same bit), which is a real
   limitation and named as such in the walkthrough.

2. RDKit 2D descriptors. Whole-molecule physicochemistry - size, lipophilicity, polar
   surface area, aromaticity.

3. A basic-amine SMARTS proxy. The classical hERG pharmacophore is a lipophilic base
   with aromatic rings (Cavalli et al. 2002; Aronov 2005): a protonated amine makes a
   cation-pi / electrostatic contact in the channel pore, and lipophilic aromatic groups
   fill the hydrophobic pockets. The honest caveat: RDKit cannot compute pKa, so this is
   a SMARTS pattern for "an amine that is probably basic" - aliphatic amines, excluding
   amides, anilines, and nitrogens in aromatic rings. It is a proxy and is labelled as
   one everywhere it appears. Presenting it as a calculated pKa would be a fabrication.

Similarity: Tanimoto on binary Morgan bits. Used for the k-NN baseline, the applicability
domain, the train/test similarity audit, and CiPA analogue exclusion. Computed in chunks
because a dense 12k x 12k float32 matrix is ~576 MB - the one memory landmine here.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

log = logging.getLogger(__name__)

# An amine nitrogen that is probably protonated at pH 7.4: aliphatic N with three single
# bonds to C or H, not bonded to a carbonyl (amide), not aromatic, not a nitro/sulfonamide.
BASIC_AMINE_SMARTS = "[NX3;H2,H1,H0;!$(N[#6]=[O,N,S]);!$(N[S,P]=O);!$(NC#N);!$(N[a]);!$([N+])]"
_BASIC_AMINE = Chem.MolFromSmarts(BASIC_AMINE_SMARTS)


@dataclass(frozen=True)
class FeatureMatrix:
    """Everything a model might ask for, computed once per run."""

    smiles: list[str]
    morgan: NDArray[np.float32]          # (n, n_bits) count fingerprint
    descriptors: NDArray[np.float64]     # (n, n_desc)
    descriptor_names: list[str]
    bitvects: list  # list[ExplicitBitVect] for fast Tanimoto

    def __len__(self) -> int:
        return len(self.smiles)

    def subset(self, idx: NDArray[np.int_]) -> "FeatureMatrix":
        return FeatureMatrix(
            smiles=[self.smiles[i] for i in idx],
            morgan=self.morgan[idx],
            descriptors=self.descriptors[idx],
            descriptor_names=self.descriptor_names,
            bitvects=[self.bitvects[i] for i in idx],
        )


def _generator(cfg_features: dict) -> rdFingerprintGenerator.FingerprintGenerator64:
    # rdFingerprintGenerator is the current API; GetMorganFingerprint* helpers are deprecated.
    return rdFingerprintGenerator.GetMorganGenerator(
        radius=cfg_features["morgan_radius"], fpSize=cfg_features["morgan_bits"]
    )


def basic_amine_features(mol: Chem.Mol) -> dict[str, float]:
    """SMARTS proxy for basicity. NOT a pKa - see the module docstring."""
    n_basic = len(mol.GetSubstructMatches(_BASIC_AMINE)) if _BASIC_AMINE is not None else 0
    return {
        "n_basic_amine_proxy": float(n_basic),
        "has_basic_amine_proxy": float(n_basic > 0),
    }


def compute_descriptors(mol: Chem.Mol, names: Sequence[str]) -> dict[str, float]:
    fns = dict(Descriptors.descList)
    out: dict[str, float] = {}
    for name in names:
        fn = fns.get(name)
        try:
            out[name] = float(fn(mol)) if fn is not None else np.nan
        except (ValueError, RuntimeError, OverflowError):
            out[name] = np.nan
    out.update(basic_amine_features(mol))
    return out


def featurize(smiles: Sequence[str], cfg: dict) -> FeatureMatrix:
    """Featurise a list of already-standardised parent SMILES."""
    f = cfg["features"]
    gen = _generator(f)
    desc_names = list(f["descriptors"])

    morgan_rows, desc_rows, bitvects, kept = [], [], [], []
    for s in smiles:
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            log.warning("featurize: could not parse %s (should not happen post-curation)", s)
            continue
        counts = gen.GetCountFingerprintAsNumPy(mol).astype(np.float32)
        morgan_rows.append(counts)
        bitvects.append(gen.GetFingerprint(mol))
        desc_rows.append(compute_descriptors(mol, desc_names))
        kept.append(s)

    desc_df = pd.DataFrame(desc_rows)
    log.info("Featurised %d molecules: %d fingerprint bits, %d descriptors",
             len(kept), morgan_rows[0].shape[0] if morgan_rows else 0, desc_df.shape[1])
    return FeatureMatrix(
        smiles=kept,
        morgan=np.vstack(morgan_rows) if morgan_rows else np.zeros((0, f["morgan_bits"]), np.float32),
        descriptors=desc_df.to_numpy(dtype=np.float64),
        descriptor_names=list(desc_df.columns),
        bitvects=bitvects,
    )


def bulk_tanimoto(query: Sequence, reference: Sequence, chunk: int = 256) -> NDArray[np.float32]:
    """Full similarity matrix (n_query, n_reference), computed in row chunks."""
    out = np.zeros((len(query), len(reference)), dtype=np.float32)
    ref = list(reference)
    for start in range(0, len(query), chunk):
        for i, fp in enumerate(query[start:start + chunk], start=start):
            out[i] = np.asarray(DataStructs.BulkTanimotoSimilarity(fp, ref), dtype=np.float32)
    return out


def topk_tanimoto(query: Sequence, reference: Sequence, k: int = 5,
                  chunk: int = 256) -> tuple[NDArray[np.float32], NDArray[np.int_]]:
    """Top-k similarities and their indices, without ever holding the full matrix.

    This is what keeps the k-NN baseline and the applicability-domain analysis inside a
    laptop's RAM: only k columns per query row survive.
    """
    ref = list(reference)
    k = min(k, len(ref))
    sims = np.zeros((len(query), k), dtype=np.float32)
    idx = np.zeros((len(query), k), dtype=np.int64)
    for start in range(0, len(query), chunk):
        for i, fp in enumerate(query[start:start + chunk], start=start):
            row = np.asarray(DataStructs.BulkTanimotoSimilarity(fp, ref), dtype=np.float32)
            top = np.argpartition(-row, k - 1)[:k]
            order = top[np.argsort(-row[top])]
            sims[i], idx[i] = row[order], order
    return sims, idx


def nearest_neighbour_similarity(query: Sequence, reference: Sequence) -> NDArray[np.float32]:
    """Each query molecule's maximum Tanimoto to the reference set.

    This single number drives the applicability domain: a prediction for a molecule with
    max similarity 0.2 to anything in training is an extrapolation, whatever the model's
    average error says.
    """
    sims, _ = topk_tanimoto(query, reference, k=1)
    return sims[:, 0]


def murcko_scaffold(smiles: str, generic: bool = False) -> str:
    """Bemis-Murcko scaffold: strip side chains, keep the ring system and its linkers.

    Used to group molecules for the scaffold split. `generic=True` additionally replaces
    every atom with carbon and every bond with a single bond, which groups more
    aggressively (a pyridine and a benzene ring become the same scaffold).
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ""
    core = MurckoScaffold.GetScaffoldForMol(mol)
    if generic:
        core = MurckoScaffold.MakeScaffoldGeneric(core)
    return Chem.MolToSmiles(core)
