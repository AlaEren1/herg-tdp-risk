"""Turn a raw ChEMBL SMILES into one canonical "parent" molecule.

Why this is the most important 100 lines in the repo: ChEMBL contains the same drug many
times over - as a free base, a hydrochloride, a mesylate, a mixture, a single enantiomer,
a racemate. If you do not collapse those to one structure before splitting the data, the
same compound lands in both train and test and every metric you report is inflated. That
failure is invisible in the numbers; it only shows up as a model that works in the
notebook and fails in the lab.

The steps, and why each one:
  Cleanup            RDKit's standard sanitisation: fix valences, normalise functional
                     groups written in odd but equivalent ways (e.g. nitro groups).
  MetalDisconnector  Break covalent metal-ligand bonds so a metal salt does not look
                     like a different molecule.
  LargestFragment    Keep the parent and drop counter-ions and solvates (the HCl of a
                     hydrochloride, the water of a hydrate).
  Uncharger          Neutralise charges, so a protonated amine and its free base match.
  Tautomer canon.    OFF by default: it is slow and occasionally pathological on large
                     molecules. It is available behind a flag as a sensitivity check.

The dedup key is the FIRST BLOCK of the InChIKey ("the skeleton"), which ignores
stereochemistry, isotopes and protonation state. Enantiomers therefore collapse together.
That is a deliberate, documented trade-off: hERG block can differ between enantiomers,
but leaving them apart lets an enantiomer pair straddle a train/test split, which is the
worse error. The full InChIKey is kept in the table so the choice can be revisited.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

log = logging.getLogger(__name__)
RDLogger.DisableLog("rdApp.*")  # RDKit is chatty about every unparseable SMILES

# Anything outside this element set in a bioactivity table is almost always an
# organometallic or an inorganic salt, not a small-molecule drug candidate.
ORGANIC_ELEMENTS = frozenset({"H", "B", "C", "N", "O", "F", "Si", "P", "S", "Cl", "Se", "Br", "I"})


@dataclass(frozen=True)
class StandardizationResult:
    input_smiles: str
    parent_smiles: str | None
    inchikey: str | None
    inchikey_skeleton: str | None  # first block: the dedup / leakage key
    n_input_fragments: int
    was_desalted: bool
    was_neutralized: bool
    tautomer_canonicalized: bool
    heavy_atoms: int | None
    mol_wt: float | None
    failure_reason: str | None


def _is_organic(mol: Chem.Mol) -> bool:
    return all(a.GetSymbol() in ORGANIC_ELEMENTS for a in mol.GetAtoms())


def _largest_fragment(mol: Chem.Mol) -> Chem.Mol:
    """The biggest connected piece, by heavy-atom count. Used before standardisation, so
    it cannot rely on rdMolStandardize (which disconnects metals as a side effect)."""
    frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False)
    return max(frags, key=lambda f: f.GetNumHeavyAtoms()) if frags else mol


def standardize_smiles(
    smiles: str,
    canonical_tautomer: bool = False,
    max_heavy_atoms: int = 100,
    min_heavy_atoms: int = 6,
) -> StandardizationResult:
    """Standardise one SMILES. Never raises: failures come back as `failure_reason`."""
    def fail(reason: str, n_frags: int = 0) -> StandardizationResult:
        return StandardizationResult(smiles, None, None, None, n_frags, False, False,
                                     False, None, None, reason)

    if not isinstance(smiles, str) or not smiles.strip():
        return fail("empty_smiles")

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return fail("unparseable_smiles")

    n_frags = len(Chem.GetMolFrags(mol))

    # Reject organometallics FIRST, on the molecule exactly as ChEMBL wrote it.
    # This has to happen before any standardisation, because rdMolStandardize.Cleanup
    # already disconnects metals internally: cisplatin, [Pt](Cl)(Cl)(N)N, comes out of
    # Cleanup as separate Pt, Cl and N fragments, and the largest-fragment rule then
    # happily returns ammonia as the "parent compound" carrying cisplatin's IC50.
    # A metal in a SEPARATE fragment (a sodium or chloride counter-ion) is legitimate and
    # is stripped below; a metal bonded into the main fragment means this is not a
    # small-molecule drug candidate.
    if not _is_organic(_largest_fragment(mol)):
        return fail("organometallic_core", n_frags)

    try:
        mol = rdMolStandardize.Cleanup(mol)
        mol = rdMolStandardize.MetalDisconnector().Disconnect(mol)
        parent = rdMolStandardize.LargestFragmentChooser().choose(mol)
        if parent is None:
            return fail("no_parent_fragment", n_frags)
        charged_before = any(a.GetFormalCharge() != 0 for a in parent.GetAtoms())
        parent = rdMolStandardize.Uncharger().uncharge(parent)
        tautomerized = False
        if canonical_tautomer and parent.GetNumHeavyAtoms() <= max_heavy_atoms:
            parent = rdMolStandardize.TautomerEnumerator().Canonicalize(parent)
            tautomerized = True
        Chem.SanitizeMol(parent)
    except (Chem.rdchem.MolSanitizeException, ValueError, RuntimeError) as exc:
        return fail(f"standardization_error:{type(exc).__name__}", n_frags)

    if parent.GetNumHeavyAtoms() < min_heavy_atoms:
        # Guard against a desalting step that has eaten the actual molecule, and against
        # fragments too small to be a hERG-blocking drug candidate in the first place.
        return fail("too_few_heavy_atoms", n_frags)
    if not _is_organic(parent):
        return fail("inorganic_or_organometallic", n_frags)

    inchikey = Chem.MolToInchiKey(parent)
    if not inchikey:
        return fail("inchikey_failed", n_frags)

    return StandardizationResult(
        input_smiles=smiles,
        parent_smiles=Chem.MolToSmiles(parent),
        inchikey=inchikey,
        inchikey_skeleton=inchikey.split("-")[0],
        n_input_fragments=n_frags,
        was_desalted=n_frags > 1,
        was_neutralized=charged_before,
        tautomer_canonicalized=tautomerized,
        heavy_atoms=parent.GetNumHeavyAtoms(),
        mol_wt=float(Descriptors.MolWt(parent)),
        failure_reason=None,
    )


def standardize_frame(
    df: pd.DataFrame,
    smiles_col: str = "canonical_smiles",
    canonical_tautomer: bool = False,
) -> pd.DataFrame:
    """Standardise a whole activity table, caching per unique input SMILES.

    ChEMBL repeats the same SMILES across many activity rows, so standardising unique
    strings first turns ~40k calls into ~10k.
    """
    unique = df[smiles_col].dropna().astype(str).unique()
    log.info("Standardising %d unique SMILES (from %d rows)", len(unique), len(df))
    cache = {s: standardize_smiles(s, canonical_tautomer=canonical_tautomer) for s in unique}
    std = pd.DataFrame([vars(cache[s]) for s in unique]).rename(columns={"input_smiles": smiles_col})
    merged = df.merge(std, on=smiles_col, how="left")
    n_failed = int(merged["failure_reason"].notna().sum())
    if n_failed:
        log.info("Standardisation failed on %d rows: %s", n_failed,
                 merged["failure_reason"].value_counts().to_dict())
    return merged
