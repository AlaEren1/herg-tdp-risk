# Data card

Three datasets are involved. Two are committed (small, cited, hand-verified); the large
one is downloaded reproducibly and never committed.

---

## 1. hERG bioactivities — ChEMBL (downloaded, not committed)

| | |
|---|---|
| Source | ChEMBL REST API, target `CHEMBL240` = *Voltage-gated inwardly rectifying potassium channel KCNH2*, *Homo sapiens* |
| Release | recorded per run in `data/raw/activities_CHEMBL240.manifest.json` and `results/run_info.json` |
| Raw scale | ~23k activity records over ~18k molecules and ~2.5k documents (exact counts in the manifest) |
| Types pulled | IC50, Ki, Kd |
| Licence | CC BY-SA 3.0 — see `data/LICENSE-DATA.md` |
| Committed? | **No.** `data/` is gitignored; the download is deterministic given a release. |

**What ends up in the model.** IC50 only, binding or functional assays, exact (`=`)
relations, within a plausible pIC50 window, standardised to one parent structure and
aggregated to one row per first-block InChIKey. Censored (`>`) records go to a separate
table used only as classification negatives. The full waterfall, with an accounting
invariant asserted at each step, is `results/tables/curation_waterfall.csv`.

**Known biases and quirks a user should expect.**

- **Publication bias toward actives.** Medicinal chemistry papers report compounds that
  were interesting. Inactives are under-represented relative to any real screening
  library, so class balance here is not the balance you would see prospectively.
- **Analogue series dominate.** Public data comes in families around a scaffold, which is
  why a Tanimoto k-NN is a strong baseline and why a random split is badly optimistic.
- **Assay heterogeneity.** Different cell lines (HEK293, CHO), formats (manual patch
  clamp, automated patch, rubidium/thallium flux, radioligand binding), voltage protocols
  and temperatures. Measured offsets between IC50 and Ki/Kd are in
  `results/tables/assay_technology_offset.csv`.
- **Measurement noise.** The pooled within-compound SD across independent papers is
  estimated per run and reported as the experimental noise floor.
- **Stereochemistry collapsed** by the deduplication key (see `docs/DECISIONS.md`, D-004).
- **Target-annotation quality.** Records are kept only above a ChEMBL confidence score
  threshold, and the target id is re-checked in code because aggregate and ortholog
  targets exist (e.g. guinea-pig hERG, selectivity groups) and pollute naive searches.

---

## 2. CiPA reference panel — `data/reference/cipa_drugs.csv` (committed, 28 rows)

| Column | Source |
|---|---|
| `drug`, `cipa_set` | the CiPA training (12) / validation (16) split |
| `tdp_category` | the official CiPA compound list PDF — high / intermediate / low |
| `pubchem_cid`, `inchikey`, `smiles` | PubChem PUG-REST by drug name |
| `chembl_id` | ChEMBL molecule lookup by InChIKey |
| `eftpc_nm` | FDA/CiPA repository, `AP_simulation/data/newCiPA.csv`, column `therapeutic` (nM) |

Per-cell provenance — every URL fetched, which column came from which source, and why any
cell is empty — is in `data/reference/cipa_drugs.source.md`.

**Two notes that matter for interpretation.**

- A reported disagreement about droperidol, pimozide and astemizole (intermediate vs high)
  **turned out not to exist**: the official CiPA PDF has no text layer, so its content
  streams were decompressed and read directly, and all three are Intermediate. Two
  independent sources then agree on all 28 rows.
- **The labels are expert consensus, not measurements**, and they were assigned by people
  who had already seen the hERG data. There is therefore mild circularity in using them to
  judge a hERG model, and it is stated in the report rather than hidden.

**Size warning.** n = 28 across 3 ordinal categories. Confidence intervals on anything
computed here are wide. This panel can show whether a ranking is good or poor; it cannot
establish an effect size.

---

## 3. Multi-channel block — `data/reference/fda_cipa_multichannel.csv` (committed, 147 rows)

Per-drug IC50 and Hill coefficients across eight currents (hERG, peak and late I_Na,
I_CaL / Cav1.2, I_to / Kv4.3, I_K1 / Kir2.1, I_Ks), read from the FDA/CiPA repository.

Read before using it:

- The measurements **originate** with Crumb et al. 2016, but the FDA repository states
  that some values have been revised since publication and that the hERG values were
  replaced with FDA White Oak data. The file is therefore named after the repository, not
  the paper, and must not be cited as a direct read of Crumb 2016.
- The source file carries **two disagreeing hERG columns**; they are kept as separate
  labelled channels (`hERG_staticHillFit` and `hERG_CiPAdynamicModel`) rather than
  averaged, because they come from different fitting models.
- A zero in the source means **"not fitted"**, not "IC50 = 0". Those 77 drug/channel pairs
  were dropped rather than written as zeros, so a missing row means *not determined*.
- Some surviving values are extrapolations from negligible block (e.g. sotalol against
  I_to, ~4.3 × 10⁷ nM) and should be read as "no meaningful block", not as data.

---

## Privacy

No human-subject, patient-level or otherwise sensitive data is used anywhere in this
project. Every source is a public research database.
