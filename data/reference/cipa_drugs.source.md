# Provenance for `cipa_drugs.csv` and `fda_cipa_multichannel.csv`

> **File renamed 2026-09-13.** The multi-channel table was first written as
> `crumb2016_multichannel.csv`, but as section 6 below explains, its numbers were read
> from the FDA/CiPA repository - which has revised some of them and replaced the hERG
> values with FDA White Oak data - and **not** from Crumb et al. 2016 directly. Keeping
> the old filename would have credited numbers to a paper they did not come from, so the
> file is now `fda_cipa_multichannel.csv`. Mentions of the old name below refer to it.

Built 2026-09-13. Every value in both CSVs was fetched from a network source during
that one session. Nothing was typed from memory or recalled. Where a value could not
be fetched, the cell was left empty rather than filled with an approximation.

## 1. URLs actually fetched

Identifiers, one call per drug (28 calls):

- `https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/<name>/property/SMILES,ConnectivitySMILES,MolecularFormula,MolecularWeight,InChIKey/JSON`
- `https://www.ebi.ac.uk/chembl/api/data/molecule.json?molecule_structures__standard_inchi_key=<INCHIKEY>` (28 calls)

TdP risk category:

- `https://cipaproject.org/wp-content/uploads/2016/05/CiPA-Compounds.pdf` — **primary
  source used for `tdp_category`.** The PDF has no usable text layer for the fetch
  tool's converter, so its content streams were inflated locally (zlib) and the text
  operators read directly. The full decoded text is 432 bytes and is quoted verbatim
  in section 4 below.
- `https://raw.githubusercontent.com/FDA/CiPA/Model-Validation-2018/AP_simulation/data/newCiPA.csv`
  — independent corroboration of every category (integer `CiPA` column, 2=high,
  1=intermediate, 0=low) **and the source of `eftpc_nm`.**
- `https://pmc.ncbi.nlm.nih.gov/articles/PMC11224897/` — read; Table 1 gives categories
  and Cmax (nM). Used only as a third cross-check, not as a source of any cell.
- `https://pmc.ncbi.nlm.nih.gov/articles/PMC6492074/` (Li Z et al. 2019, Clin Pharmacol
  Ther) — fetched twice. The main text confirms the 12/16 training/validation split and
  the three risk categories but contains **no per-drug table**; the per-drug values live
  in Supplementary Text S2, which is not reachable at that URL. No cell came from here.
- `https://synapse.koreamed.org/articles/1111907` — fetched. Confirms the 12-drug
  training and 16-drug validation membership, and that each drug carries an H/I/L mark,
  but the converter could not render the per-drug marks and the article carries no Cmax
  values. No cell came from here.
- `https://www.frontiersin.org/journals/pharmacology/articles/10.3389/fphar.2019.01419/xml`
  — Han et al. 2019 (the Bnet paper), full XML downloaded and searched locally.
- `https://pmc.ncbi.nlm.nih.gov/articles/PMC6889857/` — the same Han et al. paper on PMC.

EFTPC attempts:

- `https://pubchem.ncbi.nlm.nih.gov/rest/pug/assay/aid/1207258/CSV` — HTTP 200 but the
  table contains **exactly one compound** (SID 103164951 / CID 4946, EFTPC = 19 nM),
  which is not a CiPA panel drug. Useless for this panel.
- `https://pubchem.ncbi.nlm.nih.gov/rest/pug/assay/aid/1207258/description/JSON` — read.
  It identifies the assay's upstream source as ChEMBL `CHEMBL3430680`, from Mirams et al.
  2011, Cardiovasc Res 91:53-61, and defines EFTPC as "the concentration of unbound
  compound in the blood plasma at therapeutic dose (mean of range)".
- `https://www.ebi.ac.uk/chembl/api/data/activity.json?assay_chembl_id=CHEMBL3430680&limit=200`
  — `total_count = 1` (CHEMBL27, 19 nM). The ChEMBL assay is likewise a single-row stub.
  So route 3a in the brief is a dead end, and `eftpc_nm` came from the FDA repo instead.

FDA/CiPA repository enumeration and supporting files:

- `https://api.github.com/repos/FDA/CiPA/git/trees/master?recursive=1`
- `https://api.github.com/repos/FDA/CiPA/branches`
- `https://api.github.com/repos/FDA/CiPA/git/trees/<branch>?recursive=1` for
  `Model-Validation-2018`, `Lab_Specific_Validation_Calibration_2020`, `BHM_PS_2020`,
  `Systematic_Strategy_hERG_Block_2020`, `UMDCERSI`
- `https://raw.githubusercontent.com/FDA/CiPA/master/AP_simulation/data/CiPA_training_drugs.csv`
- `https://raw.githubusercontent.com/FDA/CiPA/master/AP_simulation/README.md` — **the unit
  authority.** It states that dose is "interpreted as multiples of the therapeutic
  concentration (nM) listed in data/CiPA_training_drugs.csv".
- `https://raw.githubusercontent.com/FDA/CiPA/master/AP_simulation/funs/get_pars.R`
- `https://raw.githubusercontent.com/FDA/CiPA/master/Hill_fitting/data/Li2017_IC50.csv`
- `https://raw.githubusercontent.com/FDA/CiPA/master/Hill_fitting/data/README.md`
- `https://raw.githubusercontent.com/FDA/CiPA/master/Hill_fitting/data/mergedpatchclampdata-20160514.csv`
- `https://raw.githubusercontent.com/FDA/CiPA/master/Hill_fitting/results/quinidine/IC50_optimal.csv`
- `https://raw.githubusercontent.com/FDA/CiPA/Model-Validation-2018/Hill_Fitting/data/manual_validationdrug_block.csv`
- `https://raw.githubusercontent.com/FDA/CiPA/BHM_PS_2020/Protocol_Simulation/Protocol_Simulation/Input/drug_cmaxes/cipa_drug_information.csv`
- `https://cipaproject.org/wp-content/uploads/2016/12/Crumb-30-drugs-on-CiPA-ion-channels-J-Pharm-Tox-Sci-2016-proof-ahead-of-print.pdf`
  — **not fetched.** Once the FDA repo yielded the same measurements in machine-readable
  form, digitising the PDF was unnecessary. No cell claims Crumb 2016 as a direct read.

## 2. Which column came from which source

| column | source |
|---|---|
| `drug` | the 28-name row set supplied in the task brief; independently confirmed complete and exactly 28 by the CiPA compounds PDF (see section 4) |
| `cipa_set` | the task brief's training(12)/validation(16) split; membership corroborated by the KoreaMed article and by Han et al. 2019 |
| `tdp_category` | CiPA-Compounds.pdf (CiPA, as of 2016-05-10) |
| `tdp_category_source` | constant tag naming that PDF |
| `category_conflict` | empty for all 28 rows — the two category sources agreed on every drug |
| `pubchem_cid`, `inchikey`, `smiles` | PubChem PUG-REST, one call per drug name |
| `chembl_id` | ChEMBL REST, looked up by the PubChem InChIKey |
| `eftpc_nm` | FDA/CiPA `newCiPA.csv`, column `therapeutic`, units nM |
| `eftpc_source` | constant tag naming that file and column |

## 3. Which PubChem SMILES field was used

PubChem has renamed these properties. Requesting the legacy names
`CanonicalSMILES,IsomericSMILES` returns HTTP 200, but the JSON keys that actually come
back are **`SMILES`** and **`ConnectivitySMILES`** — the legacy names are silently
remapped and never appear in the response. Confirmed by requesting both spellings for
quinidine and getting byte-identical payloads.

The `smiles` column holds the value of the **`SMILES`** key, which is the
stereochemistry-bearing string (the former `IsomericSMILES`). `ConnectivitySMILES` (the
former `CanonicalSMILES`, stereochemistry stripped) was also retrieved and is preserved
in the session's intermediate `ids.json`, but is not in this CSV.

Anyone re-running this should request `SMILES`, not `IsomericSMILES`, and should not
assume a key named `CanonicalSMILES` will exist in the response.

## 4. The CiPA compounds PDF, decoded verbatim

This is the entire text content of `CiPA-Compounds.pdf`, exactly as decoded:

> CiPA Compounds *As of May 10, 2016 High TdP Risk Azimilide Bepridi l Dofetilide
> Ibutilide Quinidine Vandetanib Disopyramide* D,l Sotalol Intermediate TdP Risk
> Astemizole Chlorpromazine Cisapride Clarithromycin Clozapine Domperidone Droperidol
> Terfenadine Pimozide Risperidone Ondansetron No or Very Low TdP Risk Diltiazem
> Loratadine Metoprolol Mexiletine Nifedipine Nitrendipine Ranolazine Tamoxifen Verapamil

Notes on this text:

- 8 high + 11 intermediate + 9 low = 28, and the names are exactly the 28 in the task
  brief's row set. This is an independent confirmation of the row set.
- "Bepridi l" is a glyph-spacing artefact of the decode, not a different compound.
- The document lists **"D,l Sotalol"**, i.e. the racemate. See section 6.
- "Disopyramide*" carries an asterisk whose footnote is **not present** anywhere in the
  PDF's text layer. The only other asterisk is the "*As of May 10, 2016" date note in
  the header. The meaning of the disopyramide asterisk is therefore **unresolved**. It
  does not affect the category — disopyramide sits under the "High TdP Risk" heading in
  the PDF and is coded `CiPA = 2` (high) in the FDA file.

## 5. Droperidol, pimozide and astemizole: resolved as INTERMEDIATE

The brief flagged a suspected discrepancy: two secondary sources label these three
drugs intermediate, while Han et al. 2019 "appeared to label them HIGH".

**Resolution: all three are INTERMEDIATE. The suspected discrepancy does not exist.**

Three independently fetched sources agree:

1. The official `CiPA-Compounds.pdf` lists Astemizole, Droperidol and Pimozide under the
   "Intermediate TdP Risk" heading (quoted in full in section 4).
2. FDA/CiPA `newCiPA.csv` codes all three `CiPA = 1`, i.e. intermediate.
3. PMC11224897 Table 1 places all three in the intermediate-risk row.

On Han et al. 2019 specifically, and this is worth recording because it is a
**caution about fetch-tool summaries**: an LLM-summarised fetch of the PMC copy
(PMC6889857) asserted that "the paper categorizes these three drugs as **high-risk**"
while simultaneously admitting it could not reproduce the paper's table. That assertion
is false. Downloading the publisher XML
(`10.3389/fphar.2019.01419/xml`) and searching the text locally shows the paper does not
assign categories at all — it *adopts* CiPA's:

> "we compared the predictability of Bnet and TMS for the 12 training and 16 validation
> CiPA drugs which were **pre-classified into three categories according to the known
> TdP risks (low, intermediate, and high risk) by CiPA**"

> "The CiPA have chosen 12 training and 16 validation drugs which have been classified by
> a team of clinical cardiologists and electrophysiologists into three categories
> according to the known TdP risks (high, intermediate, and low risk) (Colatsky et al.,
> 2016)."

Furthermore, the paper's own list of drugs it found *misclassified* by its metrics names
tamoxifen, metoprolol, clarithromycin, domperidone and risperidone — not droperidol,
pimozide or astemizole. And the hERG IC50 table in that paper lists the validation drugs
grouped by category, with Droperidol, Pimozide and Astemizole sitting inside the
intermediate block between Domperidone and Clozapine.

Conclusion: the "Han et al. says HIGH" claim was an artefact of a summarising fetch, not
a real disagreement in the literature. `category_conflict` is therefore empty for all 28
rows, including these three.

## 6. Ambiguous name-to-compound choices

All 28 PubChem name lookups returned exactly **one** property record, and all 28 ChEMBL
InChIKey lookups returned exactly **one** molecule, so no row required picking between
competing hits. The following choices are still worth stating explicitly:

- **sotalol** → CID 5253, `ZBMZVLHSJCTVON-UHFFFAOYSA-N`, ChEMBL471. Stereochemically
  unspecified, i.e. the racemate. This **matches** the CiPA PDF, which names "D,l
  Sotalol". No separate d- or l-sotalol entry was requested or used.
- **nitrendipine** → CID 4507, `PVHUJELLJLJGLN-UHFFFAOYSA-N`, ChEMBL475534. Nitrendipine
  has a stereocentre at C4 of the dihydropyridine ring, but the PubChem record for the
  plain name is the unspecified/racemic form, which is what the marketed drug is. Used
  as returned.
- **nifedipine** → CID 4485. Achiral, no ambiguity.
- **tamoxifen** → CID 2733526, `NKANXQFJJICGDU-QPLCGJKRSA-N`, ChEMBL83. This is the
  (Z)-isomer, which is the drug. The InChIKey's second block is not `UHFFFAOYSA`,
  confirming defined stereochemistry.
- **quinidine** → CID 441074, `LOUPRKONTZGTKE-LHHVKLHASA-N`, ChEMBL1294. Quinidine and
  quinine are diastereomers sharing the InChIKey *skeleton* block `LOUPRKONTZGTKE`; they
  differ in the stereo block. ChEMBL's lookup on the full key returned ChEMBL1294, whose
  `pref_name` is QUINIDINE, so the diastereomer was not confused.
- **cisapride** → CID 6917698, `DCSUBABJRXZOMT-IRLDBZIGSA-N`. Stereo-defined (cis).
- **diltiazem** → CID 39186, `HSUGRBWQSSZJOP-RTWAWAEBSA-N`. The (2S,3S) / d-cis form.
- **azimilide** → CID 9571004, stereo block `PCLIKHOPSA` (defined E/Z geometry).
- **clozapine** → CID 135398737. PubChem retired an older clozapine CID; this is the
  current one, returned live by the name lookup.
- **clarithromycin** → CID 84029, stereo block `KCBOHYOISA`.

## 7. Empty cells and why

**`cipa_drugs.csv` has no empty cells other than `category_conflict`.**

- `category_conflict` — empty in all 28 rows. This is a genuine "no conflict found",
  not a failure to look: two independent sources were compared drug by drug and agreed
  28/28. See section 5.
- `drug`, `cipa_set`, `tdp_category`, `tdp_category_source`, `pubchem_cid`, `inchikey`,
  `smiles`, `chembl_id`, `eftpc_nm`, `eftpc_source` — all 28 rows populated.

## 8. EFTPC: what was read and in what units

`eftpc_nm` is the `therapeutic` column of FDA/CiPA `newCiPA.csv`.

**No unit conversion was performed.** The values are written exactly as they appear in
the file. The units are nanomolar, established from the FDA's own
`AP_simulation/README.md`, which describes the dose argument as "multiples of the
therapeutic concentration (nM) listed in data/CiPA_training_drugs.csv" — the same
`therapeutic` column, in the same schema, in the sibling file on `master`.

Two consistency checks were run and both passed:

- For the 12 training drugs, `newCiPA.csv` and `master`'s `CiPA_training_drugs.csv` carry
  identical `therapeutic` values (quinidine 3237, bepridil 33, dofetilide 2, sotalol
  14690, chlorpromazine 38, cisapride 2.6, terfenadine 4, ondansetron 139, diltiazem 122,
  mexiletine 4129, ranolazine 1948.2, verapamil 81).
- All 28 values agree with the "Cmax (nM)" column of PMC11224897 Table 1, to that table's
  rounding (e.g. this file's droperidol 6.33 vs its 6.3; pimozide 0.431 vs 0.43;
  vandetanib 255.4 vs 255).

**Do not use the neighbouring `freedrug` / `freedrugStrauss` columns of `newCiPA.csv`
as if they were nM.** They are inconsistent across rows: for the training drugs they
appear to be micromolar (quinidine `freedrug` 3.237 against `therapeutic` 3237), while
for several validation drugs they equal `therapeutic` outright (pimozide 0.431, clozapine
71, metoprolol 1800), and for a few they match neither (terfenadine 0.009 vs 4,
droperidol 16 vs 6.33). Only `therapeutic` is documented by the FDA README and only
`therapeutic` is what the simulation code consumes. The other two columns were
deliberately not used.

## 9. Do-not-trust list / secondary-source warnings

`cipa_drugs.csv`:

- Nothing in this file came from a secondary re-tabulation. Categories are from CiPA's
  own compounds list; EFTPC is from the FDA's own simulation input file; identifiers are
  from PubChem and ChEMBL directly. PMC11224897 was used only to cross-check values
  already obtained elsewhere, and no cell derives from it.
- One honest caveat on `eftpc_nm`: the FDA `newCiPA.csv` is authoritative as *the input
  the CiPA in-silico model was actually run with*, which is what this project wants. It
  is not a pharmacokinetic measurement, and the file itself cites no per-drug primary PK
  reference. If a specific drug's EFTPC ever becomes load-bearing for a clinical claim,
  trace it back to the PK literature for that drug rather than citing this CSV.
- `cipa_set` is the one column with no primary-source citation of its own. The brief
  supplied the split as already verified from two sources; the KoreaMed article and Han
  et al. 2019 both confirm a 12/16 split with the same membership, but neither was
  machine-read drug by drug here. Note that PMC11224897's Table 1 uses a *different*
  training/testing split (it puts domperidone, risperidone and tamoxifen in training and
  disopyramide in testing) — that is a paper-specific re-split, not the CiPA one, and it
  was not used.

`crumb2016_multichannel.csv` — **read this before using it:**

- The filename says Crumb 2016, but **the Crumb 2016 PDF was never fetched.** Every row
  comes from
  `https://raw.githubusercontent.com/FDA/CiPA/Model-Validation-2018/AP_simulation/data/newCiPA.csv`,
  as recorded in each row's `source_url`.
- Per the FDA's `Hill_fitting/data/README.md`, the underlying patch-clamp measurements
  are Crumb et al. 2016 "Note that some of the data have been updated since publication
  of this article", **and the hERG data were replaced with FDA White Oak data.** So these
  are not verbatim Crumb 2016 published numbers.
- The file contains **two different hERG channels on purpose**, because `newCiPA.csv` has
  two hERG columns that disagree. `hERG_staticHillFit` is the `wendyhERGIC50`/`wendyhERGh`
  pair, which matches `Li2017_IC50.csv`'s `hERG_IC50` (e.g. dofetilide 4.87 nM).
  `hERG_CiPAdynamicModel` is the `hERGIC50`/`hERGh` pair, which differs (dofetilide 1.46
  nM) and is tied to the dynamic hERG Markov model. **For a conventional static hERG
  IC50, use `hERG_staticHillFit`.** Do not average or mix the two.
- In `newCiPA.csv`, `0` means "Hill fitting not performed for this drug/channel", not
  "IC50 = 0". 77 such drug/channel pairs were **dropped** rather than written as zeros.
  147 rows remain, covering all 28 drugs. Absence of a row means not determined.
- `ic50_nm` values are copied verbatim with no rounding and no unit conversion; the
  file's IC50 units are nM, consistent with `Li2017_IC50.csv` and the `IC50_optimal.csv`
  fit outputs. Some values are enormous (e.g. sotalol Ito 4.3e7 nM) because they are
  extrapolations from negligible block, not real measured potencies — treat any IC50
  far above the tested concentration range as "no meaningful block", not as data.
- `flecainide` is present in `newCiPA.csv` but was excluded: it is not one of the 28
  CiPA panel drugs, and its `therapeutic` value in that file is 0.

## 10. Reproducing this

The PubChem/ChEMBL fetch, the PDF stream decode, and both CSV assemblies were done by
throwaway scripts in the session scratchpad, not committed here. They are trivial to
rewrite from the URL list in section 1. The only non-obvious steps are (a) requesting
`SMILES` rather than `IsomericSMILES` from PubChem, and (b) that `CiPA-Compounds.pdf`
needs its Flate streams inflated locally because the text does not survive HTML-oriented
PDF conversion.
