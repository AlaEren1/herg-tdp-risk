# Data licences and attribution

The **code** in this repository is MIT-licensed (see `../LICENSE`). The **data** it uses
is not mine and carries its own terms. They are different licences on purpose, and the
distinction matters if you reuse anything here.

## ChEMBL bioactivity data (downloaded at runtime into `data/raw/`)

- Source: ChEMBL, EMBL-EBI. Release recorded per run in
  `data/raw/activities_CHEMBL240.manifest.json` and in `results/run_info.json`.
- Retrieved through the public ChEMBL REST API: <https://www.ebi.ac.uk/chembl/api/data/>
- Licence: **Creative Commons Attribution-ShareAlike 3.0 Unported (CC BY-SA 3.0)**.
  Anything you redistribute that is derived from the ChEMBL data itself carries the same
  share-alike condition.
- Cite: Zdrazil B, Felix E, Hunter F, et al. *The ChEMBL Database in 2023: a drug
  discovery platform spanning multiple bioactivity data types and time periods.*
  Nucleic Acids Res. 2024;52(D1):D1180-D1192.

No ChEMBL data is committed to this repository; `data/raw/` is gitignored and the
download is reproducible from `src/chembl.py`.

## CiPA reference panel (`data/reference/cipa_drugs.csv`) — committed

- TdP risk categories: the official CiPA compound list
  (<https://cipaproject.org/wp-content/uploads/2016/05/CiPA-Compounds.pdf>), with the
  scientific background in Colatsky T, Fermini B, Gintant G, et al. *The Comprehensive
  in Vitro Proarrhythmia Assay (CiPA) initiative - Update on progress.* J Pharmacol
  Toxicol Methods. 2016;81:15-20.
- Structures and identifiers: PubChem PUG-REST, cross-referenced to ChEMBL by InChIKey.
  PubChem data is in the public domain; the underlying depositor records may carry their
  own terms.
- Effective free therapeutic plasma concentrations: the FDA/CiPA repository
  (<https://github.com/FDA/CiPA>), `AP_simulation/data/newCiPA.csv`, column `therapeutic`.
  That repository is **GPL-3.0** for its code; the data tables are US government work.
- Per-cell provenance, including which sources were unreachable and what was therefore
  left empty, is in `data/reference/cipa_drugs.source.md`.

## FDA/CiPA multi-channel block table (`data/reference/fda_cipa_multichannel.csv`) — committed

- Source: the same FDA/CiPA repository file. The measurements originate with Crumb WJ Jr,
  Vicente J, Johannesen L, Strauss DG. *An evaluation of 30 clinical drugs against the
  proposed ion channel panel (CiPA).* J Pharmacol Toxicol Methods. 2016, **but** the FDA
  repository states that some values have been revised since publication and that the
  hERG values were replaced with FDA White Oak data. The file is therefore named after
  the FDA repository, not the paper, and must not be cited as a direct read of Crumb 2016.
