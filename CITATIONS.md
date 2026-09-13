# Citations

Only sources that were actually used. Nothing here is padding, and no claim in this repo
rests on a reference I have not read at least in the part I rely on.

## Data

- **ChEMBL** — Zdrazil B, Felix E, Hunter F, et al. The ChEMBL Database in 2023: a drug
  discovery platform spanning multiple bioactivity data types and time periods.
  *Nucleic Acids Res.* 2024;52(D1):D1180–D1192. doi:10.1093/nar/gkad1004
  Target **CHEMBL240** (human KCNH2). Release used is recorded per run in
  `data/raw/activities_CHEMBL240.manifest.json` and `results/run_info.json`.
  Licence: CC BY-SA 3.0.
- **CiPA compound list and risk categories** — the official CiPA posting,
  <https://cipaproject.org/wp-content/uploads/2016/05/CiPA-Compounds.pdf> (as of
  2016-05-10), with the programme described in Colatsky T, Fermini B, Gintant G, et al.
  The Comprehensive in Vitro Proarrhythmia Assay (CiPA) initiative — update on progress.
  *J Pharmacol Toxicol Methods.* 2016;81:15–20. doi:10.1016/j.vascn.2016.06.002
- **Effective free therapeutic plasma concentrations and multi-channel block** — the FDA
  CiPA repository, <https://github.com/FDA/CiPA>,
  `AP_simulation/data/newCiPA.csv`. Per-cell provenance in
  `data/reference/cipa_drugs.source.md`.
- **PubChem** — Kim S, Chen J, Cheng T, et al. PubChem 2023 update.
  *Nucleic Acids Res.* 2023;51(D1):D1373–D1380. Used to resolve drug names to structures.
- **Crumb WJ Jr, Vicente J, Johannesen L, Strauss DG.** An evaluation of 30 clinical
  drugs against the proposed ion channel panel (CiPA). *J Pharmacol Toxicol Methods.*
  2016;81:251–262. The origin of the multi-channel measurements — cited as the origin,
  **not** as a direct read: the values in this repo come from the FDA repository, which
  states that some have been revised and that the hERG numbers were replaced with FDA
  White Oak data.

## Pharmacology and the clinical question

- **Redfern WS, Carlsson L, Davis AS, et al.** Relationships between preclinical cardiac
  electrophysiology, clinical QT interval prolongation and torsade de pointes for a broad
  range of drugs. *Cardiovasc Res.* 2003;58(1):32–45. doi:10.1016/S0008-6363(02)00846-5
  The safety-margin argument: IC50 relative to free therapeutic exposure separates
  clinical risk far better than IC50 alone. This is why the project reports a margin and
  not only a potency.
- **Cavalli A, Poluzzi E, De Ponti F, Recanatini M.** Toward a pharmacophore for drugs
  inducing the long QT syndrome: insights from a CoMFA study of hERG K+ channel blockers.
  *J Med Chem.* 2002;45(18):3844–3853. The "lipophilic base with aromatic rings"
  pharmacophore that motivates the descriptor choice.
- **Aronov AM.** Predictive in silico modeling for hERG channel blockers.
  *Drug Discov Today.* 2005;10(2):149–155.
- **Sanguinetti MC, Tristani-Firouzi M.** hERG potassium channels and cardiac arrhythmia.
  *Nature.* 2006;440(7083):463–469. Background on the channel and the mechanism.
- **Li Z, Ridder BJ, Han X, et al.** Assessment of an in silico mechanistic model for
  proarrhythmia risk prediction under the CiPA initiative.
  *Clin Pharmacol Ther.* 2019;105(2):466–475. doi:10.1002/cpt.1184
  The multi-channel, exposure-normalised alternative this project's hERG-only score is
  measured against.
- **Kramer J, Obejero-Paz CA, Myatt G, et al.** MICE models: superior to the HERG model in
  predicting torsade de pointes. *Sci Rep.* 2013;3:2100. Prior art for "hERG plus
  Cav1.2 beats hERG alone".

## Data quality and the noise floor

- **Kalliokoski T, Kramer C, Vulpetti A, Gedeck P.** Comparability of mixed IC50 data — a
  statistical analysis. *PLoS One.* 2013;8(4):e61007.
  Heterogeneous public IC50 data carries roughly 0.6–0.7 log units of noise. This project
  measures its own noise floor rather than quoting that figure, and compares the two.
- **Kramer C, Kalliokoski T, Gedeck P, Vulpetti A.** The experimental uncertainty of
  heterogeneous public Ki data. *J Med Chem.* 2012;55(11):5165–5173.
- **Cortés-Ciriano I, Bender A.** Deep confidence: a computationally efficient framework
  for calculating reliable prediction errors for deep neural networks.
  *J Chem Inf Model.* 2019;59(3):1269–1281. Conformal prediction applied to
  bioactivity models.

## Evaluation methodology

- **Bemis GW, Murcko MA.** The properties of known drugs. 1. Molecular frameworks.
  *J Med Chem.* 1996;39(15):2887–2893. The scaffold definition used for the split.
- **Sheridan RP.** Time-split cross-validation as a method for estimating the goodness of
  prospective prediction. *J Chem Inf Model.* 2013;53(4):783–790.
  Why the temporal split is the most honest of the three protocols.
- **Vovk V, Gammerman A, Shafer G.** *Algorithmic Learning in a Random World.*
  Springer, 2005. The conformal prediction framework.
- **Angelopoulos AN, Bates S.** A gentle introduction to conformal prediction and
  distribution-free uncertainty quantification. arXiv:2107.07511, 2021.
  The finite-sample quantile correction and the Mondrian variant as implemented here.
- **Vazquez J, Facelli JC.** Conformal prediction in clinical medical sciences.
  *J Healthc Inform Res.* 2022;6(3):241–252. Marginal vs conditional coverage.
- **Saito T, Rehmsmeier M.** The precision-recall plot is more informative than the ROC
  plot when evaluating binary classifiers on imbalanced datasets.
  *PLoS One.* 2015;10(3):e0118432. Why average precision leads the classification table.
- **Van Calster B, McLernon DJ, van Smeden M, et al.** Calibration: the Achilles heel of
  predictive analytics. *BMC Med.* 2019;17(1):230.
  Why a model can rank well and still be unusable.
- **Varma S, Simon R.** Bias in error estimation when using cross-validation for model
  selection. *BMC Bioinformatics.* 2006;7:91. Why tuning happens inside training folds.
- **Jiang D, Wu Z, Hsieh CY, et al.** Could graph neural networks learn better molecular
  representation for drug discovery? A comparison study of descriptor-based and
  graph-based models. *J Cheminform.* 2021;13(1):12.
  The basis for the pre-registered expectation that fingerprint models would match or
  beat a graph model at this data size.

## Software

- **RDKit** — Landrum G, et al. RDKit: Open-source cheminformatics.
  <https://www.rdkit.org>
- **scikit-learn** — Pedregosa F, et al. Scikit-learn: Machine learning in Python.
  *J Mach Learn Res.* 2011;12:2825–2830.
- **PyTorch** — Paszke A, et al. PyTorch: An imperative style, high-performance deep
  learning library. *NeurIPS* 2019.
- **Therapeutics Data Commons** — Huang K, Fu T, Gao W, et al. Therapeutics Data Commons:
  machine learning datasets and tasks for drug discovery and development. *NeurIPS
  Datasets and Benchmarks* 2021. Not used as a data source here; named in the report as
  the natural external comparison, with the caveat that its hERG sets derive from ChEMBL
  and would overlap this training data.
