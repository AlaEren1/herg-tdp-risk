# Walkthrough: what every module does, and why it does it that way

This is the document to read before you talk about this project to anyone. It goes module
by module, names each concept so you can look it up, and ends each section with the
questions an interviewer is likely to ask about that part. If you cannot answer those
questions, that section is where to spend your reading time.

The order below is the order data flows, which is also the order the commits were made.

---

## 0. The question the whole repo answers

Blocking the **hERG** potassium channel (gene *KCNH2*) delays cardiac repolarisation.
On the ECG that shows up as a **prolonged QT interval**, and it can degenerate into
**torsades de pointes (TdP)** — a polymorphic ventricular tachycardia that can become
ventricular fibrillation. Terfenadine, astemizole and cisapride were all withdrawn for
this. Because of it, ICH S7B/E14 made a hERG assay a gate every candidate drug passes
through, and hERG liability is one of the standard reasons a molecule is dropped early.

So the project asks two things, in order:

1. **A modelling question.** Can hERG IC50 be predicted from chemical structure alone,
   using only public data, honestly evaluated? How does that compare to the simplest
   thing that could work?
2. **A pharmacology question.** Does a hERG prediction actually rank *drugs* by their
   *clinical* TdP risk? This is not the same question, and the answer is not the same.

**Concepts:** hERG / KCNH2, QT prolongation, torsades de pointes, ICH S7B and E14, the
CiPA initiative.

---

## 1. `src/config.py` — configuration and run provenance

Everything tunable lives in `config.yaml`. Every run writes `results/run_info.json`
containing the config, the seed, the git commit, the Python and package versions, the
ChEMBL release and the runtime.

**Why it matters:** a number you cannot trace back to the code and settings that produced
it is not a result, it is an anecdote. Six months from now "RMSE was 0.65" is unusable
unless you can also say *which* data snapshot, *which* seed and *which* code produced it.

**Concept:** reproducibility, provenance, seeding every RNG (`random`, `numpy`, `torch`).

**Interviewer may ask:** *What exactly would you need to reproduce a number from this
repo?* → the git commit, `run_info.json`, and the ChEMBL release recorded in the raw
manifest. The raw data is not committed but the download is deterministic given a release.

---

## 2. `src/chembl.py` — getting the data, with a manifest

Pages the ChEMBL REST API for every activity record against target **CHEMBL240**
(human KCNH2), caches to parquet, and writes a manifest: ChEMBL release, retrieval
timestamp, row count, unique molecules, unique documents, and a SHA-256 of the payload.

Two deliberate choices:

- **Not using `chembl_webresource_client`.** Its last release was 2024 and its declared
  Python support stops at 3.11. Paging a documented REST API is ~50 lines and depends
  only on `requests`.
- **`limit` is capped at 1000 by the server** regardless of what you ask for, so the code
  follows the `page_meta.next` link rather than computing offsets itself.

**Why the manifest matters:** ChEMBL releases every few months and the same query then
returns more rows. Without recording the release, your pipeline silently changes its
answer under you.

**Concepts:** REST pagination, content hashing, caching as a reproducibility boundary,
exponential backoff on transient HTTP failures.

**Interviewer may ask:** *What happens to your results when ChEMBL updates?* → nothing,
until someone passes `--refresh-data`; then the manifest records a new release and the
numbers are expected to move.

---

## 3. `src/standardize.py` — one molecule per compound

Raw ChEMBL SMILES go through: organometallic rejection → `Cleanup` → metal disconnection
→ largest-fragment selection (desalting) → charge neutralisation → optional tautomer
canonicalisation → canonical SMILES + InChIKey.

**The key decision: the deduplication key is the first block of the InChIKey**, the
"skeleton", which ignores stereochemistry, isotopes and protonation. So a free base, its
hydrochloride, its mesylate and its enantiomer all collapse to one row.

**Why:** ChEMBL holds the same drug many times over in different forms. If those do not
collapse *before* splitting, the same compound sits in train and test, and every metric
you report is inflated. This failure is invisible — the numbers just come out better.

**The trade-off, stated honestly:** hERG block genuinely can differ between enantiomers,
so collapsing them loses real information. It is the lesser error: leaving them apart
lets an enantiomer pair straddle a train/test split. The full InChIKey is kept in the
table so the decision can be revisited.

**A real bug this module had:** cisplatin, `[Pt](Cl)(Cl)(N)N`. RDKit's `Cleanup` already
disconnects metals internally, so by the time the code looked for a metal there was none
— the largest fragment was ammonia, and ammonia inherited cisplatin's IC50. The fix was
to reject metal-containing *cores* on the raw molecule, before any standardisation, while
still allowing metals that appear as separate counter-ions (sodium salts are legitimate).
`tests/test_curation.py` pins both halves of that behaviour.

**Concepts:** molecular standardisation, parent structure, desalting, InChIKey blocks,
tautomers, idempotence of a normalisation function.

**Interviewer may ask:** *How do you know two rows are the same compound?* and
*Why not just use the canonical SMILES?* → SMILES differ between a salt and a free base;
the InChIKey skeleton does not.

---

## 4. `src/curate.py` — the waterfall, and the number that caps the project

Filters raw records down to one row per compound and records **every** step in
`results/tables/curation_waterfall.csv`, asserting `rows_in == rows_out + rows_dropped`
at each one. The invariant is what makes the table trustworthy.

Four decisions to be able to defend:

1. **IC50 only in the regression target.** IC50 comes from functional/patch-clamp or
   binding assays; Ki and Kd come from radioligand binding. They measure related but
   different quantities with systematic offsets of roughly half a log unit. Pooling them
   adds rows *and* bias. Instead, compounds measured both ways produce a **Bland–Altman**
   figure that shows the offset — evidence instead of assertion.
2. **Censored values are kept, not discarded.** A record of `>30000 nM` is a confident
   statement that the compound is *inactive*. It has no exact pIC50, so putting 30000 in
   a regression target would be fabricating a measurement. It is excluded from regression
   and retained as a negative for the classification view. Using censored data correctly
   signals more statistical maturity than any model choice in the repo.
3. **Replicates aggregate by median**, not mean — one transcription error in one paper
   should not move a compound by two log units.
4. **The experimental noise floor is measured, not quoted.** Pooled within-compound
   standard deviation across independent papers. If a model predicted every compound's
   true value perfectly, its RMSE against a single measured value would still be about
   this. So it is the **ceiling on achievable accuracy**, it is drawn on every error plot,
   and a model within it has hit the data ceiling, not a modelling ceiling.
   (Kalliokoski et al. 2013 reported ~0.6–0.7 log units for heterogeneous public IC50
   data; this pipeline measures its own rather than citing theirs.)

**Concepts:** data curation waterfall, accounting invariants, censored / left- and
right-censored data, measurement error, irreducible error, Bland–Altman agreement.

**Interviewer may ask:** *What is the best RMSE anyone could get on this dataset?* → about
the noise floor. *Why not include the `>` values as 30 µM?* → because that is inventing a
measurement; they are used as classification negatives instead.

---

## 5. `src/features.py` — molecules to numbers

- **Morgan / ECFP4 count fingerprints, 2048 bits.** Each bit marks a circular atom
  environment up to two bonds out. Cheap, deterministic, strong at this data size.
  Limitation, named: **bit collisions** — different substructures can hash to one bit.
- **RDKit 2D descriptors** — size, lipophilicity (cLogP), polar surface area,
  aromaticity, rotatable bonds, complexity.
- **A basic-amine SMARTS proxy.** The classical hERG pharmacophore is a *lipophilic base
  with aromatic rings*: a protonated amine makes an electrostatic/cation–π contact in the
  pore, and lipophilic aromatic groups fill hydrophobic pockets. **RDKit cannot compute
  pKa**, so this is a SMARTS pattern for "an amine that is probably basic" and is
  labelled a proxy everywhere. Reporting it as a calculated pKa would be a fabrication.
- **Tanimoto similarity**, computed top-k in chunks. A dense 12k × 12k float32 matrix is
  ~576 MB; chunking is what keeps this on a laptop.

**Concepts:** ECFP/Morgan fingerprints, bit collisions, Bemis–Murcko scaffold, Tanimoto
coefficient, SMARTS patterns, pharmacophore.

**Interviewer may ask:** *Why fingerprints and not a learned representation?* → at ~10k
molecules, fingerprint models are at or above graph neural nets on this kind of endpoint;
see §7. *What does radius 2 mean?* → atom environments up to 2 bonds, i.e. ECFP4.

---

## 6. `src/splits.py` — three claims about generalisation, each audited

| Protocol | The claim it tests |
|---|---|
| random | "the next molecule looks like my training data" — optimistic, the tutorial default |
| **scaffold** | "the next molecule has a ring system I have never seen" — the primary protocol |
| temporal | "the next molecule comes from a paper published after I trained" — closest to real prospective use |

Then the part that matters more than the protocol names: **`audit_split`**. A scaffold
split is a *label*, not a difficulty. Bemis–Murcko groups by ring skeleton, so a matched
pair differing by one ring nitrogen lands in different scaffolds and the "hard" split is
not hard. So every split reports:

- **median nearest-neighbour Tanimoto** from each test compound to the training set,
- **the fraction of test compounds with a training neighbour above 0.7**,
- hard assertions that no compound and no scaffold crosses the boundary.

Two rules that are easy to get wrong and both matter:

- **Aggregate to one row per compound *before* splitting.** Otherwise a compound measured
  in 2008 and remeasured in 2020 has one row in train and one in test.
- **The temporal split uses each compound's *earliest* document year.** A compound first
  disclosed in 2008 and remeasured in 2019 is not new chemistry in 2019.
- **The conformal calibration set is carved under the same protocol as the test set** —
  held-out scaffolds for a scaffold split, an intermediate time window for a temporal one.
  See §8 for why; this is the subtle one.

**Concepts:** scaffold split, temporal/prospective validation, covariate shift, group
leakage, analogue series, activity cliffs, split difficulty.

**Interviewer may ask:** *Why is your scaffold-split RMSE worse than your random-split
RMSE?* → because the random split lets analogues of test compounds sit in training; the
gap between them *is* the optimism a random split buys you. *Is your scaffold split
actually hard?* → here is the median nearest-neighbour similarity; judge for yourself.

---

## 7. `src/models.py` — cheapest first, on purpose

| Model | The question it answers |
|---|---|
| `global_mean` | the R² = 0 anchor. Any metric that does not beat this means nothing. |
| `physchem_ridge` | how far does the classical pharmacophore (lipophilic + basic) get you on its own? |
| `knn_tanimoto` | **is the model doing more than looking up the nearest known analogue?** The baseline most papers skip and every reviewer asks about. |
| `random_forest` | robust, respectable without tuning. |
| `hist_gb` | histogram gradient boosting — expected strongest at this data size. |
| `mlp` | PyTorch, hand-written training loop. |

**Why `HistGradientBoostingRegressor` and not LightGBM/XGBoost:** same family of
histogram-based booster, comparable accuracy on fingerprints, ships inside scikit-learn.
One fewer dependency that can fail to build on someone else's machine.

**Why a fingerprint MLP and not a graph neural network:** at ~10k molecules on an
ADMET-style endpoint, well-tuned descriptor and fingerprint models are at or slightly
above D-MPNN-style graph models in the published re-evaluations. Expecting a GNN win at
this scale, on a CPU-only hyperparameter budget, would be wishful. The MLP delivers the
same "can write a training loop" evidence honestly. **This framing was written down
before the results existed**, which is what makes the eventual answer meaningful rather
than a story fitted to the outcome.

**The PyTorch details worth defending:**
- input is `log1p(counts)` — raw Morgan counts are mostly zeros with a long tail, and
  log1p stops one frequent substructure from dominating the first layer's gradients;
- **AdamW** (decoupled weight decay) + dropout, because 2048 inputs against ~7k rows
  overfits almost immediately;
- **early stopping on a validation slice carved from the training rows**, and the best
  weights are restored rather than the last epoch's;
- **the early-stopping split is never the conformal calibration set.** Using it there
  turns the calibration set into training data and silently destroys the coverage
  guarantee. Easy mistake, fatal, and specifically tested.

**The leakage rule:** every transform that learns anything from data — imputation,
scaling, the validation split — happens *inside* `fit()`, on the rows `fit()` was handed.

**Concepts:** inductive bias, bias–variance, ensembles vs boosting, AdamW, dropout, early
stopping, target standardisation, `sklearn` `Pipeline` as a leakage guard.

**Interviewer may ask:** *Which model won and did you expect that?* *What would you try
next to beat it?* *Why does the k-NN do so well?* → because public bioactivity data is
full of analogue series.

---

## 8. `src/conformal.py` — intervals with a guarantee, and a check on the guarantee

**Split conformal prediction.** Take a calibration set the model never trained on,
compute absolute residuals, let `q̂` be their (1−α) quantile with a finite-sample
correction. Then `prediction ± q̂` contains the truth for at least (1−α) of future
molecules — *provided calibration and future molecules are exchangeable*. No normality
assumption, no assumption that the model is correct. Even a terrible model gets valid
intervals; they are simply wide, which is exactly the honest signal you want.

Three things to be able to say about it:

1. **The finite-sample correction** is `ceil((n+1)(1−α))/n`, not the plain empirical
   quantile. At n = 1000 the difference is tiny; at n = 80 it is 90% vs 87% coverage —
   and small n is where conformal prediction is supposed to earn its keep. If there are
   too few calibration points for the requested α, the honest answer is an *infinite*
   interval, and that is what the code returns.
2. **Exchangeability is the whole ballgame.** Carve the calibration set at random while
   testing on held-out scaffolds and the two are not exchangeable: residuals are measured
   on easy, familiar molecules, `q̂` comes out too small, and the nominal 90% interval
   covers maybe 70%. This is why `src/splits.py` carves calibration under the test
   protocol. `tests/test_conformal_and_metrics.py` reproduces the failure deliberately,
   so the trap is documented rather than just avoided.
3. **Coverage is marginal, not conditional.** 90% overall can be 99% on familiar
   chemistry and 60% on novel chemistry — backwards from what a user needs.
   **Mondrian (class-conditional) conformal** computes a separate `q̂` per
   similarity bin, so the interval widens by itself as the molecule gets stranger. Bins
   with too few calibration points borrow the pooled quantile rather than pretending.

**The applicability domain** is the same idea in plain language: `ad_verdict` turns the
nearest-neighbour Tanimoto into in-domain / borderline / out-of-domain. The thresholds
are conventions, and the empirical justification is in
`results/tables/error_by_similarity.csv` — in this project's own data, error and interval
width start climbing below about 0.4.

**Concepts:** conformal prediction, exchangeability, marginal vs conditional coverage,
Mondrian conformal, applicability domain, calibration vs discrimination.

**Interviewer may ask:** *What does your 90% interval actually promise?* → a marginal
guarantee over molecules in a bin, not a statement about one molecule. *How do you know
it holds?* → measured empirical coverage, in a committed table.

---

## 9. `src/metrics.py` — choosing metrics that cannot flatter you

**Regression:** RMSE (primary — in pIC50 units, so directly comparable to the noise
floor), MAE (a large RMSE−MAE gap means a few catastrophic errors, usually activity
cliffs), Spearman ρ (the real use case is triage by rank), R² — **reported within a split
only, never compared across splits**, because it is normalised by that test set's own
variance.

**Classification** at a threshold *fixed in `config.yaml` before any result was seen*
(10 µM, i.e. pIC50 = 5, the conventional screening cut), plus a 1 µM / 30 µM sweep so a
reader can see how much the headline depends on where the line was drawn:

- **Average precision (PR-AUC)** leads, because actives are the minority and precision at
  the top of the ranked list is what a user experiences.
- **ROC-AUC** for literature comparability, with its insensitivity to imbalance stated.
- **Sensitivity, specificity, PPV — printed next to the prevalence.** PPV without
  prevalence is uninterpretable.
- **MCC and balanced accuracy**, which do not collapse under imbalance.
- **Brier score, reliability curve, ECE.** A cardiotoxicity call needs a probability that
  means what it says; Brier is a **proper scoring rule**, so it cannot be gamed by
  shading predictions toward the majority class.
- **Enrichment factor at 10%** — the medicinal-chemistry framing: how many more actives
  in the top decile than chance would give.
- **Accuracy is reported but never a headline.** At a 1 µM cut, predicting "inactive" for
  everything scores well, which is precisely why the number is useless. There is a test
  that demonstrates this.

**Uncertainty:** every number gets a bootstrap 95% CI, and model-vs-model comparisons use
a **paired bootstrap on the difference** over the same resamples. Two overlapping separate
CIs are not a test — the models' errors are highly correlated because they see the same
molecules, and pairing removes that shared variance.

**Concepts:** PR-AUC vs ROC-AUC under imbalance, proper scoring rules, calibration,
expected calibration error, Matthews correlation, enrichment factor, percentile bootstrap,
paired bootstrap, pre-registration of a threshold.

**Interviewer may ask:** *Why not accuracy?* *Your model beats the baseline by 0.02 RMSE —
is that real?* → look at the paired-bootstrap CI in `model_comparisons.csv`; if it
crosses zero, the honest answer is "not resolvable with this test set".

---

## 10. `src/evaluate.py` — the harness and the one control that proves it

For each (split, model): fit on train → predict calibration (giving `q̂` and the σ behind
probability estimates) → predict test once → metrics, intervals, coverage, error by
similarity bin, classification sweep.

**The shuffled-label negative control.** Refit the strongest model with the *training
labels permuted* and check R² collapses to ~0. This is the only **positive evidence** that
the harness does not leak; everything else is an assertion. If a model still scored well
here, information would be reaching training from somewhere it should not, and every
number in the repo would be void.

**Concepts:** negative controls, permutation testing, nested evaluation, paired designs.

**Interviewer may ask:** *How do you know you have no leakage?* → the shuffled-label
control, the split audit, and the poisoned-test-row unit tests. Not "I was careful".

---

## 11. `src/cipa.py` — the clinical bridge, where the interesting result lives

The CiPA reference panel is 28 drugs with expert-assigned clinical TdP risk categories
(high / intermediate / low), plus each drug's **effective free therapeutic plasma
concentration (EFTPC)**.

**The circularity problem, and what is done about it.** Every one of those drugs is in
ChEMBL, most of them many times, and the papers that measured them also measured their
analogues. Predicting them with a model trained on that data would be memorisation
dressed as validation. So before prediction the training set loses:

- the exact compounds (by InChIKey skeleton),
- every compound above a Tanimoto radius of any panel drug,
- every compound sharing a Bemis–Murcko scaffold with one,
- **every compound from the same ChEMBL documents** — those papers are SAR series built
  around these very drugs. This is the exclusion people forget.

And the radius is not argued, it is **swept** (1.0 / 0.8 / 0.6 / 0.4) with the clinical
result reported as a function of it. A judgement call becomes a sensitivity analysis.

**Three scores are compared, and the comparison is the point:**

1. **predicted pIC50** — potency alone;
2. **predicted safety margin**, `log10(predicted IC50 / EFTPC)` — potency *relative to
   the concentration the drug actually reaches*;
3. where available, **measured** hERG potency — which separates "the model is wrong" from
   "hERG alone is not enough".

**Why the margin matters more than it sounds.** Potency is not risk. **Sotalol** is
high-risk with a *weak* hERG IC50, because it is dosed to high free plasma
concentrations. **Terfenadine** was tolerated until a CYP3A4 inhibitor raised its
exposure. Redfern et al. (2003) showed IC50/EFTPC separates risk classes far better than
IC50 alone. And **multi-channel pharmacology** explains the rest: **verapamil** is a
potent hERG blocker with low clinical TdP risk because it also blocks L-type calcium
current, which shortens the action potential and offsets the hERG effect; **ranolazine**
does something similar via late sodium current. That is the entire reason CiPA exists.

**Two caveats that must be said out loud, not buried:**

- **n = 28.** Ranking 28 drugs across 3 ordinal categories is underpowered. Every number
  here carries a bootstrap CI and those CIs are wide. This panel can show whether a
  ranking is good or poor; it cannot establish an effect size.
- **The labels themselves are mildly circular** — CiPA's risk categories are an expert
  consensus assigned by people who had already seen the hERG data.

**Concepts:** proarrhythmia, multi-channel pharmacology (I_Kr, I_CaL, late I_Na), safety
margin, EFTPC / free Cmax, protein binding, CYP-mediated drug–drug interactions, ordinal
outcomes, analogue and document-level leakage, sensitivity analysis, statistical power.

**Interviewer may ask:** *Why does your model rank verapamil as risky when it is not?*
*Would a multi-channel model fix it?* *Why is hERG screening still used if it is this
blunt?* → because it is cheap, sensitive, and regulators require it; CiPA is the attempt
to make the next layer mechanistic.

---

## 12. `src/plots.py`, `src/run_pipeline.py`, `app/streamlit_app.py`

Every figure is generated from the result tables — **nothing in the report is typed by
hand**. `run_pipeline.py` is the single entry point, with a `--quick` mode that exercises
every stage on a subsample in about two minutes; that mode is what makes the project
maintainable, because you find the bug in the last stage without waiting for the full run.

The Streamlit app deliberately shows four things rather than one: the prediction, its
conformal interval, the applicability-domain verdict, and the **nearest training molecules
with their measured values** — so a user can check the prediction against real data. If
the neighbours disagree with the prediction, believe the neighbours.

---

## 13. What this project does *not* show

Say these before anyone asks:

1. **It does not predict TdP.** It predicts an *in vitro* IC50 against one channel.
2. **A hERG IC50 is not a safety assessment.** Risk needs exposure, multi-channel effects,
   metabolism and drug–drug interactions.
3. **The data is heterogeneous public data**, pooled across labs and assay formats. The
   measured noise floor quantifies that, and it is substantial.
4. **The model cannot extrapolate.** Error grows as chemistry gets less familiar, which
   the applicability-domain analysis shows directly.
5. **The clinical evaluation is n = 28 and underpowered.**
6. **This is not a clinical or regulatory tool**, and the app says so on screen.

---

## 14. Reading list, in the order that will help most

1. Redfern WS, et al. *Relationships between preclinical cardiac electrophysiology,
   clinical QT interval prolongation and torsade de pointes.* Cardiovasc Res. 2003 —
   the safety-margin idea.
2. Colatsky T, et al. *The CiPA initiative — update on progress.* J Pharmacol Toxicol
   Methods. 2016 — why hERG alone was not enough.
3. Kalliokoski T, et al. *Comparability of mixed IC50 data.* PLoS One. 2013 — the noise
   floor.
4. Angelopoulos AN, Bates S. *A gentle introduction to conformal prediction.* 2021 —
   the intervals.
5. Bemis GW, Murcko MA. *The properties of known drugs. 1. Molecular frameworks.*
   J Med Chem. 1996 — the scaffolds.
6. Sheridan RP. *Time-split cross-validation as a method for estimating the goodness of
   prospective prediction.* J Chem Inf Model. 2013 — why temporal splits.
