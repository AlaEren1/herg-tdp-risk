# hERG cardiotoxicity: from a ChEMBL IC50 to clinical torsades risk

Predicting hERG potassium-channel blockade from chemical structure, and then asking the
question that actually matters: **does that prediction rank real drugs by their clinical
torsades-de-pointes risk?**

The short answer is no, not on its own — and the interesting part of this repository is
*why*, and how carefully that "no" was established.

**Headline, with the caveats attached.** A gradient-boosted fingerprint model predicts
hERG pIC50 with **RMSE 0.638 ± 0.015** on scaffold-held-out compounds, against a
**measured experimental noise floor of 0.519** — so it is within about 0.12 log units of
the ceiling the data itself imposes. It beats a nearest-neighbour lookup by 0.087 RMSE
(95% CI 0.054–0.121). But its **predicted potency ranks clinical torsades risk at
AUC 0.487 (95% CI 0.219–0.760) — chance**, while the same prediction divided by each
drug's free plasma concentration reaches **AUC 0.744 (95% CI 0.533–0.920)**. And under a
temporal split, the two strongest models score *worse than predicting the average*.

![Model comparison against the noise floor](docs/img/model_comparison.png)

---

## Why hERG

Blocking the hERG channel (gene *KCNH2*) delays cardiac repolarisation. On an ECG that is
a prolonged QT interval, and it can degenerate into **torsades de pointes** — a
polymorphic ventricular tachycardia that can become ventricular fibrillation.
Terfenadine, astemizole and cisapride were all withdrawn from the market for it. Because
of that history, ICH S7B/E14 made a hERG assay a gate that every drug candidate passes
through, and hERG liability is one of the most common reasons a compound is dropped early.

Predicting it from structure is therefore a genuinely useful, genuinely industrial task —
and a hard one, because the public data is messy and the clinical endpoint is not the
assay endpoint.

## What this project actually does

1. **Builds a dataset honestly.** ~23k raw ChEMBL activity records against target
   `CHEMBL240` become one curated row per compound, with every inclusion and exclusion
   accounted for in a waterfall table whose row arithmetic is asserted at each step.
2. **Measures the ceiling before measuring the model.** Independent papers measuring the
   same compound disagree by a quantifiable amount. That **experimental noise floor** is
   estimated from the data itself and drawn on every error plot — because a model within
   it has hit the limit of the data, not the limit of machine learning.
3. **Evaluates against the simplest thing that could work.** A global mean, a
   physicochemical ridge, and a Tanimoto nearest-neighbour lookup come *before* the trees
   and the neural net. If a boosted model cannot beat "find the most similar known
   compound", it has earned nothing.
4. **Reports how hard each split really is.** Random, scaffold and temporal splits, each
   with its own difficulty measured as the similarity between test compounds and the
   training set — because "scaffold split" is a label, not a guarantee of difficulty.
5. **Quantifies what it does not know.** Conformal prediction intervals with *measured*
   coverage, and an applicability-domain analysis showing error growing as chemistry gets
   less familiar.
6. **Crosses to the clinic, carefully.** Predicts the CiPA reference panel of 28 drugs
   with known clinical TdP risk — after removing those drugs, their analogues, their
   scaffold mates and every compound from the same papers from the training set — and
   compares predicted potency against a predicted **safety margin** (potency relative to
   the free plasma concentration the drug actually reaches).

## Results

Generated tables: **[`docs/RESULTS.md`](docs/RESULTS.md)** — produced by
`python -m src.report_tables`, never typed by hand. Narrative with interpretation:
**[`docs/REPORT.md`](docs/REPORT.md)**.

Four findings, in order of how much they would change what you do:

**1. Learning beats analogue lookup — but only on the scaffold split, and only just.**

| Model | RMSE (random) | RMSE (scaffold) | RMSE (temporal) |
|---|---|---|---|
| Global mean — the R² = 0 anchor | 0.925 ± 0.017 | 0.849 ± 0.018 | 0.891 |
| Ridge on physicochemical descriptors | 0.869 ± 0.013 | 0.800 ± 0.017 | 0.879 |
| Tanimoto k-NN (k = 5) | 0.604 ± 0.015 | 0.725 ± 0.007 | 0.993 |
| Random forest | 0.586 ± 0.007 | 0.646 ± 0.015 | **0.866** |
| **Histogram gradient boosting** | **0.566 ± 0.013** | **0.638 ± 0.015** | 0.944 |
| PyTorch MLP on fingerprints | 0.566 ± 0.006 | 0.652 ± 0.006 | 0.943 |
| *Experimental noise floor* | *0.519* | *0.519* | *0.519* |

On the random split, gradient boosting's advantage over the lookup is only 0.037 RMSE and
the paired bootstrap resolves it in just 2 of 3 seeds. The MLP ties it — which is what
[`docs/DECISIONS.md`](docs/DECISIONS.md) D-009 predicted *before* the run.

**2. A "hard" split is not automatically hard, and only one of these is.**

| Protocol | Median Tanimoto to nearest training molecule | Fraction with a neighbour > 0.7 |
|---|---|---|
| random | 0.766 | 70.8% |
| scaffold | 0.669 | **42.5%** |
| temporal | 0.297 | 2.4% |

Four in ten "scaffold-held-out" test compounds still have a close training analogue.
Publishing this column costs nothing and reframes every performance number above it.

**3. Under temporal shift, the strongest models become worse than useless.** Train on
papers up to 2013, test on 2016 onward: gradient boosting scores RMSE 0.944 and the MLP
0.943, both **worse than predicting the global mean** (0.891). The k-NN is worst (0.993,
R² = −0.24); the most regularised model degrades least. A model deployed on next year's
chemistry lives in this regime, not the scaffold one.

**4. Potency is not risk — exposure is most of the missing half.** On the CiPA panel of 28
drugs, with those drugs, their analogues, their scaffold mates and every compound from
their source papers removed from training (the document-level exclusion alone removes 401
compounds, against 25 exact matches):

| Score | AUC, high risk vs rest (95% CI) |
|---|---|
| Predicted hERG potency | 0.487 (0.219, 0.760) — chance |
| Predicted safety margin, log₁₀(IC50 / free Cmax) | **0.744 (0.533, 0.920)** |

![Predicted safety margin vs clinical TdP risk](docs/img/cipa_margin.png)

With n = 28 this cannot establish an effect size, and it is reported that way. The
residual failures are the pharmacologically interesting ones: **verapamil** and
**ranolazine** both look dangerous and are not, because they block calcium and late sodium
current as well — which is precisely the argument for CiPA's multi-channel paradigm,
reproduced here from structure alone.

Also verified: 90% prediction intervals cover 88–90% empirically (and are ~2.2 pIC50 units
wide — a factor of ~160 in IC50, which is the honest cost); error rises monotonically as
molecules get less similar to training data; and a shuffled-label control gives R² ≈ 0 on
every split, which is positive evidence against leakage rather than an assurance of care.

## What this project does **not** show

Stated up front, because the limitations are more interesting than the metrics:

1. **It does not predict torsades de pointes.** It predicts an *in vitro* IC50 against one
   ion channel. The CiPA analysis in this repo is a demonstration of the gap between those
   two things, not a bridge across it.
2. **Potency is not risk.** Clinical proarrhythmia depends on exposure, on block of other
   currents (late I_Na, I_CaL), on metabolism and on drug–drug interactions.
3. **The data is heterogeneous public data**, pooled across labs, cell lines and assay
   formats. The measured noise floor is the price.
4. **The model cannot extrapolate.** Error and interval width grow as molecules become
   less similar to the training set.
5. **The clinical evaluation is n = 28** and statistically underpowered. Its confidence
   intervals are wide and reported as such.
6. **This is not a clinical or regulatory tool**, and the demo app says so on screen.
7. **No external validation is claimed.** The public hERG benchmark sets derive from
   ChEMBL, so evaluating on them without deduplication would be testing on training data.
   See [`docs/DECISIONS.md`](docs/DECISIONS.md) D-010.

## Install and run

Needs Python 3.12+ (developed and pinned on 3.14.6, Windows; all dependencies ship
cp314 wheels). CPU only — no GPU, no cloud, no API keys.

```bash
python -m venv .venv
# Windows:            .venv\Scripts\activate
# Linux / macOS:      source .venv/bin/activate
pip install -r requirements.txt

python -m pytest                        # 47 tests, ~25 s, no data needed
python -m src.run_pipeline --quick      # end-to-end smoke run on a subsample, ~2 min
python -m src.run_pipeline              # the full run, ~28 min on a laptop
python -m src.report_tables > docs/RESULTS.md
streamlit run app/streamlit_app.py      # the demo (needs a completed run)
```

The first full run downloads ~23k records from the ChEMBL REST API (no key needed) and
caches them, recording the ChEMBL release in a manifest. Later runs read the cache, so
results stay frozen until you pass `--refresh-data`.

## The demo

`streamlit run app/streamlit_app.py` — paste a SMILES and get four things rather than one:

- the predicted hERG pIC50,
- a 90% conformal prediction interval that **widens by itself** for unfamiliar chemistry,
- an applicability-domain verdict (in domain / borderline / out of domain),
- the nearest training molecules **with their measured values**, so the prediction can be
  checked against real data. If the neighbours disagree with the prediction, believe the
  neighbours.

Worked examples, from an actual run of the shipped model:

| Input | Predicted pIC50 | 90% interval | Nearest training molecule | Verdict |
|---|---|---|---|---|
| Dofetilide | 6.99 | 6.17 – 7.80 | Tanimoto 1.00 (measured 7.85) | in domain |
| Terfenadine | 6.56 | 5.74 – 7.37 | Tanimoto 1.00 (measured 6.79) | in domain |
| Metoprolol | 5.11 | 3.81 – 6.41 | Tanimoto 0.41 (measured 5.86) | in domain |
| Glucose | 4.78 | 3.73 – 5.83 | Tanimoto **0.15** (measured 4.74) | **out of domain** |

Glucose is the point. The model still emits a number — models always do — but the app
reports that the closest of 6,705 training molecules is a 0.15 Tanimoto match and marks
the prediction out of domain, which is the honest answer.

*(To add a screenshot: run the app, save the image as `docs/img/app.png`, and it will
render here.)*

## Repository layout

```
config.yaml              every setting; copied into results/run_info.json on each run
src/chembl.py            paged REST download + provenance manifest
src/standardize.py       RDKit parent structure; the deduplication key
src/curate.py            the waterfall, replicate aggregation, the noise floor
src/features.py          ECFP4 counts, descriptors, basic-amine proxy, chunked Tanimoto
src/splits.py            random / scaffold / temporal splits + leakage and difficulty audit
src/models.py            global mean, physchem ridge, Tanimoto k-NN, RF, HistGB, PyTorch MLP
src/conformal.py         split + Mondrian conformal intervals, applicability domain
src/metrics.py           metrics with bootstrap CIs, paired bootstrap for comparisons
src/evaluate.py          the harness + the shuffled-label negative control
src/cipa.py              CiPA exclusion, safety margins, risk ranking
src/plots.py             every figure, generated from the tables
src/run_pipeline.py      one entry point
src/report_tables.py     renders results/tables/*.csv into docs/RESULTS.md
app/streamlit_app.py     the demo
tests/                   leakage, curation, aggregation, conformal coverage
docs/WALKTHROUGH.md      module-by-module explanation, every concept named
docs/DECISIONS.md        dated log of every judgement call and what would change it
docs/REPORT.md           the narrative report
docs/MODEL_CARD.md       scope, intended use, limitations
docs/DATA_CARD.md        sources, biases, known traps
docs/FUTURE_WORK.md      what I would do next, in order, and what I deliberately will not
data/reference/          committed, cited reference data with per-cell provenance
```

## Honest notes on how this was built

- **Development was AI-assisted** (Claude Code as a pair programmer). The design
  decisions, the reasoning behind them and the interpretation of the results are mine and
  are written down in [`docs/DECISIONS.md`](docs/DECISIONS.md) and
  [`docs/WALKTHROUGH.md`](docs/WALKTHROUGH.md) — including the arguments I lost and the
  things I deliberately cut.
- **Two real bugs are documented rather than quietly fixed**: cisplatin coming out of
  standardisation as ammonia, and a replicate-consistency filter that penalised
  well-studied compounds because it used a range that grows with sample size. Both are in
  the commit history and the decision log, because the interesting part of a project like
  this is the errors you catch.
- I am a second-year medical student. The pharmacology is where I add value; the
  engineering is something I am actively learning, and this repository is part of that.

## Licence

Code: MIT (see [`LICENSE`](LICENSE)). Data has its own terms — ChEMBL is CC BY-SA 3.0;
see [`data/LICENSE-DATA.md`](data/LICENSE-DATA.md). References:
[`CITATIONS.md`](CITATIONS.md).

---

*Ali Eren Onay — medical student (Kocaeli University), building ML for drug discovery.*
