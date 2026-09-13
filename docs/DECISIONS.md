# Decision log

Dated record of every judgement call, with the reasoning as it was at the time. Written
while the decisions were fresh, which is the only way this stays honest — reconstructed
rationales are always cleaner than the real ones.

Format: what was decided, why, what was given up, and what would change it.

---

### D-001 · 2026-09-13 · Endpoint: hERG block, and then clinical TdP risk

**Decided.** Predict hERG (KCNH2) IC50 from structure using public ChEMBL data, then test
whether the prediction ranks the CiPA reference drugs by clinical torsades risk.

**Why.** hERG liability is a real, standard, industrially used early screen, so the work
speaks the field's language rather than a benchmark's. It also has a genuine scientific
question attached with a known answer: hERG potency alone is *not* sufficient for risk,
which is precisely why CiPA exists. A project that lands a correct negative conclusion,
properly argued, is worth more than one claiming a leaderboard win.

**Given up.** A single flashy headline metric.

**Would change it.** Nothing foreseeable; the endpoint is well posed.

---

### D-002 · 2026-09-13 · Python 3.14, not a downgrade to 3.12

**Decided.** Build on the installed CPython 3.14.6.

**Why.** The concern was that the ML stack lags new CPython releases. Checked instead of
assumed: `pip install --dry-run` resolves cp314 win_amd64 wheels for rdkit 2026.3.6,
torch 2.14.0, scikit-learn 1.9.1, matplotlib and streamlit. All imports verified.

**Given up.** Nothing. Two candidate dependencies (`chembl_webresource_client`, `PyTDC`)
do not declare 3.14 support, and neither is used — see D-003 and D-010.

**Would change it.** A dependency that only ships ≤ cp313 wheels and has no replacement.

---

### D-003 · 2026-09-13 · Page the ChEMBL REST API directly

**Decided.** `src/chembl.py` uses `requests` against the documented REST API rather than
`chembl_webresource_client`.

**Why.** The official client's last release was 2024-02 and its declared support stops at
Python 3.11. Paging a stable, documented API is about 50 lines. Fewer unmaintained
dependencies, and the code shows the paging rather than hiding it.

**Given up.** Convenience methods; a little more code to maintain.

---

### D-004 · 2026-09-13 · Deduplicate on the InChIKey skeleton (first block)

**Decided.** One row per first-block InChIKey, which ignores salt form, charge and
stereochemistry.

**Why.** ChEMBL holds the same drug as free base, hydrochloride, mesylate, racemate and
single enantiomer. If those do not collapse before splitting, the same compound sits in
train and test and every metric is inflated — invisibly, because the numbers only get
better.

**Given up.** Real information: hERG block genuinely can differ between enantiomers. This
is the lesser of two errors — leaving them apart lets an enantiomer pair straddle a
split. The full InChIKey stays in the table so the decision is reversible.

**Would change it.** A study specifically about stereoselective hERG block, where the
pairs would have to be forced into the same split bucket instead.

---

### D-005 · 2026-09-13 · IC50 only in the regression target; Ki/Kd measured, not pooled

**Decided.** Train on IC50. Keep Ki and Kd to quantify the offset (Bland–Altman figure),
never to pad the training set.

**Why.** IC50 from functional/patch-clamp and Ki from radioligand binding measure related
but different quantities with systematic offsets. Pooling adds rows *and* bias, and the
bias is invisible in the metrics.

**Given up.** A few thousand rows.

---

### D-006 · 2026-09-13 · Censored records kept as classification negatives, never numbers

**Decided.** `>30000 nM` records are excluded from the regression target and retained as
negatives for the classification view, with their bound recorded.

**Why.** A censored record carries real information — the compound is inactive — but no
exact value. Writing 30000 into a regression target would be fabricating a measurement.
Discarding them throws away genuine negatives, which matters on an imbalanced endpoint.

**Given up.** Simplicity: two datasets instead of one.

**Would change it.** A survival-style (Tobit) likelihood that models censoring directly
would let them into the regression honestly. That is the right long-term answer and is in
the report's future work.

---

### D-007 · 2026-09-13 · Reject organometallic cores before standardisation

**Decided.** Check for metals in the largest fragment of the *raw* molecule, before any
RDKit standardisation.

**Why.** A bug found by a unit test: `rdMolStandardize.Cleanup` disconnects metals
internally, so a later metal check finds nothing. Cisplatin, `[Pt](Cl)(Cl)(N)N`, therefore
came out of the pipeline as **ammonia carrying cisplatin's IC50**. Metals in separate
fragments (sodium salts) are still legitimate and are stripped normally.

**Given up.** Nothing. A handful of records that were never modellable anyway.

---

### D-008 · 2026-09-13 · Drop the Nav1.5 and Cav1.2 models entirely

**Decided.** Model hERG only. Answer the multi-channel question with *measured* data
instead.

**Why.** Two independent reasons, both decisive.
Cav1.2 has ~609 IC50 records in ChEMBL — too few for an honest model, and it would be the
first thing a reviewer attacked. More importantly, ChEMBL's Nav1.5 data is overwhelmingly
**peak** sodium-current block, while the current that matters in the CiPA paradigm is
**late (persistent)** sodium current. A peak-I_Na model would look relevant and answer the
wrong question — the worst kind of error, because it is invisible in the metrics.

**Given up.** The appearance of a multi-channel model. Replaced by the FDA/CiPA measured
multi-channel table, which is better evidence and a fraction of the work.

---

### D-009 · 2026-09-13 · A fingerprint MLP, not a graph neural network

**Decided.** One PyTorch MLP on fingerprint counts. No D-MPNN, no `torch_geometric`.

**Why, written before any result existed.** At ~10k molecules on an ADMET-style endpoint,
published re-evaluations (Jiang et al. 2021) put well-tuned descriptor and fingerprint
models at or above graph models. A GNN on a CPU-only hyperparameter budget would very
likely lose, and a half-trained GNN is worse than a well-argued omission: an interviewer
will dismantle the first and respect the second. The MLP provides the same evidence of
being able to write a training loop, honestly.

**Given up.** A more fashionable architecture on the README.

**Would change it.** More data (100k+ compounds, e.g. pooling hERG-central), or a GPU
budget that allows a real hyperparameter search. Then the comparison would be fair.

---

### D-010 · 2026-09-13 · No external validation on TDC hERG sets

**Decided.** Do not claim external validation on `hERG`, `hERG_Karim` or `hERG_central`.

**Why.** All of them derive substantially from ChEMBL, which is this project's training
data. "External validation" on a set that overlaps training is circular, and it is done
routinely in the literature without the overlap being reported. Claiming it here would be
the single most dishonest thing this repo could do.

**Given up.** A very attractive-looking extra results table.

**Would change it.** Deduplicating a TDC set against the training data by InChIKey
skeleton *and reporting the overlap count*, then evaluating only on the remainder. That is
future work, and it is a real contribution precisely because almost nobody does it.

---

### D-011 · 2026-09-13 · HistGradientBoosting, not LightGBM or XGBoost

**Decided.** `sklearn.ensemble.HistGradientBoostingRegressor`.

**Why.** Same family of histogram-based booster, comparable accuracy on fingerprint
features, ships inside a dependency already required. One fewer thing that fails to build
when somebody clones the repo.

**Given up.** Two recognisable names on the README; some tuning knobs.

---

### D-012 · 2026-09-13 · Carve the conformal calibration set under the test protocol

**Decided.** For a scaffold split, calibration is held-out *scaffolds*; for a temporal
split, an intermediate *time window*.

**Why.** Conformal coverage requires exchangeability between calibration and test. A
randomly drawn calibration set is made of molecules similar to the training data, so its
residuals are too small, `q̂` comes out too small, and a nominal 90% interval covers
perhaps 70% of new scaffolds. This is the quiet failure in most conformal
implementations. `tests/test_conformal_and_metrics.py` reproduces it deliberately.

**Given up.** 10% of the training data, and a more complicated split function.

---

### D-013 · 2026-09-13 · Classification threshold pre-registered in `config.yaml`

**Decided.** 10 µM (pIC50 = 5) as the primary cut, written into config before any result
was seen, with 1 µM and 30 µM reported as a sweep.

**Why.** Choosing the threshold after seeing which one flatters the model is outcome
shopping. The sweep exists so a reader can see how much the headline depends on the cut.

---

### D-014 · 2026-09-13 · Sweep the CiPA exclusion radius instead of defending one value

**Decided.** Remove CiPA drugs, their analogues above a Tanimoto radius, their scaffold
mates and every compound from the same ChEMBL documents — at radii 1.0 / 0.8 / 0.6 / 0.4,
reporting the clinical result as a function of radius.

**Why.** Any single radius is arbitrary and therefore attackable. Sweeping it converts a
judgement call into a sensitivity analysis. The document-level exclusion is the one people
forget: those papers are SAR series built around these very drugs.

**Given up.** Training data — the widest radius removes the most.

---

### D-015 · 2026-09-13 · Report the safety margin, not only potency

**Decided.** Score the CiPA panel three ways: predicted potency, predicted potency
normalised by effective free therapeutic plasma concentration, and measured potency.

**Why.** Potency is not risk. Sotalol is high-risk with a weak IC50 because it is dosed to
high free plasma concentrations; terfenadine was tolerated until a CYP3A4 inhibitor raised
its exposure. Redfern et al. 2003 established that IC50/EFTPC separates risk classes far
better than IC50 alone. Reporting potency alone would produce a negative result for the
wrong reason and miss the actual pharmacology.

**Given up.** Nothing but one extra column, sourced and cited.

---

### D-017 · 2026-09-13 · Replicate-disagreement filter uses a robust spread, not the range

**Decided.** The "papers disagree too much, drop this compound" filter uses the
interquartile range once a compound has ≥ 4 measurements, and the plain range only below
that.

**Why.** The first implementation used max − min, and it was wrong in a way that only
showed up on inspection of the output: **the range grows with the number of measurements
by construction**. A compound measured in 20 papers is therefore more likely to be
discarded as "inconsistent" than one measured twice, purely because it has been studied
more. The dropped list contained **dofetilide** — a reference class III antiarrhythmic and
one of the best characterised hERG blockers there is — thrown out on the strength of one
outlier among 20 measurements whose median was perfectly sensible.

This is the kind of bug that never announces itself: it silently removes exactly the
well-studied compounds you most want, and the metrics get *better* because the remaining
data is more homogeneous.

**Given up.** Nothing. The filter still catches genuine disagreement, which
`tests/test_aggregation.py` verifies alongside the n-dependence it no longer has.

**Would change it.** A likelihood that models per-measurement error directly instead of
filtering compounds at all — related to the censored-data work in `FUTURE_WORK.md`.

---

### D-016 · 2026-09-13 · AI-assisted development, disclosed

**Decided.** The repo states in the README that it was built with Claude Code as a pair
programmer, with the design decisions, interpretation and defence being mine.

**Why.** The code was written in a session with an AI assistant. Hiding that and then
being unable to defend a design choice in an interview is a credibility problem, not a
code problem. Disclosing it and *being able to defend every choice* is the strong position
— which is what `docs/WALKTHROUGH.md` exists to make true.
