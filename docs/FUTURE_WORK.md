# Future work, in the order I would actually do it

Ordered by value per unit of effort, not by how impressive it sounds. Each item says what
it would change about the *conclusions*, because work that cannot change a conclusion is
not worth doing first.

---

## 1. Model the censored data properly (a Tobit / survival likelihood)

**Now:** ~4,000 records reading `>30 µM` are excluded from the regression target because
writing 30,000 nM into it would be fabricating a measurement. They are used only as
classification negatives.

**Instead:** a censored-regression likelihood — the same idea as right-censoring in
survival analysis — treats "the true value is below this bound" as exactly what it is.
Every one of those compounds then contributes to the regression.

**Why first:** it is the largest block of discarded information in the pipeline, it needs
no new data, and inactives are precisely the compounds a safety screen must get right.
**Would change:** sensitivity at the low-potency end, and probably the calibration of the
classification view.

---

## 2. External validation done honestly, with the overlap counted

**Now:** the repo deliberately claims no external validation. TDC's `hERG`, `hERG_Karim`
and `hERG_central` all derive substantially from ChEMBL, so evaluating on them without
deduplication is testing on training data — routine in the literature, and the single most
dishonest thing this repo could do.

**Instead:** deduplicate a public set against this training data by InChIKey skeleton,
**report the overlap count**, and evaluate only on the remainder.

**Why:** it is a genuinely honest external number, and the overlap count is itself a
finding worth publishing about the field's benchmarks.
**Would change:** it would put a real prospective-ish number on the model, and probably
show that published external hERG results are optimistic.

---

## 3. Multi-channel prediction, but only with the right current

**Now:** hERG only. Nav1.5 and Cav1.2 models were deliberately cut (see `DECISIONS.md`,
D-008): Cav1.2 has too little ChEMBL data, and ChEMBL's Nav1.5 data is mostly **peak**
sodium current while proarrhythmia depends on **late** sodium current. A peak-I_Na model
would look relevant and answer the wrong question.

**Instead:** find or assemble late-I_Na and I_CaL datasets large enough to model, then
build a composite score in the shape of the CiPA/MICE logic rather than as a hERG proxy.

**Why third:** it addresses the real mechanism behind this project's negative result,
but it needs data that does not currently exist in public at the required scale.
**Would change:** it could turn "hERG potency alone does not rank TdP risk" into "a
predicted multi-channel score does", which is the actual scientific question.

---

## 4. A graph neural network, evaluated fairly

**Now:** a fingerprint MLP, with the expectation — written down before results — that
gradient boosting would match or beat a graph model at ~8k molecules.

**Instead:** a D-MPNN, hand-written in PyTorch (no `torch_geometric` dependency), with
**the same hyperparameter budget** as the boosted model, and the comparison reported as a
paired bootstrap on the difference.

**Why not earlier:** on a CPU-only budget the comparison would be unfair to the GNN and
therefore uninformative. An unfair win is worth nothing and an unfair loss is worth less.
**Would change:** it would test the pre-registered expectation properly. More data
(item 2) would matter more to a GNN than architecture tuning.

---

## 5. Conditional coverage beyond similarity bins

**Now:** Mondrian conformal prediction binned on nearest-neighbour Tanimoto, which fixes
the worst conditional-coverage failure.

**Instead:** conformalised quantile regression, or normalised nonconformity scores using a
learned difficulty estimate, so interval width adapts per molecule rather than per bin.

**Why:** the current intervals are honest but coarse. **Would change:** narrower intervals
on easy molecules at the same coverage, which is what makes a prediction interval
actually useful for triage.

---

## 6. Interpretability that a chemist can act on

**Now:** nothing beyond the physicochemical baseline's coefficients.

**Instead:** SHAP values over the descriptor block, and fingerprint-bit attributions
mapped back to the substructures they encode, to check whether the model has recovered the
known hERG pharmacophore (lipophilic base, aromatic rings) or is leaning on something
spurious.

**Why:** a model that agrees with known pharmacology for the right reasons is trustworthy
in a way a black box is not. **Would change:** confidence in the model, and it would catch
the failure mode where good metrics come from dataset artefacts.

---

## 7. Prospective-style hold-out on the newest ChEMBL release

**Now:** a temporal split inside one snapshot.

**Instead:** freeze the model on release *N*, then evaluate on compounds that appear only
in release *N+1*. That is genuinely prospective, with no possibility of hindsight.

**Why:** it is the strongest generalisation claim available without running an assay, and
it costs only patience.

---

## Deliberately **not** planned

- **Chasing the TDC hERG leaderboard.** It is a 648-molecule binary task with a fixed
  split; tuning against it teaches nothing about whether a model would work, and the
  benchmark's own data provenance is the problem described in item 2.
- **A bigger ensemble for a small RMSE gain.** The experimental noise floor is the
  binding constraint. Effort belongs in better data and better uncertainty, not in
  squeezing a number that measurement error already dominates.
- **Presenting this as a safety tool.** It predicts one in vitro endpoint. Everything in
  the CiPA analysis argues against overclaiming, and that argument applies to the
  project's own framing first.
