"""A demo that tells you when not to trust it.

    streamlit run app/streamlit_app.py

Most molecular-property demos take a SMILES and return a number. That is the dangerous
part: the number looks the same whether the molecule sits in the middle of the training
data or nowhere near it. This app shows four things instead of one:

  1. the predicted hERG pIC50,
  2. a 90% conformal prediction interval, widened automatically for unfamiliar chemistry,
  3. an applicability-domain verdict based on the nearest training molecule,
  4. the three nearest training molecules with their MEASURED values, so the user can
     judge the prediction against real data rather than trusting the model.

It needs results/model_bundle.joblib, which `python -m src.run_pipeline` writes.
"""
from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.conformal import apply_conformal, domain_verdict, similarity_bins  # noqa: E402
from src.features import featurize, topk_tanimoto  # noqa: E402

BUNDLE = Path(__file__).resolve().parent.parent / "results" / "model_bundle.joblib"

EXAMPLES = {
    "Dofetilide (class III antiarrhythmic, potent hERG blocker)":
        "CN(CCC1=CC=C(C=C1)NS(=O)(=O)C)CCOC2=CC=C(C=C2)NS(=O)(=O)C",
    "Terfenadine (withdrawn antihistamine)":
        "CC(C)(C)c1ccc(cc1)C(O)CCCN1CCC(CC1)C(O)(c1ccccc1)c1ccccc1",
    "Metoprolol (beta blocker, low TdP risk)":
        "CC(C)NCC(O)COc1ccc(CCOC)cc1",
    "Paracetamol / acetaminophen (small, not a blocker)":
        "CC(=O)Nc1ccc(O)cc1",
    "Glucose (far outside the applicability domain)":
        "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O",
}


@st.cache_resource
def load_bundle() -> dict:
    if not BUNDLE.exists():
        st.error(
            f"Model bundle not found at {BUNDLE}.\n\n"
            "Run `python -m src.run_pipeline --quick` (about two minutes) or "
            "`python -m src.run_pipeline` (the full run) first."
        )
        st.stop()
    return joblib.load(BUNDLE)


def predict(smiles: str, bundle: dict) -> dict | None:
    cfg = {"features": bundle["features_cfg"]}
    feats = featurize([smiles], cfg)
    if len(feats) == 0:
        return None
    train_feats = featurize(bundle["train_smiles"], cfg)
    sims, idx = topk_tanimoto(feats.bitvects, train_feats.bitvects, k=3)
    max_sim = float(sims[0, 0])
    bins = similarity_bins(np.array([max_sim], dtype=np.float32), bundle["similarity_bins"])
    pred = float(bundle["model"].predict(feats)[0])
    iv = apply_conformal(np.array([pred]), bundle["q_hat"], bundle["alpha"], bins)
    neighbours = pd.DataFrame({
        "Tanimoto": np.round(sims[0], 3),
        "measured pIC50": np.round(bundle["train_pic50"][idx[0]], 2),
        "ChEMBL id": bundle["train_chembl_ids"][idx[0]],
        "SMILES": [bundle["train_smiles"][i] for i in idx[0]],
    })
    return {
        "pred": pred, "lower": float(iv.lower[0]), "upper": float(iv.upper[0]),
        "max_sim": max_sim, "verdict": domain_verdict(max_sim), "neighbours": neighbours,
    }


def main() -> None:
    st.set_page_config(page_title="hERG liability predictor", page_icon="🫀", layout="centered")
    bundle = load_bundle()

    st.title("hERG liability predictor")
    st.caption(
        f"{bundle['model_name']} trained on {bundle['n_train']:,} curated ChEMBL compounds. "
        "Predicts hERG (KCNH2) block, the channel whose inhibition prolongs the QT interval "
        "and can trigger torsades de pointes."
    )
    st.warning(
        "**Research and educational use only.** This is not a clinical, regulatory or "
        "safety-assessment tool. A prediction here is a hypothesis to be tested in an "
        "assay, never a basis for any decision about a drug or a patient.",
        icon="⚠️",
    )

    choice = st.selectbox("Start from an example, or paste your own below",
                          ["(type my own)"] + list(EXAMPLES))
    default = EXAMPLES.get(choice, "")
    smiles = st.text_input("SMILES", value=default, placeholder="e.g. CC(=O)Nc1ccc(O)cc1")

    if not smiles.strip():
        st.info("Enter a SMILES string to get a prediction.")
        return

    with st.spinner("Featurising and predicting..."):
        out = predict(smiles.strip(), bundle)
    if out is None:
        st.error("RDKit could not parse that SMILES.")
        return

    thr = bundle["active_threshold_pic50"]
    ic50_um = 10 ** (6 - out["pred"])

    c1, c2, c3 = st.columns(3)
    c1.metric("Predicted pIC50", f"{out['pred']:.2f}")
    c2.metric("Implied IC50", f"{ic50_um:,.2f} µM")
    c3.metric("90% interval", f"{out['lower']:.2f} – {out['upper']:.2f}")

    label = "likely hERG blocker" if out["pred"] >= thr else "likely not a hERG blocker"
    st.markdown(
        f"**Call at the pre-registered {10 ** (6 - thr):.0f} µM screening cut:** {label}."
    )

    verdict_text = {
        "in_domain": (
            "**In domain.** The closest training molecule has Tanimoto "
            f"{out['max_sim']:.2f}, so this is interpolation. Errors in this range are "
            "described in `results/tables/error_by_similarity.csv`."
        ),
        "borderline": (
            f"**Borderline.** Closest training molecule: Tanimoto {out['max_sim']:.2f}. "
            "The model has seen little chemistry like this; treat the prediction as weak "
            "evidence and note the widened interval."
        ),
        "out_of_domain": (
            f"**Out of domain.** Closest training molecule: Tanimoto {out['max_sim']:.2f}. "
            "This is extrapolation. The number above is not trustworthy - that is the "
            "honest answer, not a limitation of the display."
        ),
    }[out["verdict"]]
    (st.success if out["verdict"] == "in_domain" else
     st.info if out["verdict"] == "borderline" else st.error)(verdict_text)

    st.subheader("Nearest training molecules, with their measured values")
    st.caption(
        "Compare the prediction against real measurements on similar chemistry. If these "
        "neighbours disagree with the prediction, believe the neighbours."
    )
    st.dataframe(out["neighbours"], use_container_width=True, hide_index=True)

    with st.expander("How the interval is built, and what it does and does not promise"):
        st.markdown(
            f"""
The interval is a **split-conformal** interval with Mondrian (similarity-binned)
quantiles, at a nominal {1 - bundle['alpha']:.0%} level.

- Residuals were measured on a **calibration set the model never trained on**, carved out
  by scaffold so that calibration molecules are as unfamiliar to the model as new ones are.
- The quantile is computed **per similarity bin**, so the interval widens by itself for
  unfamiliar chemistry instead of reporting the same width everywhere.
- The promise is **marginal, not per-molecule**: about {1 - bundle['alpha']:.0%} of
  molecules *in a bin* fall inside their interval. It is not a statement about this one
  molecule.
- Measured coverage for this model is in `results/tables/conformal_coverage.csv`. A
  guarantee nobody checked is a hope, so the pipeline checks it.

Underneath everything sits the **experimental noise floor**: independent papers measuring
the same compound disagree by a measurable amount, and no model can be more accurate than
that. The figure `results/figures/model_comparison.png` draws it as a line.
            """
        )


if __name__ == "__main__":
    main()
