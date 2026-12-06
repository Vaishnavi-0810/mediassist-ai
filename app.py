"""
MediAssist AI - Explainable Clinical Decision Support Dashboard
Run with:  streamlit run app.py
"""

import os
import sys
import json
import pandas as pd
import streamlit as st

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from explainability import global_importance, explain_patient, load_artifacts  # noqa: E402
from llm_summary import generate_summary, DISEASE_LABELS  # noqa: E402

st.set_page_config(page_title="MediAssist AI", layout="wide", page_icon="🩺")

BASE = os.path.dirname(__file__)
MODELS_DIR = os.path.join(BASE, "models")
REPORTS_DIR = os.path.join(BASE, "reports")
DISEASE_KEYS = ["diabetes", "heart", "ckd"]


@st.cache_resource
def get_bundle(disease):
    pipe, features, X_test, meta = load_artifacts(disease)
    y_test = pd.read_csv(os.path.join(MODELS_DIR, f"{disease}_y_test.csv")).iloc[:, 0]
    return pipe, features, X_test, y_test, meta


@st.cache_data
def get_comparison():
    with open(os.path.join(REPORTS_DIR, "model_comparison.json")) as f:
        return json.load(f)


def risk_tier(p):
    return "🔴 High" if p >= 0.7 else ("🟡 Moderate" if p >= 0.4 else "🟢 Low")


# ------------------------------------------------------------ sidebar
st.sidebar.title("🩺 MediAssist AI")
st.sidebar.caption("Explainable Clinical Decision Support (research prototype)")
page = st.sidebar.radio("Navigate", ["Overview", "Patient Risk Panel", "Model Comparison", "About"])
disease = st.sidebar.selectbox("Disease module", DISEASE_KEYS, format_func=lambda d: DISEASE_LABELS[d])
audience = st.sidebar.radio("Summary audience", ["patient", "clinician"])
provider = st.sidebar.selectbox(
    "Summary generation mode", ["template", "anthropic", "openai"],
    help="'template' works offline. 'anthropic'/'openai' need an API key in an environment variable.")

pipe, features, X_test, y_test, meta = get_bundle(disease)
comparison = get_comparison()

# ------------------------------------------------------------ Overview
if page == "Overview":
    st.title("MediAssist AI: Explainable Multi-Disease Risk Prediction")
    st.markdown("Predicts risk for **Diabetes**, **Heart Disease** and **Chronic Kidney Disease**, "
                "explains each prediction with **SHAP**, and writes clinician- and patient-friendly summaries.")
    cols = st.columns(3)
    for col, d in zip(cols, DISEASE_KEYS):
        info = comparison[d]
        auc = info["models"][info["selected_model"]]["test_metrics"]["roc_auc"]
        col.metric(DISEASE_LABELS[d], f"AUC {auc:.3f}", f"{info['selected_model']} · {info['n_test']} test patients")

    st.subheader(f"Global feature importance — {DISEASE_LABELS[disease]}")
    imp = global_importance(disease, top_n=10, save_plot=False)
    st.bar_chart(imp.set_index("feature"))
    plot = os.path.join(REPORTS_DIR, "shap_plots", f"{disease}_summary_plot.png")
    if os.path.exists(plot):
        st.image(plot, caption=f"SHAP summary plot — {DISEASE_LABELS[disease]}")

# ------------------------------------------------------------ Patient panel
elif page == "Patient Risk Panel":
    st.title(f"Patient Risk Panel — {DISEASE_LABELS[disease]}")
    mode = st.radio("Input mode", ["Pick from test set", "Enter clinical values"], horizontal=True)

    engineered = False
    if mode == "Pick from test set":
        idx = st.slider("Patient index", 0, len(X_test) - 1, 0)
        patient = X_test.iloc[idx]
        engineered = True
        st.dataframe(patient.to_frame().T)
        st.caption(f"Ground truth in dataset: {'Positive' if y_test.iloc[idx] == 1 else 'Negative'}")
    else:
        st.caption("Real clinical values. Defaults are the training-set medians.")
        patient = {}
        cols = st.columns(4)
        for i, feat in enumerate(meta["base_features"]):
            spec = meta["input"][feat]
            with cols[i % 4]:
                key = f"{disease}_{feat}"
                if spec["categorical"]:
                    opts = spec["categorical"]
                    default = min(opts, key=lambda v: abs(v - spec["median"]))
                    patient[feat] = st.selectbox(feat, opts, index=opts.index(default), key=key)
                else:
                    patient[feat] = st.number_input(
                        feat, value=float(spec["median"]), min_value=float(spec["min"]) * 0.5 if spec["min"] > 0 else float(spec["min"]) * 1.5,
                        max_value=float(spec["max"]) * 1.5, key=key)

    if st.button("Run Risk Prediction", type="primary"):
        result = explain_patient(disease, patient, engineered=engineered)
        prob = result["risk_probability"]
        c1, c2 = st.columns([1, 2])
        c1.metric("Predicted risk", f"{prob:.1%}")
        c1.markdown(f"### Risk tier: {risk_tier(prob)}")
        c2.write("**Top contributing factors (SHAP):**")
        c2.dataframe(pd.DataFrame(result["top_factors"]))
        st.divider()
        st.subheader(f"{'Clinician' if audience == 'clinician' else 'Patient'} summary")
        st.info(generate_summary(disease, result, audience=audience, provider=provider))

# ------------------------------------------------------------ Model comparison
elif page == "Model Comparison":
    st.title("Model comparison (held-out test set, 95% bootstrap CIs)")
    st.caption("Model selection used 5-fold CV on the training set only; the test set was used once.")
    for d in DISEASE_KEYS:
        info = comparison[d]
        st.subheader(f"{DISEASE_LABELS[d]}  ·  train {info['n_train']} / test {info['n_test']}")
        rows = []
        for name, r in info["models"].items():
            t, ci = r["test_metrics"], r["test_metrics_95ci"]
            rows.append({
                "Model": name + (" ✅" if name == info["selected_model"] else ""),
                "CV ROC-AUC (train)": r["cv_roc_auc_train"],
                "Test ROC-AUC [95% CI]": f"{t['roc_auc']:.3f} [{ci['roc_auc'][0]:.3f}-{ci['roc_auc'][1]:.3f}]",
                "Accuracy": t["accuracy"], "Precision": t["precision"],
                "Recall": t["recall"], "F1": t["f1_score"],
            })
        st.dataframe(pd.DataFrame(rows), hide_index=True)

# ------------------------------------------------------------ About
else:
    st.title("About MediAssist AI")
    st.markdown("""
**Pipeline:** raw clinical data → train/test split → imputation (fitted on training data only) →
Random Forest / XGBoost / LightGBM with CV-tuned hyperparameters → SHAP → clinician/patient summaries.

**Datasets:** Pima Indians Diabetes, Cleveland Heart Disease, UCI Chronic Kidney Disease.

**Note:** research prototype, not a medical device. Not for real clinical decisions.
""")
