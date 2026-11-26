from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from aurora.config import MODEL_DIR
from aurora.fusion import FusionConfig
from aurora.inference import AuroraPredictor

# Locate the baseline Logistic Regression model (original project model)
MODEL_FILE = (
    Path(__file__).parent
    / "models"
    / "spam_model_lr.pkl"
)

st.set_page_config(
    page_title="Spam Email Detection",
    page_icon="📧",
    layout="centered"
)

# ---------------------------------------------------------------------------------------------
# Baseline (original project) - behaviour preserved
# ---------------------------------------------------------------------------------------------
@st.cache_resource
def load_model(model_path):
    return joblib.load(model_path)


def render_baseline():
    st.title("📧 Spam Email Detection")
    st.write(
        "Enter an email subject and message to check "
        "whether it is Spam or Legitimate."
    )

    if not MODEL_FILE.exists():
        st.error(
            f"Model not found: {MODEL_FILE}\n\n"
            "Run train_best_model.py first."
        )
        st.stop()

    model = load_model(str(MODEL_FILE))

    # Confirm the loaded model's classifier
    st.caption("Model: TF-IDF + Logistic Regression")

    # Email input form
    with st.form("email_check_form"):
        subject = st.text_input("Email Subject")

        body = st.text_area(
            "Email Message",
            height=200,
            placeholder="Paste the email message here..."
        )

        submitted = st.form_submit_button(
            "Check Email",
            type="primary"
        )

    # Classify the submitted email
    if submitted:
        email_text = f"{subject}\n{body}".strip()

        if not email_text:
            st.warning("Please enter an email subject or message.")
        else:
            prediction = model.predict([email_text])[0]
            probabilities = model.predict_proba([email_text])[0]
            classes = list(model.classes_)

            spam_probability = float(
                probabilities[classes.index("spam")]
            )
            ham_probability = float(
                probabilities[classes.index("ham")]
            )

            st.subheader("Prediction Result")

            if prediction == "spam":
                st.error("⚠️ This email is classified as SPAM.")
            else:
                st.success(
                    "✅ This email is classified as LEGITIMATE (HAM)."
                )

            st.metric(
                "Model-estimated spam probability",
                f"{spam_probability * 100:.2f}%"
            )

            st.write("**Class probabilities**")
            st.write(
                f"Spam: {spam_probability * 100:.2f}%"
            )
            st.write(
                f"Legitimate: {ham_probability * 100:.2f}%"
            )

            # Debug information to verify the actual model output
            with st.expander("Technical details"):
                st.write(f"Model file: `{MODEL_FILE.name}`")
                st.write(f"Predicted class: `{prediction}`")
                st.write(f"Input text: `{email_text}`")

            st.caption(
                "Model probabilities are estimates, not a guarantee "
                "that an email is safe or malicious."
            )

    st.divider()
    st.caption("Machine Learning: TF-IDF + Logistic Regression")


# ---------------------------------------------------------------------------------------------
# AURORA-Mail (proposed methodology)
# ---------------------------------------------------------------------------------------------
@st.cache_resource
def load_aurora(model_dir: str):
    return AuroraPredictor.load(Path(model_dir))


DECISION_STYLE = {"SPAM": ("error", "⚠️ SPAM"), "HAM": ("success", "✅ HAM (legitimate)"),
                  "REVIEW": ("warning", "🔎 REVIEW - needs a human look")}


def render_aurora():
    st.title("📧 AURORA-Mail")
    st.caption("Adaptive Uncertainty and Risk-Oriented Analysis for Robust Email Classification")

    if not AuroraPredictor.available(MODEL_DIR):
        st.error("AURORA-Mail models not found. Run `python prepare_multidataset.py` then "
                 "`python train_aurora.py`, or switch to the baseline in the sidebar.")
        st.stop()
    predictor = load_aurora(str(MODEL_DIR))
    meta = predictor.metadata
    for w in predictor.warnings:
        st.warning(w)
    st.caption(f"Six models fused • trained on: {', '.join(meta.get('datasets_used', []))} • "
               f"feature set: {meta.get('feature_set')} • trained {meta.get('trained_at', '?')}")

    base = predictor.fusion.config
    with st.sidebar:
        st.subheader("Decision thresholds")
        tau_ham = st.slider("HAM if spam probability ≤", 0.01, 0.49, float(base.tau_ham), 0.005)
        tau_spam = st.slider("SPAM if spam probability ≥", 0.51, 0.999, float(base.tau_spam), 0.005)
        delta = st.slider("REVIEW if model disagreement >", 0.0, 1.0, float(base.delta_max), 0.05)
        mu = st.slider("REVIEW if minority-vote fraction >", 0.0, 0.5, float(base.mu_max), 0.05)
        guard_on = st.checkbox("Risk guard: HAM with strong risk indicators → REVIEW", value=base.risk_guard is not None)
        rho = st.slider("Risk-guard threshold ρ", 0.3, 0.95, float(base.risk_guard or 0.7), 0.05) if guard_on else None
    cfg = FusionConfig(tau_spam, tau_ham, delta, mu, rho, base.weighting_lambda)

    st.write("Enter the email below. Paste a **full raw message (with headers)** or upload an `.eml` file to "
             "enable sender/header analysis; subject + body alone are analysed without headers.")
    mode = st.radio("Input", ["Subject + body", "Raw email / .eml file"], horizontal=True)
    record, error = None, None
    with st.form("aurora_form"):
        if mode == "Subject + body":
            subject = st.text_input("Email Subject")
            body = st.text_area("Email Message", height=200, placeholder="Paste the email message here...")
            raw_text, upload = "", None
        else:
            subject = body = ""
            upload = st.file_uploader("Upload .eml", type=["eml", "txt"])
            raw_text = st.text_area("...or paste the raw message including headers", height=220)
        submitted = st.form_submit_button("Analyse Email", type="primary")

    if not submitted:
        return
    try:
        if mode == "Subject + body":
            if not (subject + body).strip():
                st.warning("Please enter an email subject or message.")
                return
            record = predictor.record_from_fields(subject, body)
        else:
            raw = upload.getvalue() if upload is not None else raw_text.encode("utf-8")
            if not raw.strip():
                st.warning("Please upload or paste a raw email.")
                return
            record = predictor.record_from_raw(raw)
    except Exception as exc:  # malformed input must never crash the app
        st.error(f"Could not parse this email: {exc}")
        return

    res = predictor.predict_record(record, cfg)
    kind, label = DECISION_STYLE[res["decision"]]
    getattr(st, kind)(f"**{label}**")
    c1, c2, c3 = st.columns(3)
    c1.metric("Fused spam probability", f"{res['p_spam'] * 100:.1f}%")
    c2.metric("Confidence", f"{res['confidence'] * 100:.0f}%")
    c3.metric("Model disagreement", f"{res['disagreement']:.2f}")

    st.subheader("Why this decision")
    for line in res["explanation"]:
        st.write("• " + line)

    st.subheader("Individual models (calibrated)")
    table = pd.DataFrame(res["models"]).rename(columns={
        "name": "Model", "p_spam": "P(spam)", "vote": "Vote", "weight": "Fusion weight",
        "raw_score": "Raw score", "log_odds_contribution": "Log-odds contribution"})
    for col, nd in (("P(spam)", 3), ("Fusion weight", 3), ("Raw score", 2), ("Log-odds contribution", 2)):
        table[col] = table[col].round(nd)
    st.dataframe(table, hide_index=True)

    with st.expander("Evidence details"):
        ind = res["indicators"]
        st.write(f"Heuristic risk score R = {res['risk_score']:.2f} • URLs found: {ind['n_urls']} • "
                 f"Header analysis performed: {'yes' if ind['header_analysis_performed'] else 'no'}")
        for cat, phrases in ind["lexicon_matches"].items():
            if phrases:
                st.write(f"**{cat}**: {', '.join(sorted(set(phrases))[:10])}")
    st.caption("Probabilities are calibrated estimates, not guarantees. REVIEW means the system is not confident enough "
               "to decide automatically.")


with st.sidebar:
    st.header("Mode")
    mode_choice = st.radio("Detector", ["AURORA-Mail (proposed)", "Baseline: TF-IDF + Logistic Regression"],
                           label_visibility="collapsed")

if mode_choice.startswith("AURORA"):
    render_aurora()
else:
    render_baseline()
