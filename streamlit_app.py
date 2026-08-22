"""
Streamlit deployment of RetainIQ — three tabs, one per module:
  1. Ticket Search — semantic retrieval over real support tickets
  2. Churn Predictor — interactive churn risk scoring on a real trained model
  3. A/B Test Results — the simulated experiment analysis, explained honestly

All three reuse the exact code/artifacts from the underlying modules
(retrieval/query_tickets.py's TicketRetriever, churn/train_models.py's saved
joblib models) rather than reimplementing anything for the demo.
"""
import os
import sys

import joblib
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "retrieval"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "ab_testing"))

st.set_page_config(page_title="RetainIQ", page_icon="📊", layout="centered")


@st.cache_resource(show_spinner=False)
def load_ticket_retriever():
    from query_tickets import TicketRetriever
    return TicketRetriever(
        index_path="data/processed/ticket_index.faiss",
        metadata_path="data/processed/ticket_metadata.jsonl",
    )


@st.cache_resource(show_spinner=False)
def load_churn_models():
    logreg = joblib.load("models/logreg_model.joblib")
    scaler = joblib.load("models/scaler.joblib")
    xgb_model = joblib.load("models/xgb_model.joblib")
    feature_columns = joblib.load("models/feature_columns.joblib")
    return logreg, scaler, xgb_model, feature_columns


def ticket_search_tab():
    st.subheader("🔍 Semantic Ticket Search")
    st.caption(
        "Chat like a customer would — the assistant auto-suggests a response "
        "when it finds a confident match against real past tickets, or tells "
        "you honestly when it isn't sure."
    )
    with st.spinner("Loading retrieval index ..."):
        retriever = load_ticket_retriever()

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "last_result" not in st.session_state:
        st.session_state.last_result = None

    threshold = st.slider(
        "Auto-suggest confidence threshold", 0.50, 0.95, 0.80, step=0.05,
        help="Only draft a suggested response when the top match's similarity clears this bar.",
    )

    # --- Chat window ---
    chat_container = st.container(height=350, border=True)
    with chat_container:
        for msg in st.session_state.chat_history:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

    st.caption("Try:")
    ex_col1, ex_col2, ex_col3 = st.columns(3)
    examples = [
        "I want to cancel my order",
        "where is my money back for the returned item",
        "how do I change my shipping address",
    ]
    example_clicked = None
    for col, example in zip([ex_col1, ex_col2, ex_col3], examples):
        if col.button(example, use_container_width=True, key=f"ex_{example}"):
            example_clicked = example

    user_message = st.chat_input("Type a customer message...")
    incoming = user_message or example_clicked

    if incoming:
        st.session_state.chat_history.append({"role": "user", "content": incoming})
        result = retriever.suggest_response(incoming.strip(), top_k=5, threshold=threshold)
        st.session_state.last_result = result

        if result["confident"]:
            reply = (
                f"{result['suggested_response']}\n\n"
                f"*(auto-suggested — top match similarity {result['similarity']:.3f}, "
                f"intent `{result['matched_intent']}`; review before sending, "
                f"placeholders like {{{{Order Number}}}} need filling in)*"
            )
        else:
            reply = (
                f"I don't have a confident match for that (top similarity "
                f"{result.get('top_similarity', 0):.3f} < threshold {threshold}). "
                f"An agent should draft this one manually — see similar tickets "
                f"below for reference."
            )
        st.session_state.chat_history.append({"role": "assistant", "content": reply})
        st.rerun()

    if st.session_state.chat_history:
        if st.button("Clear chat"):
            st.session_state.chat_history = []
            st.session_state.last_result = None
            st.rerun()

    # --- Detailed breakdown of the most recent query ---
    if st.session_state.last_result:
        st.divider()
        st.caption("Similar past tickets for the most recent message:")
        for i, r in enumerate(st.session_state.last_result["results"], start=1):
            with st.container(border=True):
                st.markdown(f"**#{i}** · similarity `{r['similarity']:.3f}` · intent `{r['intent']}`")
                st.markdown(f"*Past ticket:* {r['instruction']}")
                st.markdown(f"*Resolution:* {r['response'][:300]}...")

    with st.expander("What intents does this dataset cover?"):
        intent_counts = retriever.metadata["intent"].value_counts().head(15)
        st.bar_chart(intent_counts)
        st.caption(f"Top 15 of 27 total intents, across {len(retriever.metadata)} indexed tickets.")


def churn_predictor_tab():
    st.subheader("📉 Churn Risk Predictor")
    st.caption(
        "Enter a customer's profile to estimate churn risk, using a logistic "
        "regression model trained on the real IBM Telco Customer Churn dataset "
        "(ROC-AUC 0.84)."
    )
    with st.spinner("Loading churn model ..."):
        logreg, scaler, xgb_model, feature_columns = load_churn_models()

    col1, col2 = st.columns(2)
    with col1:
        tenure = st.slider("Tenure (months)", 0, 72, 12)
        monthly_charges = st.slider("Monthly charges ($)", 18.0, 120.0, 65.0)
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        internet = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"])
    with col2:
        payment = st.selectbox(
            "Payment method",
            ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
        )
        paperless = st.checkbox("Paperless billing", value=True)
        senior = st.checkbox("Senior citizen")
        partner = st.checkbox("Has partner")

    if st.button("Predict churn risk", type="primary"):
        total_charges = monthly_charges * max(tenure, 1)

        row = {col: 0 for col in feature_columns}
        row["tenure"] = tenure
        row["MonthlyCharges"] = monthly_charges
        row["TotalCharges"] = total_charges
        row["SeniorCitizen"] = int(senior)
        row["Partner"] = int(partner)
        row["PaperlessBilling"] = int(paperless)

        contract_col = f"Contract_{contract}"
        if contract_col in row:
            row[contract_col] = 1
        internet_col = f"InternetService_{internet}"
        if internet_col in row:
            row[internet_col] = 1
        payment_col = f"PaymentMethod_{payment}"
        if payment_col in row:
            row[payment_col] = 1

        X = pd.DataFrame([row])[feature_columns]
        X_scaled = scaler.transform(X)
        prob = logreg.predict_proba(X_scaled)[0, 1]

        st.metric("Predicted churn probability", f"{prob:.1%}")
        if prob >= 0.5:
            st.warning("⚠️ High churn risk — consider proactive retention outreach.")
        else:
            st.success("✅ Low churn risk.")

        # Explainability: for logistic regression, each feature's
        # contribution to the (pre-sigmoid) risk score is coefficient x
        # scaled value. This is a simplified, interpretable stand-in for a
        # full SHAP analysis — exact for a linear model like this one,
        # since logistic regression's decision function IS a weighted sum
        # of scaled features, unlike a tree ensemble where feature
        # interactions make per-feature attribution more approximate.
        contributions = logreg.coef_[0] * X_scaled[0]
        contrib_series = pd.Series(contributions, index=feature_columns).sort_values()

        st.caption("What drove this prediction (top factors, showing each feature's actual value):")
        top_increasing = contrib_series.tail(5).iloc[::-1]
        top_decreasing = contrib_series.head(5)

        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("**⬆️ Increasing risk:**")
            for feat, val in top_increasing.items():
                if val > 0:
                    st.markdown(f"- `{feat}` = {row[feat]} (+{val:.2f})")
        with col_b:
            st.markdown("**⬇️ Decreasing risk:**")
            for feat, val in top_decreasing.items():
                if val < 0:
                    st.markdown(f"- `{feat}` = {row[feat]} ({val:.2f})")
        st.caption(
            "Note: for yes/no features, a value of 0 can still show a positive "
            "contribution — that means NOT having this attribute is itself a risk "
            "factor relative to the average customer, not a display error."
        )


def ab_test_tab():
    st.subheader("🧪 A/B Test: Does Retrieval Assistance Help?")
    st.caption(
        "A **simulated** experiment (RetainIQ has no live support team to test "
        "on) — but analyzed with the same statistical rigor a real A/B test "
        "would require. Adjust the assumptions below and watch the analysis "
        "recompute live — this is meant to build intuition for how effect "
        "size and sample size interact, not just show one fixed result."
    )

    from generate_experiment_data import simulate_resolution_times
    from analyze_experiment import cohens_d, bootstrap_ci_diff_means, required_sample_size
    from scipy import stats as scipy_stats

    col1, col2, col3 = st.columns(3)
    with col1:
        n_per_group = st.slider("Sample size per group", 20, 1000, 300, step=20)
    with col2:
        effect_pct = st.slider("Assumed treatment effect (% faster)", 0, 40, 15, step=1)
    with col3:
        alpha = st.select_slider("Significance level (alpha)", [0.01, 0.05, 0.10], value=0.05)

    control, treatment = simulate_resolution_times(
        n_per_group, treatment_effect=effect_pct / 100, seed=42
    )

    t_stat, p_value = scipy_stats.ttest_ind(control, treatment, equal_var=False)
    d = cohens_d(control, treatment)
    ci_low, ci_high = bootstrap_ci_diff_means(control, treatment, n_boot=2000)  # fewer boots for live responsiveness

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Control median", f"{np.median(control):.1f} min")
    m2.metric("Treatment median", f"{np.median(treatment):.1f} min")
    m3.metric("p-value", f"{p_value:.4f}")
    m4.metric("Cohen's d", f"{abs(d):.3f}")

    if p_value < alpha:
        st.success(
            f"✅ Statistically significant at alpha={alpha} — the observed difference "
            f"is unlikely to be due to chance alone at this sample size."
        )
    else:
        st.error(
            f"❌ NOT statistically significant at alpha={alpha} — cannot confidently "
            f"say the two groups differ at this sample size."
        )

    st.caption(f"Bootstrap 95% CI on mean difference: [{ci_low:.2f}, {ci_high:.2f}] minutes"
               + (" (excludes 0 — consistent with a real effect)" if ci_low > 0 else " (includes 0 — inconclusive)"))

    st.divider()
    st.markdown("**Power analysis:** how much data would be needed for a smaller, harder-to-detect effect?")
    smaller_d = abs(d) / 2 if d != 0 else 0.01
    n_needed = required_sample_size(smaller_d, alpha=alpha)
    st.caption(
        f"If the true effect were half the size currently assumed (d={smaller_d:.3f}), "
        f"reliably detecting it (power=0.80) would need **~{n_needed} tickets per group** — "
        f"{'more' if n_needed > n_per_group else 'fewer'} than the {n_per_group} used above."
    )

    st.info(
        "**Why this matters beyond the headline result:** a significant p-value only "
        "says an effect was detected at this specific sample size. The power analysis "
        "is the practically useful number — it tells you how much data you'd need "
        "before trusting a smaller, more realistic effect size."
    )


def main():
    with st.sidebar:
        st.markdown("### 📊 About RetainIQ")
        st.markdown(
            "A customer support intelligence platform combining three modules:\n\n"
            "- **Semantic ticket search** — FAISS + sentence-transformers over "
            "5,000 real support tickets\n"
            "- **Churn prediction** — logistic regression / XGBoost on the real "
            "IBM Telco dataset (ROC-AUC 0.84)\n"
            "- **A/B test analysis** — Welch's t-test, Cohen's d, bootstrap CI, "
            "and power analysis on a simulated experiment\n"
        )
        st.markdown("[View source on GitHub](https://github.com/Bhawnakapri/RetainIQ)")

    st.title("📊 RetainIQ")
    st.caption("Customer support intelligence: semantic ticket search, churn prediction, and experiment analysis.")

    tab1, tab2, tab3 = st.tabs(["Ticket Search", "Churn Predictor", "A/B Test Results"])
    with tab1:
        ticket_search_tab()
    with tab2:
        churn_predictor_tab()
    with tab3:
        ab_test_tab()

    st.divider()
    st.caption("[GitHub](https://github.com/Bhawnakapri/RetainIQ)")


if __name__ == "__main__":
    main()