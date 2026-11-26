"""
Advanced Customer Churn Intelligence & Retention Command Center
Replace your existing `app.py` with this file.
Run locally: streamlit run app.py
"""

import json
import os
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from train import train_and_save

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
DATA_PATH = os.path.join(BASE_DIR, "data", "churn.csv")
PIPELINE_PATH = os.path.join(MODELS_DIR, "churn_pipeline.joblib")
METADATA_PATH = os.path.join(MODELS_DIR, "metadata.json")

st.set_page_config(
    page_title="ChurnGuard AI | Retention Command Center",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Modern SaaS CSS
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    .stApp {
        background-color: #F4F7FB;
    }
    /* Hero Banner */
    .hero-card {
        background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 60%, #2563EB 100%);
        padding: 1.75rem 2rem;
        border-radius: 16px;
        color: #FFFFFF;
        margin-bottom: 1.25rem;
        box-shadow: 0 10px 25px -5px rgba(30, 58, 138, 0.25);
    }
    .hero-badge {
        display: inline-block;
        background: rgba(255, 255, 255, 0.16);
        backdrop-filter: blur(6px);
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        margin-bottom: 0.5rem;
    }
    .hero-title {
        font-size: 1.85rem;
        font-weight: 700;
        margin: 0;
        line-height: 1.2;
    }
    .hero-sub {
        color: #CBD5E1;
        font-size: 0.96rem;
        margin-top: 0.35rem;
        margin-bottom: 0;
    }
    /* KPI Cards */
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 1.15rem 1.25rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
        transition: transform 0.15s ease;
    }
    .kpi-label {
        font-size: 0.8rem;
        font-weight: 600;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 0.03em;
    }
    .kpi-value {
        font-size: 1.65rem;
        font-weight: 700;
        color: #0F172A;
        margin: 0.2rem 0;
    }
    .kpi-delta {
        font-size: 0.8rem;
        font-weight: 500;
        color: #2563EB;
    }
    /* Risk Status Cards */
    .risk-banner-high {
        background: linear-gradient(135deg, #FEF2F2 0%, #FEE2E2 100%);
        border-left: 5px solid #DC2626;
        padding: 1.1rem 1.3rem;
        border-radius: 12px;
        color: #7F1D1D;
        margin-bottom: 1rem;
    }
    .risk-banner-med {
        background: linear-gradient(135deg, #FFFBEB 0%, #FEF3C7 100%);
        border-left: 5px solid #D97706;
        padding: 1.1rem 1.3rem;
        border-radius: 12px;
        color: #78350F;
        margin-bottom: 1rem;
    }
    .risk-banner-low {
        background: linear-gradient(135deg, #ECFDF5 0%, #D1FAE5 100%);
        border-left: 5px solid #059669;
        padding: 1.1rem 1.3rem;
        border-radius: 12px;
        color: #064E3B;
        margin-bottom: 1rem;
    }
    .action-item {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 0.75rem 1rem;
        margin-bottom: 0.55rem;
        font-size: 0.92rem;
        color: #1E293B;
        box-shadow: 0 1px 3px rgba(0,0,0,0.03);
    }
    /* Tabs styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: #FFFFFF;
        padding: 6px;
        border-radius: 12px;
        border: 1px solid #E2E8F0;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 8px 16px;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_artifacts():
    if not os.path.exists(PIPELINE_PATH) or not os.path.exists(METADATA_PATH):
        train_and_save()
    pipeline = joblib.load(PIPELINE_PATH)
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    return pipeline, metadata


@st.cache_data
def load_dataset():
    if os.path.exists(DATA_PATH):
        df = pd.read_csv(DATA_PATH)
        df.columns = df.columns.str.strip()
        return df
    return None


def get_retention_playbook(prob: float, customer_row: dict) -> tuple[str, str, list[dict]]:
    actions = []
    contract_val = str(customer_row.get("Contract", "")).lower()
    tech_val = str(customer_row.get("TechSupport", "")).lower()
    payment_val = str(customer_row.get("PaymentMethod", "")).lower()

    if prob >= 0.70:
        tier = "CRITICAL / HIGH RISK"
        css_class = "risk-banner-high"
        actions.extend(
            [
                {"tag": "Immediate (24h)", "text": "Assign dedicated Customer Success Manager for personal retention outreach call."},
                {"tag": "Offer", "text": "Authorize 15–20% loyalty credit for 3 months or waive upcoming renewal/upgrade fee."},
            ]
        )
    elif prob >= 0.40:
        tier = "MODERATE / WATCHLIST"
        css_class = "risk-banner-med"
        actions.extend(
            [
                {"tag": "Automated Nurture", "text": "Trigger personalized ROI & usage-value summary email sequence."},
                {"tag": "Incentive", "text": "Offer complimentary 60-day trial of premium support or value-add bundle."},
            ]
        )
    else:
        tier = "HEALTHY / LOW RISK"
        css_class = "risk-banner-low"
        actions.extend(
            [
                {"tag": "Protect Margin", "text": "Do not issue discounts; customer exhibits strong retention signals."},
                {"tag": "Growth", "text": "Enroll in referral rewards or multi-year loyalty tier upgrade campaign."},
            ]
        )

    if contract_val == "month-to-month" and prob >= 0.35:
        actions.insert(0, {"tag": "Contract Lock-In", "text": "Pitch 1-Year Annual Plan with 1 month free to eliminate month-to-month churn."})
    if tech_val == "no" and prob >= 0.40:
        actions.append({"tag": "Support Friction", "text": "Include free Tech Support onboarding session to reduce service frustration."})
    if "electronic check" in payment_val and prob >= 0.40:
        actions.append({"tag": "Billing Stability", "text": "Offer $5/mo autopay credit for switching from Electronic Check to Card/Bank transfer."})

    return tier, css_class, actions


pipeline, metadata = load_artifacts()
raw_df = load_dataset()
schema = metadata["schema"]
feature_order = metadata["feature_order"]

# ==================== SIDEBAR ====================
with st.sidebar:
    st.markdown("### 🛡️ ChurnGuard AI")
    st.caption("Enterprise Retention Intelligence")
    st.markdown("---")

    st.markdown("**⚙️ Alert Sensitivity**")
    decision_threshold = st.slider(
        "Churn Classification Threshold",
        min_value=0.15,
        max_value=0.85,
        value=0.50,
        step=0.05,
        help="Lower threshold catches more churners (higher recall); higher threshold reduces false alarms.",
    )

    st.markdown("**💰 Business Impact Assumptions**")
    avg_ltv_months = st.number_input("Retention Horizon (Months)", min_value=1, max_value=36, value=12)
    default_arpu = float(schema.get("MonthlyCharges", {}).get("default", 65.0))
    arpu_fallback = st.number_input("Avg Monthly Revenue / User ($)", min_value=5.0, max_value=5000.0, value=round(default_arpu, 2))

    st.markdown("---")
    st.markdown("**🔄 Live Model Retraining**")
    uploaded_train = st.file_uploader("Upload new churn.csv", type=["csv"], key="train_csv")
    if uploaded_train is not None:
        os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)
        with open(DATA_PATH, "wb") as f:
            f.write(uploaded_train.getbuffer())
        if st.button("Retrain & Deploy Champion", use_container_width=True, type="primary"):
            with st.spinner("Benchmarking models & updating pipeline..."):
                train_and_save(DATA_PATH)
                st.cache_resource.clear()
                st.cache_data.clear()
            st.success("New champion model deployed!")
            st.rerun()

# ==================== HERO HEADER ====================
st.markdown(
    f"""
    <div class="hero-card">
        <div class="hero-badge">● LIVE PRODUCTION PIPELINE • {metadata['best_model'].upper()}</div>
        <h1 class="hero-title">Customer Churn Prediction & Retention Command Center</h1>
        <p class="hero-sub">Real-time churn risk scoring, revenue-at-risk forecasting, interactive What-If simulation, and automated retention playbooks.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ==================== TOP KPI STRIP ====================
k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Champion Model</div>
            <div class="kpi-value">{metadata['best_model'].split()[0]}</div>
            <div class="kpi-delta">ROC-AUC: {metadata['metrics']['roc_auc']:.3f}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k2:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Model Accuracy</div>
            <div class="kpi-value">{metadata['metrics']['accuracy']*100:.1f}%</div>
            <div class="kpi-delta">F1-Score: {metadata['metrics']['f1_score']:.3f}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k3:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Baseline Churn Rate</div>
            <div class="kpi-value">{metadata['churn_rate']}%</div>
            <div class="kpi-delta">{metadata['dataset_rows']:,} training records</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k4:
    est_annual_risk = int(metadata["dataset_rows"] * (metadata["churn_rate"] / 100.0) * arpu_fallback * avg_ltv_months)
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Est. {avg_ltv_months}M Revenue at Risk</div>
            <div class="kpi-value">${est_annual_risk:,.0f}</div>
            <div class="kpi-delta">Based on ${arpu_fallback:.0f}/mo ARPU</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)

# ==================== MAIN NAVIGATION TABS ====================
tab1, tab2, tab3, tab4 = st.tabs(
    [
        "🎯 Customer Predictor & What-If Simulator",
        "📂 Batch Scoring & Revenue-at-Risk",
        "🔍 Cohort & Data Explorer",
        "🧠 Model Diagnostics & Leaderboard",
    ]
)

# -------------------- TAB 1: PREDICTOR + WHAT-IF SIMULATOR --------------------
with tab1:
    left_col, right_col = st.columns([1.15, 1.0], gap="large")

    with left_col:
        st.subheader("Customer Profile & Live Controls")
        st.caption("Adjust any attribute below — predictions and retention playbooks update dynamically.")

        user_inputs = {}
        grid_cols = st.columns(2)
        for idx, col_name in enumerate(feature_order):
            meta = schema[col_name]
            with grid_cols[idx % 2]:
                if meta["type"] == "numeric":
                    if meta["is_int"]:
                        user_inputs[col_name] = st.slider(
                            col_name,
                            min_value=int(meta["min"]),
                            max_value=int(max(meta["max"], meta["min"] + 1)),
                            value=int(meta["default"]),
                            step=1,
                            key=f"inp_{col_name}",
                        )
                    else:
                        user_inputs[col_name] = st.number_input(
                            col_name,
                            min_value=float(meta["min"]),
                            max_value=float(max(meta["max"] * 2, meta["min"] + 1.0)),
                            value=float(round(meta["default"], 2)),
                            key=f"inp_{col_name}",
                        )
                else:
                    options = meta["options"]
                    default_idx = options.index(meta["default"]) if meta["default"] in options else 0
                    user_inputs[col_name] = st.selectbox(
                        col_name, options=options, index=default_idx, key=f"inp_{col_name}"
                    )

    # Live Inference
    input_df = pd.DataFrame([user_inputs])[feature_order]
    churn_prob = float(pipeline.predict_proba(input_df)[0][1])
    will_churn = churn_prob >= decision_threshold
    tier, css_class, actions = get_retention_playbook(churn_prob, user_inputs)

    cust_monthly = float(user_inputs.get("MonthlyCharges", arpu_fallback))
    cust_value_at_risk = cust_monthly * avg_ltv_months * churn_prob

    with right_col:
        st.subheader("Real-Time Risk Assessment")

        # Gauge Chart
        fig_gauge = go.Figure(
            go.Indicator(
                mode="gauge+number+delta",
                value=round(churn_prob * 100, 1),
                number={"suffix": "%", "font": {"size": 42, "color": "#0F172A"}},
                delta={
                    "reference": metadata["churn_rate"],
                    "increasing": {"color": "#DC2626"},
                    "decreasing": {"color": "#059669"},
                    "suffix": "% vs avg",
                },
                gauge={
                    "axis": {"range": [0, 100], "tickwidth": 1},
                    "bar": {"color": "#DC2626" if churn_prob >= 0.7 else ("#D97706" if churn_prob >= 0.4 else "#059669")},
                    "bgcolor": "white",
                    "steps": [
                        {"range": [0, 40], "color": "#ECFDF5"},
                        {"range": [40, 70], "color": "#FFFBEB"},
                        {"range": [70, 100], "color": "#FEF2F2"},
                    ],
                    "threshold": {
                        "line": {"color": "#0F172A", "width": 3},
                        "thickness": 0.8,
                        "value": decision_threshold * 100,
                    },
                },
            )
        )
        fig_gauge.update_layout(
            height=240,
            margin=dict(l=20, r=20, t=20, b=10),
            paper_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_gauge, use_container_width=True)

        # Risk Banner
        verdict_text = "LIKELY TO CHURN" if will_churn else "LIKELY TO STAY"
        st.markdown(
            f"""
            <div class="{css_class}">
                <strong>{tier} — {verdict_text}</strong><br/>
                Expected {avg_ltv_months}-Month Revenue at Risk: <strong>${cust_value_at_risk:,.2f}</strong>
                (Threshold: {int(decision_threshold*100)}%)
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Actionable Playbook
        st.markdown("**📋 Prescriptive Retention Playbook**")
        for act in actions:
            st.markdown(
                f"""
                <div class="action-item">
                    <span style="background:#EFF6FF; color:#1D4ED8; font-weight:600; padding:2px 8px; border-radius:6px; font-size:0.78rem; margin-right:6px;">
                        {act['tag']}
                    </span>
                    {act['text']}
                </div>
                """,
                unsafe_allow_html=True,
            )

        # What-If Sensitivity Curve (if tenure or MonthlyCharges exist)
        sim_col = "tenure" if "tenure" in feature_order else ("MonthlyCharges" if "MonthlyCharges" in feature_order else None)
        if sim_col:
            sim_min, sim_max = schema[sim_col]["min"], schema[sim_col]["max"]
            grid_vals = np.linspace(sim_min, sim_max, 25)
            if schema[sim_col]["is_int"]:
                grid_vals = np.unique(np.round(grid_vals).astype(int))
            sim_rows = pd.DataFrame([user_inputs] * len(grid_vals))[feature_order]
            sim_rows[sim_col] = grid_vals
            sim_probs = pipeline.predict_proba(sim_rows)[:, 1] * 100

            fig_sim = px.area(
                x=grid_vals,
                y=sim_probs,
                labels={"x": f"What-If: {sim_col}", "y": "Churn Probability (%)"},
                title=f"What-If Simulation: Impact of '{sim_col}' on This Customer",
            )
            fig_sim.update_traces(line_color="#2563EB", fillcolor="rgba(37, 99, 235, 0.14)")
            fig_sim.add_hline(y=decision_threshold * 100, line_dash="dash", line_color="#DC2626")
            fig_sim.update_layout(height=230, margin=dict(l=10, r=10, t=40, b=10), paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_sim, use_container_width=True)

# -------------------- TAB 2: BATCH SCORING --------------------
with tab2:
    st.subheader("Bulk Customer Scoring & Financial Exposure")
    col_dl, col_up = st.columns([1, 2])
    with col_dl:
        sample_row = pd.DataFrame([{k: schema[k]["default"] for k in feature_order}])
        st.download_button(
            "⬇️ Download CSV Template",
            data=sample_row.to_csv(index=False).encode("utf-8"),
            file_name="churn_batch_template.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with col_up:
        batch_file = st.file_uploader("Upload customer CSV to score", type=["csv"], key="batch_csv")

    if batch_file is not None:
        batch_df = pd.read_csv(batch_file)
        batch_df.columns = batch_df.columns.str.strip()
        missing_cols = [c for c in feature_order if c not in batch_df.columns]

        if missing_cols:
            st.error(f"Uploaded CSV is missing required feature columns: {missing_cols}")
        else:
            probs = pipeline.predict_proba(batch_df[feature_order])[:, 1]
            scored_df = batch_df.copy()
            scored_df["Churn_Probability_%"] = (probs * 100).round(2)
            scored_df["Risk_Tier"] = [
                "High Risk" if p >= 0.70 else ("Medium Risk" if p >= 0.40 else "Low Risk") for p in probs
            ]
            scored_df["Predicted_Churn"] = ["Yes" if p >= decision_threshold else "No" for p in probs]

            monthly_series = (
                pd.to_numeric(scored_df["MonthlyCharges"], errors="coerce").fillna(arpu_fallback)
                if "MonthlyCharges" in scored_df.columns
                else pd.Series([arpu_fallback] * len(scored_df))
            )
            scored_df["Est_Revenue_At_Risk_$"] = (monthly_series * avg_ltv_months * probs).round(2)

            b1, b2, b3, b4 = st.columns(4)
            b1.metric("Customers Scored", f"{len(scored_df):,}")
            b2.metric("High-Risk Accounts", f"{int((probs >= 0.70).sum()):,}")
            b3.metric("Predicted Churners", f"{int((probs >= decision_threshold).sum()):,}")
            b4.metric("Total Revenue at Risk", f"${scored_df['Est_Revenue_At_Risk_$'].sum():,.0f}")

            c_left, c_right = st.columns([1, 1.4])
            with c_left:
                tier_counts = scored_df["Risk_Tier"].value_counts().reset_index()
                tier_counts.columns = ["Risk_Tier", "Customers"]
                fig_pie = px.pie(
                    tier_counts,
                    names="Risk_Tier",
                    values="Customers",
                    hole=0.55,
                    color="Risk_Tier",
                    color_discrete_map={"High Risk": "#DC2626", "Medium Risk": "#F59E0B", "Low Risk": "#10B981"},
                    title="Portfolio Risk Distribution",
                )
                fig_pie.update_layout(height=320, margin=dict(l=10, r=10, t=40, b=10))
                st.plotly_chart(fig_pie, use_container_width=True)

            with c_right:
                fig_hist = px.histogram(
                    scored_df,
                    x="Churn_Probability_%",
                    nbins=25,
                    color="Risk_Tier",
                    color_discrete_map={"High Risk": "#DC2626", "Medium Risk": "#F59E0B", "Low Risk": "#10B981"},
                    title="Churn Probability Distribution Across Customers",
                )
                fig_hist.update_layout(height=320, margin=dict(l=10, r=10, t=40, b=10))
                st.plotly_chart(fig_hist, use_container_width=True)

            st.dataframe(
                scored_df.sort_values("Churn_Probability_%", ascending=False),
                use_container_width=True,
                height=340,
            )
            st.download_button(
                "⬇️ Download Full Scored Retention Report (CSV)",
                data=scored_df.to_csv(index=False).encode("utf-8"),
                file_name="churn_scored_retention_report.csv",
                mime="text/csv",
                type="primary",
            )

# -------------------- TAB 3: COHORT & DATA EXPLORER --------------------
with tab3:
    st.subheader("Interactive Churn Cohort Explorer")
    if raw_df is not None:
        target_matches = [c for c in raw_df.columns if c.lower().rstrip("?") == "churn"]
        if target_matches:
            t_col = target_matches[0]
            cat_cols = [c for c in feature_order if schema[c]["type"] == "categorical"]
            num_cols = [c for c in feature_order if schema[c]["type"] == "numeric"]

            exp_c1, exp_c2 = st.columns(2)
            with exp_c1:
                if cat_cols:
                    selected_cat = st.selectbox("Segment Churn Rate by Category:", cat_cols, index=0)
                    fig_cat = px.histogram(
                        raw_df,
                        x=selected_cat,
                        color=t_col,
                        barmode="group",
                        text_auto=True,
                        color_discrete_sequence=["#10B981", "#EF4444"],
                        title=f"Churn Breakdown by {selected_cat}",
                    )
                    fig_cat.update_layout(height=370)
                    st.plotly_chart(fig_cat, use_container_width=True)

            with exp_c2:
                if num_cols:
                    selected_num = st.selectbox("Compare Numeric Distribution by Churn:", num_cols, index=0)
                    fig_box = px.box(
                        raw_df,
                        x=t_col,
                        y=selected_num,
                        color=t_col,
                        color_discrete_sequence=["#10B981", "#EF4444"],
                        title=f"{selected_num} Distribution: Retained vs. Churned",
                    )
                    fig_box.update_layout(height=370)
                    st.plotly_chart(fig_box, use_container_width=True)
    else:
        st.info("Upload a dataset in the sidebar to explore customer cohorts.")

# -------------------- TAB 4: MODEL DIAGNOSTICS --------------------
with tab4:
    st.subheader("Automated Model Benchmark Leaderboard")
    lb_df = pd.DataFrame(metadata["leaderboard"]).T.reset_index().rename(columns={"index": "Algorithm"})
    lb_df["Status"] = lb_df["Algorithm"].apply(lambda x: "🏆 Champion" if x == metadata["best_model"] else "Evaluated")
    st.dataframe(lb_df, use_container_width=True, hide_index=True)

    d1, d2 = st.columns(2)
    with d1:
        feat_df = pd.DataFrame(metadata["top_features"])
        fig_imp = px.bar(
            feat_df.iloc[::-1],
            x="importance",
            y="feature",
            orientation="h",
            title="Top Predictive Churn Drivers",
            color="importance",
            color_continuous_scale="Blues",
        )
        fig_imp.update_layout(showlegend=False, height=420)
        st.plotly_chart(fig_imp, use_container_width=True)

    with d2:
        cm = metadata["metrics"]["confusion_matrix"]
        fig_cm = px.imshow(
            cm,
            text_auto=True,
            x=["Predicted: Stay (0)", "Predicted: Leave (1)"],
            y=["Actual: Stay (0)", "Actual: Leave (1)"],
            color_continuous_scale="Blues",
            title=f"Confusion Matrix — {metadata['best_model']}",
        )
        fig_cm.update_layout(height=420)
        st.plotly_chart(fig_cm, use_container_width=True)
