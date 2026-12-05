"""Streamlit dashboard for the Credit Decision Simulator (PM Edition)."""

from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from src.credit_engine import (
    assign_limit_band,
    build_policy_table,
    explain_applicant_risk,
    load_config,
    load_credit_data,
    prepare_features,
    run_loss_sensitivity,
    run_recession_stress_test,
    select_best_cutoff,
    split_data,
    train_risk_model,
    train_tree_model,
)

st.set_page_config(
    page_title="Credit Decision Simulator",
    page_icon="💳",
    layout="wide",
)


@st.cache_resource
def load_and_train(include_age: bool):
    cfg = load_config("config.json")
    df, source = load_credit_data(cfg)
    X, y = prepare_features(
        df,
        utilization_clip_upper=cfg["preprocessing"]["utilization_clip_upper"],
        include_age=include_age,
    )
    splits = split_data(
        X,
        y,
        test_size=cfg["preprocessing"]["test_size"],
        val_size_of_remaining=cfg["preprocessing"]["val_size_of_remaining"],
        random_state=cfg["data"]["random_state"],
    )
    model, val_auc, test_auc = train_risk_model(splits)
    tree_model, tree_val_auc, tree_test_auc = train_tree_model(
        splits, random_state=cfg["data"]["random_state"]
    )
    val_pd = model.predict_proba(splits.X_val)[:, 1]
    test_pd = model.predict_proba(splits.X_test)[:, 1]
    tree_val_pd = tree_model.predict_proba(splits.X_val)[:, 1]
    tree_test_pd = tree_model.predict_proba(splits.X_test)[:, 1]
    return (
        cfg,
        df,
        source,
        X,
        splits,
        model,
        val_auc,
        test_auc,
        val_pd,
        test_pd,
        tree_val_auc,
        tree_test_auc,
        tree_val_pd,
        tree_test_pd,
    )


def main() -> None:
    st.title("💳 Credit Decision Simulator")
    st.caption(
        "This is a teaching simulator. It does not make real credit decisions. "
        "Scores and flags are indicators for human review, not proof."
    )

    cfg = load_config("config.json")

    with st.sidebar:
        st.header("Policy & Assumptions")
        include_age = st.toggle(
            "Include 'age' feature in model",
            value=True,
            help="In real lending, personal attributes like age may be restricted. Toggle to compare.",
        )

        st.subheader("Economics (Assumptions)")
        st.caption(f"Scenario: {cfg.get('product_scenario', {}).get('name', 'Personal Loan')}")
        gain = st.number_input(
            "Net profit per repaid loan (₹ GAIN)",
            min_value=100.0,
            max_value=50000.0,
            value=float(cfg["economics_assumptions"]["gain_per_good_customer"]),
            step=500.0,
        )
        loss = st.number_input(
            "Net loss per default (₹ LOSS)",
            min_value=1000.0,
            max_value=200000.0,
            value=float(cfg["economics_assumptions"]["loss_per_default"]),
            step=2500.0,
        )
        stress_mult = st.slider(
            "Recession stress multiplier",
            min_value=1.0,
            max_value=2.5,
            value=1.0,
            step=0.25,
            help="Scales effective default loss to simulate a bad macro year.",
        )

        st.subheader("Guardrails (Assumptions)")
        max_default_guardrail = st.slider(
            "Max approved default rate",
            min_value=0.01,
            max_value=0.15,
            value=float(cfg["policy"]["max_approved_default_rate_guardrail"]),
            step=0.005,
            format="%.3f",
        )
        min_missing_ratio = st.slider(
            "Min missing-income approval ratio",
            min_value=0.0,
            max_value=1.0,
            value=float(cfg["policy"]["min_missing_income_approval_ratio"]),
            step=0.05,
        )
        enforce_guardrails = st.checkbox("Enforce guardrails for optimal pick", value=True)

    (
        _,
        df,
        source,
        X,
        splits,
        model,
        val_auc,
        test_auc,
        val_pd,
        test_pd,
        tree_val_auc,
        tree_test_auc,
        tree_val_pd,
        tree_test_pd,
    ) = load_and_train(include_age)

    cutoffs = np.arange(
        cfg["policy"]["cutoff_min"],
        cfg["policy"]["cutoff_max"] + 1e-9,
        cfg["policy"]["cutoff_step"],
    )

    effective_loss = loss * stress_mult
    val_table = build_policy_table(
        val_pd,
        splits.y_val,
        cutoffs,
        gain=gain,
        loss=effective_loss,
        income_missing_mask=splits.X_val["income_missing"],
        max_default_guardrail=max_default_guardrail,
        min_missing_income_ratio=min_missing_ratio,
    )
    best_val = select_best_cutoff(val_table, enforce_guardrails=enforce_guardrails)
    recommended_cutoff = float(best_val["cutoff"])

    st.info(
        f"**Data:** {source} ({len(df):,} rows, {df['SeriousDlqin2yrs'].mean():.2%} default rate) | "
        f"**Validation AUC:** {val_auc:.3f} | **Test AUC:** {test_auc:.3f} | "
        f"**Recommended Validation Cut-off:** {recommended_cutoff:.2f}"
    )

    tab1, tab2, tab3 = st.tabs(
        ["📊 Policy & Cut-off Simulator", "🔍 Applicant Lookup & Reasons", "🧪 Sensitivity & Fairness"]
    )

    with tab1:
        selected_cutoff = st.slider(
            "Approval Cut-off (approve if predicted PD ≤ cut-off)",
            min_value=float(cfg["policy"]["cutoff_min"]),
            max_value=float(cfg["policy"]["cutoff_max"]),
            value=recommended_cutoff,
            step=float(cfg["policy"]["cutoff_step"]),
            format="%.2f",
        )

        # Match closest row in val_table
        row_val = val_table.iloc[(val_table["cutoff"] - selected_cutoff).abs().argsort()[:1]].iloc[0]
        test_row = build_policy_table(
            test_pd,
            splits.y_test,
            [selected_cutoff],
            gain=gain,
            loss=effective_loss,
            income_missing_mask=splits.X_test["income_missing"],
            max_default_guardrail=max_default_guardrail,
            min_missing_income_ratio=min_missing_ratio,
        ).iloc[0]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Approval Rate (Val)", f"{row_val['approval_rate']:.1%}", f"Test: {test_row['approval_rate']:.1%}")
        c2.metric(
            "Approved Default Rate (Val)",
            f"{row_val['bad_rate_approved']:.2%}",
            f"Test: {test_row['bad_rate_approved']:.2%}",
            delta_color="inverse",
        )
        c3.metric(
            "Expected Profit / 1,000 (Val)",
            f"₹{row_val['profit_per_1000']:,.0f}",
            f"Test: ₹{test_row['profit_per_1000']:,.0f}",
        )
        c4.metric(
            "Guardrails (Val)",
            "PASS" if row_val["passes_guardrails"] else "FAIL",
            f"Missing-Inc Appr: {row_val['missing_income_approval_rate']:.1%}",
        )

        col_left, col_right = st.columns(2)
        with col_left:
            st.subheader("Expected Profit per 1,000 Applicants")
            profit_chart = (
                alt.Chart(val_table)
                .mark_line(point=True, color="#1f77b4")
                .encode(
                    x=alt.X("cutoff:Q", title="PD Cut-off"),
                    y=alt.Y("profit_per_1000:Q", title="Profit per 1,000"),
                    tooltip=["cutoff", "approval_rate", "bad_rate_approved", "profit_per_1000"],
                )
            )
            rule = (
                alt.Chart(pd.DataFrame({"cutoff": [selected_cutoff]}))
                .mark_rule(color="red", strokeDash=[4, 4])
                .encode(x="cutoff:Q")
            )
            st.altair_chart(profit_chart + rule, use_container_width=True)

        with col_right:
            st.subheader("Approval Rate vs. Approved Default Rate")
            melted = val_table.melt(
                id_vars=["cutoff"],
                value_vars=["approval_rate", "bad_rate_approved"],
                var_name="metric",
                value_name="rate",
            )
            rate_chart = (
                alt.Chart(melted)
                .mark_line(point=True)
                .encode(
                    x=alt.X("cutoff:Q", title="PD Cut-off"),
                    y=alt.Y("rate:Q", title="Rate", axis=alt.Axis(format="%")),
                    color=alt.Color("metric:N", title="Metric"),
                    tooltip=["cutoff", "metric", "rate"],
                )
            )
            st.altair_chart(rate_chart + rule, use_container_width=True)

        st.subheader("Validation Policy Table")
        st.dataframe(val_table, use_container_width=True, hide_index=True)

    with tab2:
        st.subheader("Single Applicant Decision & Top 3 Risk Drivers")
        test_df = splits.X_test.reset_index(drop=True)
        test_y = splits.y_test.reset_index(drop=True)

        idx = st.number_input(
            "Select Test Applicant Index",
            min_value=0,
            max_value=len(test_df) - 1,
            value=0,
            step=1,
        )
        applicant = test_df.iloc[int(idx)]
        pred_pd = float(test_pd[int(idx)])
        band = assign_limit_band(
            pred_pd, selected_cutoff, cfg["illustrative_limit_bands"]
        )
        reasons = explain_applicant_risk(model, applicant, list(X.columns), top_n=3)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Predicted Default Prob (PD)", f"{pred_pd:.2%}")
        m2.metric("Policy Decision", band["decision"])
        m3.metric("Illustrative Tier / Limit", f"{band['tier']} (₹{band['starting_limit']:,})")
        m4.metric("Actual Outcome (Test)", "Defaulted" if test_y.iloc[int(idx)] == 1 else "Repaid")

        st.caption(f"Limit Note: {band['note']}")

        st.markdown("**Top 3 Factors Pushing Risk Up:**")
        reasons_df = pd.DataFrame(reasons)
        st.dataframe(reasons_df, use_container_width=True, hide_index=True)

        with st.expander("View Applicant Raw Features"):
            st.dataframe(applicant.to_frame(name="value"), use_container_width=True)

    with tab3:
        st.subheader("Loss Assumption Sensitivity (Validation)")
        sens_df = run_loss_sensitivity(
            val_pd,
            splits.y_val,
            cutoffs,
            gain=gain,
            loss_scenarios=cfg["economics_assumptions"]["sensitivity_loss_scenarios"],
            income_missing_mask=splits.X_val["income_missing"],
        )
        st.dataframe(sens_df, use_container_width=True, hide_index=True)

        st.subheader("v1 Logistic Regression vs. v2 Gradient Boosted Tree")
        tree_val_table = build_policy_table(
            tree_val_pd,
            splits.y_val,
            cutoffs,
            gain=gain,
            loss=effective_loss,
            income_missing_mask=splits.X_val["income_missing"],
            max_default_guardrail=max_default_guardrail,
            min_missing_income_ratio=min_missing_ratio,
        )
        tree_best_val = select_best_cutoff(tree_val_table, enforce_guardrails=enforce_guardrails)
        tree_test_row = build_policy_table(
            tree_test_pd,
            splits.y_test,
            [float(tree_best_val["cutoff"])],
            gain=gain,
            loss=effective_loss,
            income_missing_mask=splits.X_test["income_missing"],
        ).iloc[0]
        lr_test_at_best = build_policy_table(
            test_pd,
            splits.y_test,
            [recommended_cutoff],
            gain=gain,
            loss=effective_loss,
            income_missing_mask=splits.X_test["income_missing"],
        ).iloc[0]
        v1_v2_df = pd.DataFrame(
            [
                {
                    "Model": "v1 Logistic Regression",
                    "Val AUC": round(val_auc, 4),
                    "Test AUC": round(test_auc, 4),
                    "Val Cut-off": recommended_cutoff,
                    "Test Profit / 1,000 (₹)": f"₹{lr_test_at_best['profit_per_1000']:,.0f}",
                    "Explainability": "Direct feature weights (Top 3 reasons)",
                },
                {
                    "Model": "v2 HistGradientBoosting",
                    "Val AUC": round(tree_val_auc, 4),
                    "Test AUC": round(tree_test_auc, 4),
                    "Val Cut-off": float(tree_best_val["cutoff"]),
                    "Test Profit / 1,000 (₹)": f"₹{tree_test_row['profit_per_1000']:,.0f}",
                    "Explainability": "Requires SHAP / post-hoc explanations",
                },
            ]
        )
        st.dataframe(v1_v2_df, use_container_width=True, hide_index=True)

        st.subheader("With vs. Without 'age' Feature Comparison")
        _, _, _, _, _, _, val_auc_with, test_auc_with, _, _, _, _, _, _ = load_and_train(True)
        _, _, _, _, _, _, val_auc_no, test_auc_no, _, _, _, _, _, _ = load_and_train(False)
        comp_df = pd.DataFrame(
            [
                {"Model": "With age", "Validation AUC": round(val_auc_with, 4), "Test AUC": round(test_auc_with, 4)},
                {"Model": "Without age", "Validation AUC": round(val_auc_no, 4), "Test AUC": round(test_auc_no, 4)},
            ]
        )
        st.dataframe(comp_df, use_container_width=True, hide_index=True)
        st.warning(
            "**Compliance & Reject Inference Note:** Using personal attributes like `age` may be restricted "
            "by fair-lending regulations. Additionally, real lenders only observe repayment outcomes for "
            "approved applicants (reject inference bias), which this static dataset does not model."
        )


if __name__ == "__main__":
    main()
