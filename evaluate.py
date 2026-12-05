"""Run end-to-end evaluation for the Credit Decision Simulator.

Outputs:
1. Data summary (source, rows, default rate, missing income %).
2. Model comparison: with age vs. without age (Validation AUC & Test AUC).
3. Validation cut-off selection & one-shot Test set performance.
4. Three-scenario loss sensitivity table.
5. Three concrete failure cases from the test set (false positives / false negatives).
"""

from __future__ import annotations

import numpy as np

from src.credit_engine import (
    build_policy_table,
    explain_applicant_risk,
    load_config,
    load_credit_data,
    prepare_features,
    run_loss_sensitivity,
    select_best_cutoff,
    split_data,
    train_risk_model,
    train_tree_model,
)


def main() -> None:
    cfg = load_config("config.json")
    df, source = load_credit_data(cfg)
    print(f"Data source: {source}")
    print(
        f"Rows: {len(df):,} | Columns: {df.shape[1]} | "
        f"Default rate (SeriousDlqin2yrs=1): {df['SeriousDlqin2yrs'].mean():.2%} "
        f"({int(df['SeriousDlqin2yrs'].sum()):,} defaults)"
    )

    print("\n--- Step 1: Load and Look (Missing & Extreme Values Before Cleaning) ---")
    missing_pct = (df.isna().mean() * 100).round(2)
    for col, pct in missing_pct[missing_pct > 0].items():
        print(f"Missing {col}: {pct:.2f}% ({int(df[col].isna().sum()):,} rows)")
    print(
        f"RevolvingUtilizationOfUnsecuredLines -> 99th pct: "
        f"{df['RevolvingUtilizationOfUnsecuredLines'].quantile(0.99):.2f}, "
        f"max: {df['RevolvingUtilizationOfUnsecuredLines'].max():,.2f}"
    )
    print(
        f"DebtRatio -> 99th pct: {df['DebtRatio'].quantile(0.99):,.2f}, "
        f"max: {df['DebtRatio'].max():,.2f}"
    )
    print(f"age -> min: {int(df['age'].min())}, max: {int(df['age'].max())}\n")

    cutoffs = np.arange(
        cfg["policy"]["cutoff_min"],
        cfg["policy"]["cutoff_max"] + 1e-9,
        cfg["policy"]["cutoff_step"],
    )
    gain = cfg["economics_assumptions"]["gain_per_good_customer"]
    loss = cfg["economics_assumptions"]["loss_per_default"]

    # 1. Compare with age vs. without age
    results = {}
    for include_age in [True, False]:
        label = "with_age" if include_age else "without_age"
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
        results[label] = (X, splits, model, val_auc, test_auc)
        print(f"Model [{label}]: Val AUC = {val_auc:.3f} | Test AUC = {test_auc:.3f}")

    # Use primary model (with_age for baseline analysis)
    X, splits, model, val_auc_lr, test_auc_lr = results["with_age"]
    tree_model, val_auc_tree, test_auc_tree = train_tree_model(
        splits, random_state=cfg["data"]["random_state"]
    )
    print(f"Model [v2_tree_with_age]: Val AUC = {val_auc_tree:.3f} | Test AUC = {test_auc_tree:.3f}")

    val_pd = model.predict_proba(splits.X_val)[:, 1]
    test_pd = model.predict_proba(splits.X_test)[:, 1]
    tree_val_pd = tree_model.predict_proba(splits.X_val)[:, 1]
    tree_test_pd = tree_model.predict_proba(splits.X_test)[:, 1]

    tree_val_tab = build_policy_table(
        tree_val_pd,
        splits.y_val,
        cutoffs,
        gain=gain,
        loss=loss,
        income_missing_mask=splits.X_val["income_missing"],
        max_default_guardrail=cfg["policy"]["max_approved_default_rate_guardrail"],
        min_missing_income_ratio=cfg["policy"]["min_missing_income_approval_ratio"],
    )
    tree_best_val = select_best_cutoff(tree_val_tab, enforce_guardrails=True)
    tree_test_tab = build_policy_table(
        tree_test_pd,
        splits.y_test,
        [float(tree_best_val["cutoff"])],
        gain=gain,
        loss=loss,
        income_missing_mask=splits.X_test["income_missing"],
    ).iloc[0]
    print(
        f"v2 Tree Test @ cut-off {tree_best_val['cutoff']:.2f} -> "
        f"Approval: {tree_test_tab['approval_rate']:.1%}, "
        f"Default Rate: {tree_test_tab['bad_rate_approved']:.2%}, "
        f"Profit/1k: INR {tree_test_tab['profit_per_1000']:,.0f}"
    )

    val_tab = build_policy_table(
        val_pd,
        splits.y_val,
        cutoffs,
        gain=gain,
        loss=loss,
        income_missing_mask=splits.X_val["income_missing"],
        max_default_guardrail=cfg["policy"]["max_approved_default_rate_guardrail"],
        min_missing_income_ratio=cfg["policy"]["min_missing_income_approval_ratio"],
    )
    best_val = select_best_cutoff(val_tab, enforce_guardrails=True)
    chosen_cutoff = float(best_val["cutoff"])

    test_tab = build_policy_table(
        test_pd,
        splits.y_test,
        [chosen_cutoff],
        gain=gain,
        loss=loss,
        income_missing_mask=splits.X_test["income_missing"],
        max_default_guardrail=cfg["policy"]["max_approved_default_rate_guardrail"],
        min_missing_income_ratio=cfg["policy"]["min_missing_income_approval_ratio"],
    ).iloc[0]

    print("\n--- Chosen Cut-off (selected on Validation, reported once on Test) ---")
    print(f"Validation Best Cut-off: {chosen_cutoff:.2f}")
    print(
        f"Validation -> Approval: {best_val['approval_rate']:.1%}, "
        f"Approved Default Rate: {best_val['bad_rate_approved']:.2%}, "
        f"Profit/1k: INR {best_val['profit_per_1000']:,.0f}"
    )
    print(
        f"Test       -> Approval: {test_tab['approval_rate']:.1%}, "
        f"Approved Default Rate: {test_tab['bad_rate_approved']:.2%}, "
        f"Profit/1k: INR {test_tab['profit_per_1000']:,.0f}"
    )

    print("\n--- Sensitivity Table (Validation) ---")
    sens = run_loss_sensitivity(
        val_pd,
        splits.y_val,
        cutoffs,
        gain=gain,
        loss_scenarios=cfg["economics_assumptions"]["sensitivity_loss_scenarios"],
        income_missing_mask=splits.X_val["income_missing"],
    )
    print(sens.to_string(index=False))

    # 3 concrete failure cases on Test set
    print("\n--- 3 Concrete Failure Examples (Test Set) ---")
    test_eval = splits.X_test.copy()
    test_eval["y_true"] = splits.y_test.values
    test_eval["pd_score"] = test_pd

    false_negatives = test_eval[(test_eval["pd_score"] <= chosen_cutoff) & (test_eval["y_true"] == 1)]
    false_positives = test_eval[(test_eval["pd_score"] > chosen_cutoff) & (test_eval["y_true"] == 0)]

    if not false_negatives.empty:
        fn_low = false_negatives.sort_values("pd_score").iloc[0]
        print(
            f"1) False Negative (Approved but Defaulted): PD={fn_low['pd_score']:.3f}, "
            f"Util={fn_low['RevolvingUtilizationOfUnsecuredLines']:.2f}, "
            f"Late90={int(fn_low['NumberOfTimes90DaysLate'])}, "
            f"IncomeMissing={int(fn_low['income_missing'])}"
        )
    if len(false_negatives) > 1:
        fn_mid = false_negatives.sort_values("pd_score").iloc[len(false_negatives) // 2]
        print(
            f"2) False Negative (Borderline Approved, Defaulted): PD={fn_mid['pd_score']:.3f}, "
            f"Util={fn_mid['RevolvingUtilizationOfUnsecuredLines']:.2f}, "
            f"DebtRatio={fn_mid['DebtRatio']:.2f}, "
            f"Late30={int(fn_mid['NumberOfTime30-59DaysPastDueNotWorse'])}"
        )
    if not false_positives.empty:
        fp_high = false_positives.sort_values("pd_score", ascending=False).iloc[0]
        reasons = explain_applicant_risk(model, fp_high[X.columns], list(X.columns), top_n=3)
        top_r = ", ".join(r["label"] for r in reasons)
        print(
            f"3) False Positive (Declined but Paid Back): PD={fp_high['pd_score']:.3f}, "
            f"Top risk drivers: [{top_r}]"
        )


if __name__ == "__main__":
    main()
