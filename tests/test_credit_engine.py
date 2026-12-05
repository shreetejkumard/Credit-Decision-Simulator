"""Unit tests for the Credit Decision Simulator core logic."""

import numpy as np
import pandas as pd

from src.credit_engine import (
    TARGET_COL,
    assign_limit_band,
    build_policy_table,
    explain_applicant_risk,
    generate_synthetic_credit_data,
    load_config,
    prepare_features,
    run_loss_sensitivity,
    select_best_cutoff,
    split_data,
    train_risk_model,
    train_tree_model,
)


def test_synthetic_data_schema_and_imbalance():
    df = generate_synthetic_credit_data(n_rows=4000, random_state=42)
    assert df.shape == (4000, 11)
    assert TARGET_COL in df.columns
    default_rate = df[TARGET_COL].mean()
    assert 0.03 < default_rate < 0.12
    assert df["MonthlyIncome"].isna().mean() > 0.10
    assert (df["RevolvingUtilizationOfUnsecuredLines"] > 2.5).any()


def test_prepare_features_clips_utilization_and_preserves_missing_flag():
    df = generate_synthetic_credit_data(n_rows=500, random_state=7)
    X_with_age, y = prepare_features(df, utilization_clip_upper=2.5, include_age=True)
    assert "age" in X_with_age.columns
    assert "income_missing" in X_with_age.columns
    assert X_with_age["RevolvingUtilizationOfUnsecuredLines"].max() <= 2.5
    assert X_with_age["income_missing"].sum() == df["MonthlyIncome"].isna().sum()
    assert len(y) == 500

    X_no_age, _ = prepare_features(df, utilization_clip_upper=2.5, include_age=False)
    assert "age" not in X_no_age.columns


def test_stratified_split_proportions_and_no_leakage():
    df = generate_synthetic_credit_data(n_rows=2000, random_state=0)
    X, y = prepare_features(df)
    splits = split_data(X, y, test_size=0.2, val_size_of_remaining=0.25, random_state=0)

    assert len(splits.X_train) == 1200
    assert len(splits.X_val) == 400
    assert len(splits.X_test) == 400
    assert abs(splits.y_train.mean() - splits.y_val.mean()) < 0.01
    assert abs(splits.y_train.mean() - splits.y_test.mean()) < 0.01


def test_model_trains_and_beats_random_auc():
    df = generate_synthetic_credit_data(n_rows=4000, random_state=1)
    X, y = prepare_features(df)
    splits = split_data(X, y, random_state=1)
    model, val_auc, test_auc = train_risk_model(splits)

    assert 0.60 < val_auc < 0.99
    assert 0.60 < test_auc < 0.99
    reasons = explain_applicant_risk(model, splits.X_test.iloc[0], list(X.columns), top_n=3)
    assert len(reasons) == 3
    assert all("feature" in r and "contribution" in r for r in reasons)


def test_policy_table_and_cutoff_selection():
    pd_scores = np.array([0.02, 0.04, 0.08, 0.15, 0.30])
    y_true = np.array([0, 0, 0, 1, 1])
    cutoffs = [0.05, 0.10, 0.20]

    tab = build_policy_table(pd_scores, y_true, cutoffs, gain=1.0, loss=8.0)
    assert list(tab["approved_count"]) == [2, 3, 4]
    assert list(tab["default_count"]) == [0, 0, 1]
    # At 0.10: 3 approved, 0 defaults -> profit = 3 * 1.0 / 5 * 1000 = 600.0
    best = select_best_cutoff(tab, enforce_guardrails=False)
    assert best["cutoff"] == 0.10
    assert best["profit_per_1000"] == 600.0


def test_limit_band_and_sensitivity():
    cfg = load_config("config.json")
    bands = cfg["illustrative_limit_bands"]
    assert assign_limit_band(0.02, 0.12, bands)["tier"] == "Tier A"
    assert assign_limit_band(0.15, 0.12, bands)["tier"] == "Declined"

    df = generate_synthetic_credit_data(n_rows=2000, random_state=3)
    X, y = prepare_features(df)
    splits = split_data(X, y, random_state=3)
    model, _, _ = train_risk_model(splits)
    val_pd = model.predict_proba(splits.X_val)[:, 1]
    sens = run_loss_sensitivity(
        val_pd,
        splits.y_val,
        np.arange(0.02, 0.40, 0.02),
        gain=1.0,
        loss_scenarios=[4.0, 8.0, 12.0],
    )
    assert len(sens) == 3
    # Higher loss per default should lead to stricter (<=) optimal cut-off
    assert sens.iloc[2]["best_cutoff"] <= sens.iloc[0]["best_cutoff"]


def test_v2_tree_model_trains_and_scores():
    df = generate_synthetic_credit_data(n_rows=3000, random_state=5)
    X, y = prepare_features(df)
    splits = split_data(X, y, random_state=5)
    tree_model, val_auc, test_auc = train_tree_model(splits, random_state=5)
    assert 0.60 < val_auc < 0.99
    assert 0.60 < test_auc < 0.99
    assert tree_model.predict_proba(splits.X_test).shape == (len(splits.X_test), 2)
