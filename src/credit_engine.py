"""Core Credit Decision Simulator engine.

Implements data loading/synthetic stand-in generation, leakage-free
preprocessing, stratified 60/20/20 splitting, interpretable logistic
regression risk scoring, validation-only cut-off selection, guardrails,
applicant-level risk explanations, illustrative credit limit bands, and
sensitivity/stress testing.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

TARGET_COL = "SeriousDlqin2yrs"

FEATURE_LABELS: dict[str, str] = {
    "RevolvingUtilizationOfUnsecuredLines": "Credit Card Utilization",
    "age": "Applicant Age",
    "NumberOfTime30-59DaysPastDueNotWorse": "30-59 Days Past Due Count",
    "DebtRatio": "Debt-to-Income Ratio",
    "MonthlyIncome": "Monthly Income",
    "NumberOfOpenCreditLinesAndLoans": "Open Credit Lines & Loans",
    "NumberOfTimes90DaysLate": "90+ Days Late Count",
    "NumberRealEstateLoansOrLines": "Real Estate Loans / Lines",
    "NumberOfTime60-89DaysPastDueNotWorse": "60-89 Days Past Due Count",
    "NumberOfDependents": "Number of Dependents",
    "income_missing": "Missing Monthly Income Flag",
}


def load_config(config_path: str | Path = "config.json") -> dict[str, Any]:
    """Load simulator rules and assumptions from JSON config."""
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)


def generate_synthetic_credit_data(
    n_rows: int = 15000,
    random_state: int = 0,
) -> pd.DataFrame:
    """Generate stand-in data matching the Give Me Some Credit 11-column schema.

    Produces ~6.7% positive SeriousDlqin2yrs, extreme utilization outliers,
    and ~20% missing MonthlyIncome so the pipeline can be tested end-to-end
    without requiring the Kaggle CSV.
    """
    rng = np.random.default_rng(random_state)

    age = np.clip(rng.normal(52, 14, n_rows).round().astype(int), 21, 95)
    utilization = np.exp(rng.normal(-1.4, 1.1, n_rows))
    # Inject ~2% extreme utilization outliers (> 2.5)
    outlier_mask = rng.random(n_rows) < 0.02
    utilization[outlier_mask] = rng.uniform(3.0, 50.0, int(outlier_mask.sum()))

    late_30_59 = rng.choice([0, 1, 2, 3], n_rows, p=[0.84, 0.10, 0.04, 0.02])
    late_60_89 = rng.choice([0, 1, 2], n_rows, p=[0.93, 0.05, 0.02])
    late_90 = rng.choice([0, 1, 2, 3], n_rows, p=[0.92, 0.05, 0.02, 0.01])

    monthly_income = np.exp(rng.normal(8.6, 0.6, n_rows)).round(0)
    income_missing_mask = rng.random(n_rows) < 0.20
    monthly_income[income_missing_mask] = np.nan

    debt_ratio = np.clip(rng.gamma(2.0, 0.25, n_rows), 0.0, 10.0)
    open_lines = np.clip(rng.poisson(8.0, n_rows), 0, 35)
    real_estate = np.clip(rng.poisson(1.0, n_rows), 0, 10)
    dependents = rng.choice([0, 1, 2, 3, 4], n_rows, p=[0.55, 0.18, 0.15, 0.08, 0.04]).astype(float)
    dependents[rng.random(n_rows) < 0.025] = np.nan

    # Latent log-odds calibrated to ~6.7% default rate
    util_capped = np.clip(utilization, 0.0, 2.5)
    income_filled = np.where(np.isnan(monthly_income), 5400.0, monthly_income)
    logit = (
        -3.25
        + 0.85 * util_capped
        + 0.55 * late_30_59
        + 0.70 * late_60_89
        + 0.95 * late_90
        + 0.35 * np.clip(debt_ratio, 0, 3)
        - 0.012 * (age - 45)
        - 0.25 * np.log1p(income_filled / 5000.0)
        + 0.20 * income_missing_mask.astype(float)
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    target = (rng.random(n_rows) < prob).astype(int)

    return pd.DataFrame(
        {
            TARGET_COL: target,
            "RevolvingUtilizationOfUnsecuredLines": utilization,
            "age": age,
            "NumberOfTime30-59DaysPastDueNotWorse": late_30_59,
            "DebtRatio": debt_ratio,
            "MonthlyIncome": monthly_income,
            "NumberOfOpenCreditLinesAndLoans": open_lines,
            "NumberOfTimes90DaysLate": late_90,
            "NumberRealEstateLoansOrLines": real_estate,
            "NumberOfTime60-89DaysPastDueNotWorse": late_60_89,
            "NumberOfDependents": dependents,
        }
    )


def load_credit_data(config: dict[str, Any]) -> tuple[pd.DataFrame, str]:
    """Load Kaggle cs-training.csv if available, else generate synthetic stand-in data."""
    csv_path = Path(config["data"]["csv_path"])
    if csv_path.exists():
        df = pd.read_csv(csv_path, index_col=0)
        return df, f"Kaggle CSV ({csv_path})"
    df = generate_synthetic_credit_data(
        n_rows=int(config["data"]["synthetic_rows"]),
        random_state=int(config["data"]["random_state"]),
    )
    return df, "Synthetic stand-in data (Give Me Some Credit schema)"


def prepare_features(
    df: pd.DataFrame,
    utilization_clip_upper: float = 2.5,
    include_age: bool = True,
) -> tuple[pd.DataFrame, pd.Series]:
    """Clean features, preserve missing-income flag, and optionally drop age."""
    y = df[TARGET_COL].astype(int).copy()
    X = df.drop(columns=[TARGET_COL]).copy()
    X["RevolvingUtilizationOfUnsecuredLines"] = X[
        "RevolvingUtilizationOfUnsecuredLines"
    ].clip(upper=utilization_clip_upper)
    X["income_missing"] = X["MonthlyIncome"].isna().astype(int)
    if not include_age and "age" in X.columns:
        X = X.drop(columns=["age"])
    return X, y


@dataclass
class SplitData:
    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_val: pd.Series
    y_test: pd.Series


def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    val_size_of_remaining: float = 0.25,
    random_state: int = 0,
) -> SplitData:
    """Stratified 60/20/20 train/validation/test split."""
    X_tmp, X_test, y_tmp, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_tmp,
        y_tmp,
        test_size=val_size_of_remaining,
        stratify=y_tmp,
        random_state=random_state,
    )
    return SplitData(X_tr, X_val, X_test, y_tr, y_val, y_test)


def train_risk_model(splits: SplitData) -> tuple[Pipeline, float, float]:
    """Fit an interpretable logistic regression pipeline and return (model, val_auc, test_auc)."""
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(max_iter=1000),
    )
    model.fit(splits.X_train, splits.y_train)
    val_pd = model.predict_proba(splits.X_val)[:, 1]
    test_pd = model.predict_proba(splits.X_test)[:, 1]
    val_auc = float(roc_auc_score(splits.y_val, val_pd))
    test_auc = float(roc_auc_score(splits.y_test, test_pd))
    return model, val_auc, test_auc


def train_tree_model(
    splits: SplitData, random_state: int = 0
) -> tuple[HistGradientBoostingClassifier, float, float]:
    """Fit a v2 gradient-boosted tree model and return (model, val_auc, test_auc)."""
    model = HistGradientBoostingClassifier(
        max_depth=4,
        learning_rate=0.05,
        max_iter=200,
        random_state=random_state,
    )
    model.fit(splits.X_train, splits.y_train)
    val_pd = model.predict_proba(splits.X_val)[:, 1]
    test_pd = model.predict_proba(splits.X_test)[:, 1]
    val_auc = float(roc_auc_score(splits.y_val, val_pd))
    test_auc = float(roc_auc_score(splits.y_test, test_pd))
    return model, val_auc, test_auc


def build_policy_table(
    pd_scores: np.ndarray,
    y_true: np.ndarray | pd.Series,
    cutoffs: np.ndarray | list[float],
    gain: float,
    loss: float,
    income_missing_mask: np.ndarray | pd.Series | None = None,
    max_default_guardrail: float | None = None,
    min_missing_income_ratio: float | None = None,
) -> pd.DataFrame:
    """Evaluate approval rate, default rate, profit/1k, and guardrails at each PD cut-off."""
    y_arr = np.asarray(y_true, dtype=int)
    pd_arr = np.asarray(pd_scores, dtype=float)
    n_total = len(y_arr)

    miss_arr = (
        np.asarray(income_missing_mask, dtype=bool)
        if income_missing_mask is not None
        else None
    )

    rows = []
    for c in cutoffs:
        ok = pd_arr <= c
        n_ok = int(ok.sum())
        bad = int(y_arr[ok].sum()) if n_ok > 0 else 0
        approval_rate = n_ok / n_total if n_total else 0.0
        bad_rate_approved = bad / max(n_ok, 1)
        profit_per_1000 = 1000.0 * ((n_ok - bad) * gain - bad * loss) / n_total

        if miss_arr is not None and miss_arr.sum() > 0:
            miss_approval_rate = float(ok[miss_arr].mean())
        else:
            miss_approval_rate = approval_rate

        passes_default = (
            True
            if max_default_guardrail is None
            else (n_ok > 0 and bad_rate_approved <= max_default_guardrail)
        )
        passes_missing_income = (
            True
            if min_missing_income_ratio is None or approval_rate == 0
            else (miss_approval_rate >= approval_rate * min_missing_income_ratio)
        )

        rows.append(
            {
                "cutoff": round(float(c), 3),
                "approved_count": n_ok,
                "default_count": bad,
                "approval_rate": round(approval_rate, 4),
                "bad_rate_approved": round(bad_rate_approved, 4),
                "profit_per_1000": round(profit_per_1000, 2),
                "missing_income_approval_rate": round(miss_approval_rate, 4),
                "passes_guardrails": bool(passes_default and passes_missing_income),
            }
        )
    return pd.DataFrame(rows)


def select_best_cutoff(
    val_policy_table: pd.DataFrame,
    enforce_guardrails: bool = True,
) -> pd.Series:
    """Pick the highest-profit cut-off on validation data, optionally enforcing guardrails."""
    candidates = val_policy_table
    if enforce_guardrails and "passes_guardrails" in val_policy_table.columns:
        valid = val_policy_table[val_policy_table["passes_guardrails"]]
        if not valid.empty:
            candidates = valid
    best_idx = candidates["profit_per_1000"].idxmax()
    return candidates.loc[best_idx]


def explain_applicant_risk(
    model: Pipeline,
    row: pd.Series,
    feature_names: list[str],
    top_n: int = 3,
) -> list[dict[str, Any]]:
    """Return top N factors pushing an applicant's predicted default risk up."""
    imp, sc, lr = model[0], model[1], model[2]
    row_df = row[feature_names].to_frame().T
    x_scaled = sc.transform(imp.transform(row_df))[0]
    contributions = pd.Series(x_scaled * lr.coef_[0], index=feature_names)
    top_factors = contributions.sort_values(ascending=False).head(top_n)
    return [
        {
            "feature": feat,
            "label": FEATURE_LABELS.get(feat, feat),
            "contribution": round(float(val), 4),
            "raw_value": None if pd.isna(row[feat]) else float(row[feat]),
        }
        for feat, val in top_factors.items()
    ]


def assign_limit_band(
    pd_score: float,
    cutoff: float,
    limit_bands: list[dict[str, Any]],
) -> dict[str, Any]:
    """Map an applicant's PD score to an illustrative credit limit band."""
    if pd_score > cutoff:
        return {
            "decision": "Decline / Manual Review",
            "tier": "Declined",
            "starting_limit": 0,
            "note": "Predicted PD exceeds policy cut-off.",
        }
    for band in sorted(limit_bands, key=lambda b: b["max_pd"]):
        if pd_score <= band["max_pd"]:
            return {
                "decision": "Approve",
                "tier": band["tier"],
                "starting_limit": band["starting_limit"],
                "note": band.get("note", "Sample policy tier"),
            }
    return {
        "decision": "Approve",
        "tier": "Standard",
        "starting_limit": 1000,
        "note": "Approved near cut-off; minimum illustrative limit.",
    }


def run_loss_sensitivity(
    val_pd: np.ndarray,
    y_val: pd.Series,
    cutoffs: np.ndarray,
    gain: float,
    loss_scenarios: list[float],
    income_missing_mask: pd.Series | None = None,
) -> pd.DataFrame:
    """Show how the optimal validation cut-off shifts across loss-per-default assumptions."""
    records = []
    for loss in loss_scenarios:
        tab = build_policy_table(
            val_pd,
            y_val,
            cutoffs,
            gain=gain,
            loss=loss,
            income_missing_mask=income_missing_mask,
        )
        best = select_best_cutoff(tab, enforce_guardrails=False)
        records.append(
            {
                "loss_per_default": loss,
                "best_cutoff": float(best["cutoff"]),
                "approval_rate": float(best["approval_rate"]),
                "bad_rate_approved": float(best["bad_rate_approved"]),
                "profit_per_1000": float(best["profit_per_1000"]),
            }
        )
    return pd.DataFrame(records)


def run_recession_stress_test(
    val_pd: np.ndarray,
    y_val: pd.Series,
    cutoffs: np.ndarray,
    gain: float,
    loss: float,
    default_multiplier: float = 1.5,
) -> pd.DataFrame:
    """Simulate a macro downturn by scaling effective default losses by default_multiplier."""
    effective_loss = loss * default_multiplier
    return build_policy_table(
        val_pd,
        y_val,
        cutoffs,
        gain=gain,
        loss=effective_loss,
    )
