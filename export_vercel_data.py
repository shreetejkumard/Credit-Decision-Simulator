"""Export trained 150k-row scikit-learn outputs into frontend/public/sim_bundle.json.

Allows the Next.js frontend on Vercel to run all policy tables, cut-off
selections, sensitivity curves, guardrails, and applicant explanations live in
TypeScript with zero separate Python server required.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.credit_engine import (
    FEATURE_LABELS,
    load_config,
    load_credit_data,
    prepare_features,
    split_data,
    train_risk_model,
    train_tree_model,
)


def _round_list(arr: np.ndarray, decimals: int = 4) -> list[float]:
    return [round(float(x), decimals) for x in arr]


def _model_params(model, feature_names: list[str]) -> dict:
    imp, sc, lr = model[0], model[1], model[2]
    return {
        "feature_names": feature_names,
        "feature_labels": [FEATURE_LABELS.get(f, f) for f in feature_names],
        "medians": [round(float(v), 6) for v in imp.statistics_],
        "means": [round(float(v), 6) for v in sc.mean_],
        "scales": [round(float(v), 6) for v in sc.scale_],
        "coefs": [round(float(v), 6) for v in lr.coef_[0]],
    }


def main() -> None:
    cfg = load_config("config.json")
    df, source = load_credit_data(cfg)

    # With age (v1 + v2)
    X_with, y_with = prepare_features(
        df,
        utilization_clip_upper=cfg["preprocessing"]["utilization_clip_upper"],
        include_age=True,
    )
    sp_with = split_data(
        X_with,
        y_with,
        test_size=cfg["preprocessing"]["test_size"],
        val_size_of_remaining=cfg["preprocessing"]["val_size_of_remaining"],
        random_state=cfg["data"]["random_state"],
    )
    v1_with, v1_val_auc, v1_test_auc = train_risk_model(sp_with)
    v2_with, v2_val_auc, v2_test_auc = train_tree_model(
        sp_with, random_state=cfg["data"]["random_state"]
    )

    # Without age (v1)
    X_no, y_no = prepare_features(
        df,
        utilization_clip_upper=cfg["preprocessing"]["utilization_clip_upper"],
        include_age=False,
    )
    sp_no = split_data(
        X_no,
        y_no,
        test_size=cfg["preprocessing"]["test_size"],
        val_size_of_remaining=cfg["preprocessing"]["val_size_of_remaining"],
        random_state=cfg["data"]["random_state"],
    )
    v1_no, v1_no_val_auc, v1_no_test_auc = train_risk_model(sp_no)

    # Compact test feature matrix (using X_with columns; drop age index on frontend when !include_age)
    test_rows: list[list[float | None]] = []
    for row in sp_with.X_test.itertuples(index=False, name=None):
        test_rows.append([None if pd.isna(v) else round(float(v), 4) for v in row])

    bundle = {
        "scenario": cfg.get("product_scenario", {}),
        "illustrative_limit_bands": cfg.get("illustrative_limit_bands", []),
        "data": {
            "source": source,
            "total_rows": int(len(df)),
            "test_rows": int(len(sp_with.X_test)),
            "default_rate": round(float(df["SeriousDlqin2yrs"].mean()), 6),
            "missing_income_rate": round(float(df["MonthlyIncome"].isna().mean()), 6),
        },
        "defaults": {
            "gain": float(cfg["economics_assumptions"]["gain_per_good_customer"]),
            "loss": float(cfg["economics_assumptions"]["loss_per_default"]),
            "sensitivity_loss_scenarios": [
                float(x) for x in cfg["economics_assumptions"]["sensitivity_loss_scenarios"]
            ],
            "cutoff_min": float(cfg["policy"]["cutoff_min"]),
            "cutoff_max": float(cfg["policy"]["cutoff_max"]),
            "cutoff_step": float(cfg["policy"]["cutoff_step"]),
            "max_default_guardrail": float(cfg["policy"]["max_approved_default_rate_guardrail"]),
            "min_missing_income_ratio": float(cfg["policy"]["min_missing_income_approval_ratio"]),
        },
        "models": {
            "v1_val_auc": round(v1_val_auc, 4),
            "v1_test_auc": round(v1_test_auc, 4),
            "v1_no_age_val_auc": round(v1_no_val_auc, 4),
            "v1_no_age_test_auc": round(v1_no_test_auc, 4),
            "v2_val_auc": round(v2_val_auc, 4),
            "v2_test_auc": round(v2_test_auc, 4),
        },
        "val": {
            "y": [int(v) for v in sp_with.y_val.values],
            "inc_miss": [int(v) for v in sp_with.X_val["income_missing"].values],
            "v1_pd_with_age": _round_list(v1_with.predict_proba(sp_with.X_val)[:, 1]),
            "v1_pd_no_age": _round_list(v1_no.predict_proba(sp_no.X_val)[:, 1]),
            "v2_pd": _round_list(v2_with.predict_proba(sp_with.X_val)[:, 1]),
        },
        "test": {
            "y": [int(v) for v in sp_with.y_test.values],
            "inc_miss": [int(v) for v in sp_with.X_test["income_missing"].values],
            "v1_pd_with_age": _round_list(v1_with.predict_proba(sp_with.X_test)[:, 1]),
            "v1_pd_no_age": _round_list(v1_no.predict_proba(sp_no.X_test)[:, 1]),
            "v2_pd": _round_list(v2_with.predict_proba(sp_with.X_test)[:, 1]),
            "rows": test_rows,
        },
        "explain_with_age": _model_params(v1_with, list(X_with.columns)),
        "explain_no_age": _model_params(v1_no, list(X_no.columns)),
    }

    out_path = Path("frontend/public/sim_bundle.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(bundle, f, separators=(",", ":"))

    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Exported {out_path} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
