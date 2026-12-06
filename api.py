"""FastAPI backend for the Credit Decision Simulator React/Next.js frontend."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from src.credit_engine import (
    FEATURE_LABELS,
    assign_limit_band,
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

app = FastAPI(title="Credit Decision Simulator API", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@lru_cache(maxsize=1)
def get_raw_data() -> tuple[dict[str, Any], pd.DataFrame, str]:
    cfg = load_config("config.json")
    df, source = load_credit_data(cfg)
    return cfg, df, source


@lru_cache(maxsize=2)
def get_bundle(include_age: bool, train_v2: bool = True) -> dict[str, Any]:
    cfg, df, source = get_raw_data()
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
    val_pd = model.predict_proba(splits.X_val)[:, 1]
    test_pd = model.predict_proba(splits.X_test)[:, 1]

    if train_v2:
        tree_model, tree_val_auc, tree_test_auc = train_tree_model(
            splits, random_state=cfg["data"]["random_state"]
        )
        tree_val_pd = tree_model.predict_proba(splits.X_val)[:, 1]
        tree_test_pd = tree_model.predict_proba(splits.X_test)[:, 1]
    else:
        tree_val_auc, tree_test_auc = 0.0, 0.0
        tree_val_pd, tree_test_pd = val_pd, test_pd

    return {
        "cfg": cfg,
        "source": source,
        "total_rows": int(len(df)),
        "default_rate": float(df["SeriousDlqin2yrs"].mean()),
        "missing_income_rate": float(df["MonthlyIncome"].isna().mean()),
        "feature_names": list(X.columns),
        "splits": splits,
        "model": model,
        "val_auc": val_auc,
        "test_auc": test_auc,
        "val_pd": val_pd,
        "test_pd": test_pd,
        "tree_val_auc": tree_val_auc,
        "tree_test_auc": tree_test_auc,
        "tree_val_pd": tree_val_pd,
        "tree_test_pd": tree_test_pd,
    }


class SimulateRequest(BaseModel):
    include_age: bool = True
    gain: float | None = None
    loss: float | None = None
    stress_mult: float = 1.0
    max_default_guardrail: float | None = None
    min_missing_income_ratio: float | None = None
    enforce_guardrails: bool = True
    selected_cutoff: float | None = None


class ApplicantRequest(BaseModel):
    index: int = 0
    include_age: bool = True
    cutoff: float = 0.12


@app.on_event("startup")
def warm_models() -> None:
    get_bundle(True, train_v2=True)
    get_bundle(False, train_v2=False)


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/simulate")
def simulate(req: SimulateRequest) -> dict[str, Any]:
    bundle = get_bundle(req.include_age, train_v2=True)
    other_bundle = get_bundle(not req.include_age, train_v2=False)
    cfg = bundle["cfg"]
    splits = bundle["splits"]

    gain = req.gain if req.gain is not None else float(cfg["economics_assumptions"]["gain_per_good_customer"])
    base_loss = req.loss if req.loss is not None else float(cfg["economics_assumptions"]["loss_per_default"])
    effective_loss = base_loss * req.stress_mult

    max_def = (
        req.max_default_guardrail
        if req.max_default_guardrail is not None
        else float(cfg["policy"]["max_approved_default_rate_guardrail"])
    )
    min_miss = (
        req.min_missing_income_ratio
        if req.min_missing_income_ratio is not None
        else float(cfg["policy"]["min_missing_income_approval_ratio"])
    )

    cutoffs = np.arange(
        cfg["policy"]["cutoff_min"],
        cfg["policy"]["cutoff_max"] + 1e-9,
        cfg["policy"]["cutoff_step"],
    )

    val_table = build_policy_table(
        bundle["val_pd"],
        splits.y_val,
        cutoffs,
        gain=gain,
        loss=effective_loss,
        income_missing_mask=splits.X_val["income_missing"],
        max_default_guardrail=max_def,
        min_missing_income_ratio=min_miss,
    )
    best_val = select_best_cutoff(val_table, enforce_guardrails=req.enforce_guardrails)
    recommended_cutoff = float(best_val["cutoff"])
    active_cutoff = req.selected_cutoff if req.selected_cutoff is not None else recommended_cutoff

    val_at_active = val_table.iloc[
        (val_table["cutoff"] - active_cutoff).abs().argsort()[:1]
    ].iloc[0].to_dict()

    test_at_active = build_policy_table(
        bundle["test_pd"],
        splits.y_test,
        [active_cutoff],
        gain=gain,
        loss=effective_loss,
        income_missing_mask=splits.X_test["income_missing"],
        max_default_guardrail=max_def,
        min_missing_income_ratio=min_miss,
    ).iloc[0].to_dict()

    # v2 tree comparison
    tree_val_table = build_policy_table(
        bundle["tree_val_pd"],
        splits.y_val,
        cutoffs,
        gain=gain,
        loss=effective_loss,
        income_missing_mask=splits.X_val["income_missing"],
        max_default_guardrail=max_def,
        min_missing_income_ratio=min_miss,
    )
    tree_best_val = select_best_cutoff(tree_val_table, enforce_guardrails=req.enforce_guardrails)
    tree_test_best = build_policy_table(
        bundle["tree_test_pd"],
        splits.y_test,
        [float(tree_best_val["cutoff"])],
        gain=gain,
        loss=effective_loss,
        income_missing_mask=splits.X_test["income_missing"],
    ).iloc[0].to_dict()

    lr_test_best = build_policy_table(
        bundle["test_pd"],
        splits.y_test,
        [recommended_cutoff],
        gain=gain,
        loss=effective_loss,
        income_missing_mask=splits.X_test["income_missing"],
    ).iloc[0].to_dict()

    sensitivity = run_loss_sensitivity(
        bundle["val_pd"],
        splits.y_val,
        cutoffs,
        gain=gain,
        loss_scenarios=cfg["economics_assumptions"]["sensitivity_loss_scenarios"],
        income_missing_mask=splits.X_val["income_missing"],
    )

    with_age_b = bundle if req.include_age else other_bundle
    no_age_b = other_bundle if req.include_age else bundle

    return {
        "scenario": cfg.get("product_scenario", {}),
        "illustrative_limit_bands": cfg.get("illustrative_limit_bands", []),
        "data": {
            "source": bundle["source"],
            "total_rows": bundle["total_rows"],
            "test_rows": int(len(splits.X_test)),
            "default_rate": bundle["default_rate"],
            "missing_income_rate": bundle["missing_income_rate"],
        },
        "defaults": {
            "gain": gain,
            "loss": base_loss,
            "effective_loss": effective_loss,
            "cutoff_min": float(cfg["policy"]["cutoff_min"]),
            "cutoff_max": float(cfg["policy"]["cutoff_max"]),
            "cutoff_step": float(cfg["policy"]["cutoff_step"]),
            "max_default_guardrail": max_def,
            "min_missing_income_ratio": min_miss,
        },
        "models": {
            "v1_val_auc": round(bundle["val_auc"], 4),
            "v1_test_auc": round(bundle["test_auc"], 4),
            "v2_val_auc": round(bundle["tree_val_auc"], 4),
            "v2_test_auc": round(bundle["tree_test_auc"], 4),
        },
        "recommended_cutoff": recommended_cutoff,
        "active_cutoff": round(float(active_cutoff), 3),
        "val_at_active": val_at_active,
        "test_at_active": test_at_active,
        "policy_table": val_table.to_dict(orient="records"),
        "sensitivity": sensitivity.to_dict(orient="records"),
        "v1_vs_v2": [
            {
                "model": "v1 Logistic Regression",
                "val_auc": round(bundle["val_auc"], 4),
                "test_auc": round(bundle["test_auc"], 4),
                "val_cutoff": recommended_cutoff,
                "test_approval_rate": float(lr_test_best["approval_rate"]),
                "test_default_rate": float(lr_test_best["bad_rate_approved"]),
                "test_profit_per_1000": float(lr_test_best["profit_per_1000"]),
                "explainability": "Direct feature weights (Top 3 reasons)",
            },
            {
                "model": "v2 HistGradientBoosting",
                "val_auc": round(bundle["tree_val_auc"], 4),
                "test_auc": round(bundle["tree_test_auc"], 4),
                "val_cutoff": float(tree_best_val["cutoff"]),
                "test_approval_rate": float(tree_test_best["approval_rate"]),
                "test_default_rate": float(tree_test_best["bad_rate_approved"]),
                "test_profit_per_1000": float(tree_test_best["profit_per_1000"]),
                "explainability": "Requires SHAP / post-hoc explanations",
            },
        ],
        "age_comparison": [
            {
                "variant": "With 'age'",
                "val_auc": round(with_age_b["val_auc"], 4),
                "test_auc": round(with_age_b["test_auc"], 4),
            },
            {
                "variant": "Without 'age'",
                "val_auc": round(no_age_b["val_auc"], 4),
                "test_auc": round(no_age_b["test_auc"], 4),
            },
        ],
    }


@app.post("/api/applicant")
def get_applicant(req: ApplicantRequest) -> dict[str, Any]:
    bundle = get_bundle(req.include_age)
    splits = bundle["splits"]
    cfg = bundle["cfg"]
    n_test = len(splits.X_test)
    if req.index < 0 or req.index >= n_test:
        raise HTTPException(status_code=400, detail=f"Index must be between 0 and {n_test - 1}")

    row = splits.X_test.iloc[req.index]
    actual = int(splits.y_test.iloc[req.index])
    pred_pd = float(bundle["test_pd"][req.index])
    band = assign_limit_band(pred_pd, req.cutoff, cfg["illustrative_limit_bands"])
    reasons = explain_applicant_risk(
        bundle["model"], row, bundle["feature_names"], top_n=3
    )

    features = [
        {
            "key": col,
            "label": FEATURE_LABELS.get(col, col),
            "value": None if pd.isna(row[col]) else round(float(row[col]), 4),
        }
        for col in bundle["feature_names"]
    ]

    return {
        "index": req.index,
        "total_test": n_test,
        "predicted_pd": round(pred_pd, 5),
        "actual_default": actual,
        "decision": band["decision"],
        "tier": band["tier"],
        "starting_limit": band["starting_limit"],
        "limit_note": band["note"],
        "top_reasons": reasons,
        "features": features,
    }


@app.get("/api/applicant/preset/{kind}")
def get_preset_applicant(
    kind: str, include_age: bool = True, cutoff: float = 0.12, after: int = -1
) -> dict[str, Any]:
    bundle = get_bundle(include_age)
    pds = bundle["test_pd"]
    y_test = bundle["splits"].y_test.values

    if kind == "approved":
        idxs = np.where((pds <= cutoff) & (y_test == 0))[0]
    elif kind == "declined":
        idxs = np.where((pds > cutoff) & (y_test == 1))[0]
    elif kind == "borderline":
        idxs = np.where(np.abs(pds - cutoff) < 0.015)[0]
    elif kind == "false_negative":
        idxs = np.where((pds <= cutoff) & (y_test == 1))[0]
    elif kind == "false_positive":
        idxs = np.where((pds > cutoff) & (y_test == 0))[0]
    else:
        raise HTTPException(status_code=400, detail="Unknown preset kind")

    if len(idxs) == 0:
        chosen = 0
    else:
        later = idxs[idxs > after]
        chosen = int(later[0]) if len(later) > 0 else int(idxs[0])
    return get_applicant(ApplicantRequest(index=chosen, include_age=include_age, cutoff=cutoff))
