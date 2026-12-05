# Credit Policy Memo: Approval Cut-off & Risk Guardrails

> **Disclaimer:** This is a teaching simulator. It does not make real credit decisions. Scores and flags are indicators for human review, not proof.

## 1. Decision Summary
We recommend setting the initial approval cut-off at **PD ≤ `0.12`** (selected strictly on the 20% validation set, yielding `84.2%` approvals, `3.63%` approved default rate, and `₹37,20,300` expected profit per 1,000 applicants on the held-out test set), subject to two hard guardrails:
1. **Approved Default Rate Ceiling:** Approved portfolio default rate must stay at or below **6.0%** (assumption).
2. **Missing-Income Fairness Guardrail:** Approval rate for applicants with missing `MonthlyIncome` must remain at least **50%** of the overall approval rate so thin-file/unreported-income applicants are not silently shut out.

## 2. Explicit Economic Assumptions (₹50,000 Unsecured Personal Loan)
All unit economics in `config.json` are invented assumptions for this simulator:
- **Net profit per repaid loan (`GAIN`):** `₹6,000` (12% net interest + fee margin)
- **Net loss per default (`LOSS`):** `₹37,500` (75% Loss Given Default after 25% recovery)
- **Utilization cap:** `RevolvingUtilizationOfUnsecuredLines` clipped at `2.5` to prevent extreme outliers from distorting linear model weights.

## 3. Key Trade-offs & Product Decisions
- **Interpretable Logistic Regression (v1) vs. Tree Model (v2):** On the 150k-row dataset, `HistGradientBoostingClassifier` (`0.866` Test AUC, `₹41,12,250` Profit/1k) outperforms Logistic Regression (`0.803` Test AUC, `₹37,20,300` Profit/1k). We ship v1 first because every decline gets exact **top 3 risk-driving features** (`explain_applicant_risk`), and gate v2 on adding SHAP/adverse-action reason codes.
- **Validation-Only Cut-off Selection:** The optimal cut-off is chosen on the 20% validation split and evaluated **once** on the 20% test split to prevent threshold overfitting.
- **With vs. Without `age`:** In real lending, using `age` may be restricted by fair-lending regulations. We train and compare both variants and would require legal/compliance sign-off before including `age` in production.
- **Missing Income Handling:** Instead of dropping rows or silently median-imputing, we impute median income *and* add an explicit `income_missing` flag so the model and guardrails can track that segment.

## 4. Risks & Limitations
- **Reject Inference Bias:** A real lender only observes repayment outcomes for applicants it approved; training solely on historical approvals misses the counterfactual behavior of declined applicants.
- **Macro / Regime Drift:** If economic conditions worsen (e.g., 1.5x–2.0x default rates), the profit-maximizing cut-off shifts sharply lower (stricter).
- **Sensitivity to Loss Assumptions:** As shown in the 3-scenario sensitivity table (`LOSS = ₹25,000, ₹37,500, ₹50,000`), higher default costs require a stricter cut-off.

## 5. What We Would Monitor in Production
1. **Population Stability Index (PSI)** on input features (especially utilization, delinquency counts, and `income_missing` rate).
2. **Approved Default Rate** vs. the 6.0% guardrail by weekly cohort.
3. **Approval Rate by Segment** (e.g., missing-income applicants) to catch unintended exclusion.
4. **Model Calibration & AUC** on matured cohorts (90+ days past due).
