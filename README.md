# Credit Decision Simulator

> **Disclaimer:** This is a teaching simulator. It does not make real credit decisions. Scores and flags are indicators for human review, not proof.

## Problem
Where should the approval cut-off sit for an illustrative **₹50,000 unsecured personal loan** to balance customer growth against default losses, and how do we explain a decline clearly?

## User & User Stories
- **Credit Risk Lead:** As a risk lead, I want to see approvals, defaults, and profit at every cut-off so I can choose a defensible policy.
- **Growth Lead:** As a growth lead, I want to see how many more customers we approve if we loosen the cut-off, and what it costs.
- **Loan Applicant:** As an applicant, I want the top three reasons for a decision so I know what to improve.

## What It Does
- Scores loan applicants with an interpretable Logistic Regression model (`v1`) and benchmarks it against a `HistGradientBoostingClassifier` (`v2`) on a stratified 60/20/20 train/validation/test split.
- Lets PMs walk through a 3-step scenario setup, move the PD approval cut-off, and tune **₹50,000 personal loan** unit economics and recession stress assumptions in `config.json` or the UI.
- Explains every individual decision with the **top 3 risk-driving features** and an **illustrative** starting credit limit band.

## Data (Step 1: Load and Look)
- **Dataset:** *Give Me Some Credit* (`data/cs-training.csv`): **150,000** borrowers, 11 columns, target `SeriousDlqin2yrs` (**6.68%** positive / 10,026 defaults).
- **Missing & Extreme Values (Before Cleaning):**
  - `MonthlyIncome`: **19.82%** missing (29,731 rows)
  - `NumberOfDependents`: **2.62%** missing (3,924 rows)
  - `RevolvingUtilizationOfUnsecuredLines`: 99th pct `1.09`, max `50,708.00` (clipped at `2.5`)
  - `DebtRatio`: 99th pct `4,979.04`, max `329,664.00`
  - `age`: min `0`, max `109`
- **Fallback:** If `data/cs-training.csv` is absent, `src/credit_engine.py` generates a 15,000-row synthetic stand-in dataset with the same schema.

## Assumptions (Stored in `config.json`)
All economic, threshold, and limit numbers are explicit, invented assumptions for an illustrative **₹50,000 unsecured personal loan**:
- `gain_per_good_customer`: `₹6,000` (12% net interest + fee margin on a repaid loan)
- `loss_per_default`: `₹37,500` (75% Loss Given Default after 25% recovery; sensitivity tested at `₹25,000`, `₹37,500`, `₹50,000`)
- `utilization_clip_upper`: `2.5`
- `max_approved_default_rate_guardrail`: `0.06` (6.0% ceiling on approved default rate)
- `min_missing_income_approval_ratio`: `0.50` (missing-income approval rate ≥ 50% of overall approval rate)

### Example Starting Limit Bands (Sample Policy)
| Tier | Predicted PD Band | Starting Limit | Note |
| :--- | :---: | :---: | :--- |
| Tier A | PD ≤ 3% | ₹1,00,000 | Low risk tier |
| Tier B | PD ≤ 6% | ₹50,000 | Moderate risk tier |
| Tier C | PD ≤ 10% | ₹20,000 | Borderline risk tier |
| Declined | PD > Cut-off | ₹0 | Decline / Manual Review |

## Metrics & Guardrails
- **North Star:** Expected profit per 1,000 applicants at the chosen cut-off (`₹37,20,300` on Test at cut-off `0.12` under stated assumptions).
- **Inputs:** Approval rate (`84.2%`), default rate among approved applicants (`3.63%`), model quality (Test ROC-AUC `0.803`).
- **Guardrails:** Approved default rate ≤ `6.0%`, and missing-income applicant approval rate ≥ `50%` of overall approval rate.

## Results (150,000-Row Dataset)

### Model Discrimination & v1 vs. v2 Benchmark
| Model Variant | Validation AUC | Test AUC | Test Profit / 1,000 |
| :--- | :---: | :---: | :---: |
| v1 Logistic Regression (with `age`) | 0.802 | 0.803 | ₹37,20,300 |
| v1 Logistic Regression (without `age`) | 0.800 | 0.798 | N/A |
| v2 HistGradientBoosting (with `age`) | 0.868 | 0.866 | ₹41,12,250 |

### Policy Performance (v1 Logistic Regression @ Cut-off `0.12`, chosen on Validation)
| Split | Approval Rate | Approved Default Rate | Profit / 1,000 Applicants |
| :--- | :---: | :---: | :---: |
| Validation | 84.7% | 3.66% | ₹37,33,450 |
| Test (reported once) | 84.2% | 3.63% | ₹37,20,300 |

### Loss Assumption Sensitivity (Validation)
| Loss per Default | Optimal Cut-off | Approval Rate | Approved Default Rate | Profit / 1,000 |
| :---: | :---: | :---: | :---: | :---: |
| ₹25,000 | 0.18 | 92.74% | 4.64% | ₹42,30,167 |
| ₹37,500 | 0.12 | 84.72% | 3.66% | ₹37,33,450 |
| ₹50,000 | 0.10 | 80.85% | 3.30% | ₹33,57,467 |

## Where It Fails (3 Test-Set Examples)
1. **Low-risk False Negative (Approved at `PD=0.003`, Defaulted):** High utilization (`0.92`) with zero 90-day late history (`Late90=0`) and income present, yet still defaulted. Linear scoring can miss sudden liquidity stress.
2. **Borderline False Negative (Approved at `PD=0.056`, Defaulted):** Moderate utilization (`0.57`) with one 30-59 day delinquency (`Late30=1`) and low debt ratio (`0.22`), yet still defaulted.
3. **High-risk False Positive (Declined at `PD=0.996`, Repaid):** Flagged for `[90+ Days Late Count, Credit Card Utilization, Applicant Age]`, yet repaid on time. Scores are indicators for human review, not certainty.

## Decisions & Trade-offs
1. **v1 Logistic Regression vs. v2 Tree Model:** On the 150k dataset, v2 `HistGradientBoosting` beats v1 Logistic Regression on Test AUC (`0.866` vs `0.803`) and Test Profit/1k (`₹41,12,250` vs `₹37,20,300`). We ship v1 first because every decline gets direct top-3 feature explanations, and gate v2 on adding SHAP/adverse-action reason codes.
2. **Validation-Only Cut-off Selection:** Chose the `0.12` cut-off on Validation and reported once on Test to avoid overfitting policy thresholds.
3. **Handling Missing Income & `age`:** Preserved `income_missing` as an explicit feature + guardrail rather than dropping rows; benchmarked `age` removal (`0.803` → `0.798` Test AUC) and noted fair-lending compliance review before production use.
- See [POLICY_MEMO.md](POLICY_MEMO.md) for the full 1-page policy memo, risks (including **reject inference**), and monitoring plan.

## Risks & Roadmap
- **Risks:** Unfair model (`age` sensitivity), macro regime drift, unexplainable declines, and **reject inference** (a real lender only observes repayment outcomes for approved applicants).
- **Roadmap:**
  - **v1:** Interpretable Logistic Regression, PD cut-off slider, policy table/charts, top-3 reasons, illustrative limit bands.
  - **v2:** Benchmark readable scorecard against a gradient-boosted tree model (`HistGradientBoostingClassifier`).
  - **v3:** Monitoring alerts when applicant feature mix shifts (PSI drift).

## Not In Scope
- Real lending, real customer PII, automated final credit decisions, and reject-inference modeling.

## Run It (Under 10 Minutes)
### 1. First-time setup (if cloning fresh)
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
cd frontend
npm install
cd ..
```
*(Note: Works out-of-the-box on synthetic data; optionally place Kaggle's `cs-training.csv` at `data/cs-training.csv`.)*

### 2. Verify & launch
```powershell
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe evaluate.py
.\.venv\Scripts\python.exe export_vercel_data.py
.\start.bat
```
Then open `http://localhost:3000` for the all-in-one Next.js/React dashboard (or `.\.venv\Scripts\python.exe -m streamlit run app.py` for the Streamlit version).
