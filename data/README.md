# Dataset & Underwriting Policy Knowledge Base

## 1. Loan Applicant Dataset (`credit_risk_dataset.csv`)
Follows the standard consumer credit risk schema (~10,000 applicant records) capturing borrower financials and credit history:
- `person_age`, `person_income`, `person_emp_length`, `person_home_ownership`
- `loan_intent`, `loan_grade`, `loan_amnt`, `loan_int_rate`, `loan_percent_income`
- `cb_person_default_on_file`, `cb_person_cred_hist_length`, `credit_utilization`, `debt_to_income`
- Target: `loan_status` (`0` = Non-Default, `1` = Default)

If `data/credit_risk_dataset.csv` is not present locally, `src/data_pipeline.py` generates a statistically calibrated 10,000-row dataset matching real consumer credit default distributions (~21% default rate).

## 2. Underwriting Policy Knowledge Base (`credit_policy_kb.json`)
Structured credit underwriting guidelines (DTI thresholds, interest rate risk tiers, prior default review rules, utilization limits, and collateral requirements) embedded and indexed into **FAISS** for context-aware RAG risk explanations.
