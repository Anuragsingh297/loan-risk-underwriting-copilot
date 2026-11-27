# AI Underwriting Copilot — Credit Risk Assessment Memo

## 1. Risk Decision Summary
- **Predicted Probability of Default (PD):** `92.64%`
- **Assigned Risk Tier:** **HIGH RISK**
- **Requested Loan:** `$14,550.69` (`HOMEIMPROVEMENT`, Grade `F`, APR `20.19%`)
- **Borrower Snapshot:** Annual Income `$25,483` | DTI `39.9%` | Utilization `44.5%` | Prior Default `N`

## 2. Top SHAP Risk Drivers
- `interest_to_income_ratio` (SHAP impact: `+2.1213`)
- `loan_int_rate` (SHAP impact: `+0.2536`)
- `grade_ordinal` (SHAP impact: `+0.1568`)
- `loan_percent_income` (SHAP impact: `+0.0618`)

## 3. Retrieved Underwriting Policies (FAISS Top-3)
- [POL-LTI-02] Loan-to-Income Affordability Threshold: When requested loan principal exceeds 30% of gross annual income (loan_percent_income > 0.30), default probability increases sharply. Underwriters should evaluate tenor extension, principal reduction, or income verification via recent tax transcripts.
- [POL-DEC-07] Risk Probability Action Tiers: Model default probabilities are mapped to three operational tiers: Low Risk (<20% PD) eligible for instant approval; Moderate Risk (20%-45% PD) routed to manual underwriter review with conditional terms; High Risk (>45% PD) recommended for decline or collateralized counter-offer.
- [POL-DTI-01] High Debt-to-Income (DTI) Exposure Guidelines: Applicants with a total Debt-to-Income (DTI) ratio above 40% face heightened cash-flow stress. Automated approval is restricted above 43% DTI unless supported by verified liquid reserves covering at least 6 months of debt service or a co-signer with strong credit.

## 4. Context-Aware Risk Explanation
The applicant carries an estimated **92.6% Probability of Default (HIGH RISK)** on a **$14,551** `HOMEIMPROVEMENT` loan (Grade `F`, Interest Rate `20.19%`). Model explainability highlights elevated financial leverage (`debt_to_income=0.40`, `loan_percent_income=0.57`, `credit_utilization=0.44`) as the primary drivers of credit risk. Recommend **Decline or Collateralized Counter-Offer** pending manual senior credit review.
