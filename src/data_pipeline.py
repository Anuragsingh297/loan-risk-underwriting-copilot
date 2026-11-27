"""Data loading, statistical analysis, preprocessing, and financial feature engineering."""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "credit_risk_dataset.csv"


def generate_credit_dataset(n_samples: int = 10000, random_state: int = 42) -> pd.DataFrame:
    """Generate a realistic consumer credit risk dataset matching industry underwriting schemas."""
    rng = np.random.default_rng(random_state)

    age = np.clip(rng.normal(31, 8.5, n_samples), 20, 72).astype(int)
    income = np.clip(rng.lognormal(mean=10.95, sigma=0.55, size=n_samples), 15000, 320000)
    emp_length = np.clip(rng.exponential(scale=4.5, size=n_samples), 0, 35)
    emp_length = np.minimum(emp_length, np.maximum(age - 18, 0))

    home_ownership = rng.choice(["RENT", "MORTGAGE", "OWN", "OTHER"], size=n_samples, p=[0.50, 0.41, 0.08, 0.01])
    loan_intent = rng.choice(
        ["EDUCATION", "MEDICAL", "VENTURE", "PERSONAL", "DEBTCONSOLIDATION", "HOMEIMPROVEMENT"],
        size=n_samples,
        p=[0.20, 0.19, 0.17, 0.17, 0.16, 0.11],
    )
    loan_grade = rng.choice(["A", "B", "C", "D", "E", "F", "G"], size=n_samples, p=[0.33, 0.32, 0.19, 0.11, 0.03, 0.015, 0.005])
    grade_rate_map = {"A": 7.4, "B": 10.9, "C": 13.5, "D": 15.8, "E": 17.6, "F": 19.2, "G": 21.0}
    base_rate = np.array([grade_rate_map[g] for g in loan_grade])
    loan_int_rate = np.clip(base_rate + rng.normal(0, 1.1, n_samples), 5.2, 24.5)

    loan_amnt = np.clip(rng.normal(10500, 6200, n_samples), 1000, 35000)
    loan_percent_income = np.clip(loan_amnt / income, 0.01, 0.85)
    cred_hist_length = np.clip((age - 19) * rng.uniform(0.25, 0.75, n_samples), 1, 30).astype(int)
    prior_default = rng.choice(["Y", "N"], size=n_samples, p=[0.18, 0.82])
    credit_utilization = np.clip(rng.beta(2.4, 3.2, n_samples), 0.02, 0.99)
    debt_to_income = np.clip(0.14 + 0.45 * loan_percent_income + 0.18 * credit_utilization + rng.normal(0, 0.06, n_samples), 0.03, 0.85)

    # Risk log-odds grounded in credit underwriting fundamentals
    grade_risk = np.array([{"A": -0.9, "B": -0.3, "C": 0.25, "D": 1.1, "E": 1.6, "F": 2.0, "G": 2.4}[g] for g in loan_grade])
    rent_flag = (home_ownership == "RENT").astype(float)
    default_flag = (prior_default == "Y").astype(float)
    intent_risk = np.where(np.isin(loan_intent, ["DEBTCONSOLIDATION", "MEDICAL"]), 0.35, -0.10)

    logit = (
        -3.65
        + 4.20 * loan_percent_income
        + 2.35 * debt_to_income
        + 1.35 * credit_utilization
        + 0.10 * (loan_int_rate - 11.0)
        + 0.78 * default_flag
        + 0.65 * rent_flag
        + 0.55 * grade_risk
        + intent_risk
        - 0.045 * emp_length
        - 0.035 * cred_hist_length
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    loan_status = rng.binomial(1, prob)

    df = pd.DataFrame({
        "person_age": age,
        "person_income": np.round(income, 2),
        "person_home_ownership": home_ownership,
        "person_emp_length": np.round(emp_length, 1),
        "loan_intent": loan_intent,
        "loan_grade": loan_grade,
        "loan_amnt": np.round(loan_amnt, 2),
        "loan_int_rate": np.round(loan_int_rate, 2),
        "loan_percent_income": np.round(loan_percent_income, 4),
        "cb_person_default_on_file": prior_default,
        "cb_person_cred_hist_length": cred_hist_length,
        "credit_utilization": np.round(credit_utilization, 4),
        "debt_to_income": np.round(debt_to_income, 4),
        "loan_status": loan_status,
    })

    # Realistic missing values
    for col, frac in [("loan_int_rate", 0.06), ("person_emp_length", 0.03)]:
        df.loc[rng.random(n_samples) < frac, col] = np.nan

    return df


def load_credit_data(path: Path = DATA_PATH) -> pd.DataFrame:
    if path.exists():
        return pd.read_csv(path)
    return generate_credit_dataset()


def run_statistical_checks(df: pd.DataFrame) -> dict:
    """Perform Mann-Whitney U and Chi-Square tests on primary credit risk drivers."""
    clean = df.dropna(subset=["loan_int_rate", "person_emp_length"])
    defaulters = clean[clean["loan_status"] == 1]
    non_defaulters = clean[clean["loan_status"] == 0]

    _, p_dti = stats.mannwhitneyu(defaulters["debt_to_income"], non_defaulters["debt_to_income"], alternative="two-sided")
    _, p_rate = stats.mannwhitneyu(defaulters["loan_int_rate"], non_defaulters["loan_int_rate"], alternative="two-sided")
    contingency = pd.crosstab(clean["cb_person_default_on_file"], clean["loan_status"])
    chi2_stat, p_chi2, _, _ = stats.chi2_contingency(contingency)

    return {
        "default_rate_pct": round(float(df["loan_status"].mean() * 100), 2),
        "dti_mannwhitney_p": float(f"{p_dti:.4e}"),
        "interest_rate_mannwhitney_p": float(f"{p_rate:.4e}"),
        "prior_default_chi2": round(float(chi2_stat), 2),
        "prior_default_chi2_p": float(f"{p_chi2:.4e}"),
    }


def preprocess_and_engineer(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Clean missing records, engineer underwriting ratios, and encode categorical variables."""
    data = df.copy()

    # Impute missing numeric values by risk-grade group median where appropriate
    data["loan_int_rate"] = data.groupby("loan_grade")["loan_int_rate"].transform(lambda s: s.fillna(s.median()))
    data["loan_int_rate"] = data["loan_int_rate"].fillna(data["loan_int_rate"].median())
    data["person_emp_length"] = data["person_emp_length"].fillna(data["person_emp_length"].median())

    # Cap extreme values
    data["person_age"] = data["person_age"].clip(upper=75)
    data["person_emp_length"] = data["person_emp_length"].clip(upper=40)

    # Financial Feature Engineering
    data["prior_default_flag"] = (data["cb_person_default_on_file"] == "Y").astype(int)
    data["log_income"] = np.log1p(data["person_income"])
    data["estimated_annual_interest"] = data["loan_amnt"] * (data["loan_int_rate"] / 100.0)
    data["interest_to_income_ratio"] = data["estimated_annual_interest"] / np.maximum(data["person_income"], 1.0)
    data["credit_hist_to_age_ratio"] = data["cb_person_cred_hist_length"] / np.maximum(data["person_age"] - 17, 1)
    data["dti_x_utilization"] = data["debt_to_income"] * data["credit_utilization"]
    data["grade_ordinal"] = data["loan_grade"].map({"A": 1, "B": 2, "C": 3, "D": 4, "E": 5, "F": 6, "G": 7})

    # One-hot encode nominal categorical features
    data = pd.get_dummies(
        data.drop(columns=["cb_person_default_on_file", "loan_grade"]),
        columns=["person_home_ownership", "loan_intent"],
        drop_first=True,
        dtype=int,
    )

    y = data["loan_status"].astype(int)
    X = data.drop(columns=["loan_status"])
    return X, y
