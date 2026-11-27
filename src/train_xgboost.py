"""Train tuned XGBoost loan default model with GridSearchCV and SHAP explainability."""

import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split

try:
    from xgboost import XGBClassifier
    HAS_XGBOOST = True
except Exception:
    HAS_XGBOOST = False

try:
    import shap
    HAS_SHAP = True
except Exception:
    HAS_SHAP = False

from src.data_pipeline import load_credit_data, preprocess_and_engineer, run_statistical_checks

REPORTS_DIR = Path(__file__).resolve().parents[1] / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"


def generate_eda_figure(raw_df: pd.DataFrame) -> None:
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3))

    sns.boxplot(x="loan_status", y="debt_to_income", data=raw_df, hue="loan_status", legend=False, palette="Set2", ax=axes[0])
    axes[0].set_title("Debt-to-Income vs. Loan Default")
    axes[0].set_xlabel("Loan Status (0=Paid, 1=Default)")

    sns.boxplot(x="loan_status", y="loan_int_rate", data=raw_df, hue="loan_status", legend=False, palette="coolwarm", ax=axes[1])
    axes[1].set_title("Interest Rate (%) vs. Loan Default")
    axes[1].set_xlabel("Loan Status (0=Paid, 1=Default)")

    grade_rates = raw_df.groupby("loan_grade")["loan_status"].mean().mul(100).reset_index()
    sns.barplot(x="loan_grade", y="loan_status", data=grade_rates, hue="loan_grade", legend=False, palette="magma", ax=axes[2])
    axes[2].set_title("Default Rate (%) by Credit Grade")
    axes[2].set_ylabel("Default Rate (%)")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "eda_default_drivers.png", dpi=150)
    plt.close()


def train_model_and_explain() -> dict:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    raw_df = load_credit_data()
    stat_tests = run_statistical_checks(raw_df)
    generate_eda_figure(raw_df)

    X, y = preprocess_and_engineer(raw_df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    cv = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)

    if HAS_XGBOOST:
        estimator = XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
        )
        param_grid = {
            "n_estimators": [120, 200],
            "max_depth": [3, 5],
            "learning_rate": [0.05, 0.10],
            "subsample": [0.85],
            "colsample_bytree": [0.85],
        }
        engine_used = "XGBoost (XGBClassifier)"
    else:
        estimator = GradientBoostingClassifier(random_state=42)
        param_grid = {
            "n_estimators": [120, 180],
            "max_depth": [3, 4],
            "learning_rate": [0.05, 0.10],
        }
        engine_used = "GradientBoostingClassifier (XGBoost fallback)"

    grid = GridSearchCV(estimator, param_grid, scoring="roc_auc", cv=cv, n_jobs=-1, refit=True)
    grid.fit(X_train, y_train)
    best_model = grid.best_estimator_

    y_prob = best_model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.50).astype(int)

    metrics = {
        "model_engine": engine_used,
        "best_params": grid.best_params_,
        "cv_roc_auc": round(float(grid.best_score_), 4),
        "test_accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "test_precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "test_recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "test_f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "test_roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "test_pr_auc": round(float(average_precision_score(y_test, y_prob)), 4),
        "statistical_tests": stat_tests,
    }

    with open(REPORTS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(5.2, 4.3))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Non-Default", "Default"], yticklabels=["Non-Default", "Default"])
    plt.title("Confusion Matrix — Loan Default Risk Model")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "confusion_matrix.png", dpi=150)
    plt.close()

    # ROC & PR Curves
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    prec, rec, _ = precision_recall_curve(y_test, y_prob)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    axes[0].plot(fpr, tpr, linewidth=2, label=f"ROC-AUC = {metrics['test_roc_auc']:.3f}")
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5)
    axes[0].set_title("ROC Curve")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right")

    axes[1].plot(rec, prec, linewidth=2, color="#d97706", label=f"PR-AUC = {metrics['test_pr_auc']:.3f}")
    axes[1].set_title("Precision-Recall Curve")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="lower left")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "roc_pr_curves.png", dpi=150)
    plt.close()

    # SHAP Global & Local Explanations
    X_sample = X_test.iloc[:250]
    if HAS_SHAP:
        explainer = shap.TreeExplainer(best_model)
        shap_vals = explainer.shap_values(X_sample)
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[1]
        mean_abs_shap = np.abs(shap_vals).mean(axis=0)
        shap_label = "Mean |SHAP Value| (Impact on Default Log-Odds)"
    else:
        mean_abs_shap = best_model.feature_importances_
        shap_vals = None
        shap_label = "Tree Feature Importance (SHAP Proxy)"

    imp_df = pd.DataFrame({"feature": X.columns, "importance": mean_abs_shap}).sort_values("importance", ascending=False).head(12)
    plt.figure(figsize=(8.8, 5.2))
    sns.barplot(x="importance", y="feature", data=imp_df, hue="feature", legend=False, palette="viridis")
    plt.title("Top 12 Loan Default Risk Drivers (SHAP Explainability)", fontsize=12, fontweight="bold")
    plt.xlabel(shap_label)
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "shap_feature_importance.png", dpi=150)
    plt.close()

    # Pick a representative high-risk test applicant for the RAG Underwriting Copilot
    high_risk_pos = int(np.argmax(y_prob[:250]))
    applicant_idx = X_sample.index[high_risk_pos]
    applicant_raw = raw_df.loc[applicant_idx].to_dict()
    applicant_pd = float(y_prob[high_risk_pos])

    if shap_vals is not None:
        local_contrib = pd.Series(shap_vals[high_risk_pos], index=X.columns).sort_values(ascending=False)
        top_drivers = [(k, round(float(v), 4)) for k, v in local_contrib.head(4).items()]
    else:
        # Directional local contribution approximation using standardized feature deviation × importance
        z_scores = (X_sample.iloc[high_risk_pos] - X_train.mean()) / (X_train.std() + 1e-8)
        contrib = (z_scores * best_model.feature_importances_).sort_values(ascending=False)
        top_drivers = [(k, round(float(v), 4)) for k, v in contrib.head(4).items()]

    return {
        "metrics": metrics,
        "sample_applicant": {
            "raw_profile": applicant_raw,
            "default_probability": round(applicant_pd, 4),
            "top_shap_drivers": top_drivers,
        },
    }
