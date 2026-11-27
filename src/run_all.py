"""End-to-end runner: EDA, XGBoost + GridSearchCV + SHAP, and FAISS RAG underwriting memo."""

from pathlib import Path
from src.train_xgboost import train_model_and_explain
from src.rag_copilot import UnderwritingCopilot

REPORTS_DIR = Path(__file__).resolve().parents[1] / "reports"


def main() -> None:
    output = train_model_and_explain()
    metrics = output["metrics"]
    sample = output["sample_applicant"]

    print("\n=== MODEL EVALUATION METRICS ===")
    print(f"Engine      : {metrics['model_engine']}")
    print(f"Best Params : {metrics['best_params']}")
    print(f"Accuracy    : {metrics['test_accuracy'] * 100:.2f}%")
    print(f"ROC-AUC     : {metrics['test_roc_auc']:.4f}")
    print(f"PR-AUC      : {metrics['test_pr_auc']:.4f}")
    print(f"F1-Score    : {metrics['test_f1']:.4f}")

    copilot = UnderwritingCopilot()
    memo = copilot.generate_risk_memo(
        applicant_profile=sample["raw_profile"],
        default_prob=sample["default_probability"],
        top_drivers=sample["top_shap_drivers"],
    )

    memo_path = REPORTS_DIR / "sample_underwriting_memo.md"
    memo_path.write_text(memo, encoding="utf-8")
    print(f"\nSaved sample RAG underwriting memo to {memo_path}")


if __name__ == "__main__":
    main()
