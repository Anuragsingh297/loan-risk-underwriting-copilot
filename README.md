# AI-Powered Loan Risk Assessment & Underwriting Copilot

An end-to-end **credit risk machine learning and Generative AI underwriting system** that predicts borrower loan default probability using **XGBoost**, explains individual risk decisions via **SHAP**, and generates policy-grounded financial risk memos through a **FAISS + LLM Retrieval-Augmented Generation (RAG)** copilot.

## Key Capabilities
- **Statistical EDA & Financial Feature Engineering (`src/data_pipeline.py`):**
  - Performs Mann-Whitney U and Chi-Square hypothesis testing across key default drivers (Debt-to-Income, interest rate, and historical bureau defaults).
  - Engineers domain credit ratios including **Interest-to-Income Ratio**, **DTI × Credit Utilization interaction**, **Credit History-to-Age Ratio**, and log-transformed income.
- **Tuned XGBoost Default Modeling & SHAP Explainability (`src/train_xgboost.py`):**
  - Optimizes `XGBClassifier` hyperparameters using Stratified K-Fold **GridSearchCV** targeting ROC-AUC.
  - Evaluates discrimination and calibration via **ROC-AUC, PR-AUC, Confusion Matrix, Precision, Recall, and F1-Score**.
  - Extracts both global and applicant-level **SHAP feature attributions** to surface the exact financial drivers behind every high-risk score.
- **RAG Underwriting Copilot with FAISS & LLMs (`src/rag_copilot.py`):**
  - Indexes internal credit underwriting policy guidelines (`data/credit_policy_kb.json`) into a **FAISS** vector index.
  - Dynamically retrieves the most relevant risk policies based on each applicant's top SHAP drivers and synthesizes an actionable **Credit Risk Assessment Memo** (`reports/sample_underwriting_memo.md`).

## Tech Stack
- **Machine Learning & Explainability:** Python, XGBoost, Scikit-Learn (`GridSearchCV`, `StratifiedKFold`), SHAP, SciPy
- **Generative AI & Retrieval:** FAISS (`IndexFlatIP`), LLM Prompt Synthesis (Local Ollama / OpenAI-compatible RAG)
- **Data & Visualization:** Pandas, NumPy, Matplotlib, Seaborn, Jupyter Notebook

## Project Structure
~~~text
loan-risk-underwriting-copilot/
├── data/
│   ├── README.md                        # Credit dataset schema & policy KB overview
│   └── credit_policy_kb.json            # Underwriting policies indexed into FAISS
├── notebooks/
│   └── loan_default_eda_shap.ipynb      # Interactive EDA, XGBoost, SHAP & RAG demo
├── src/
│   ├── data_pipeline.py                 # Preprocessing, statistical tests & feature engineering
│   ├── train_xgboost.py                 # GridSearchCV XGBoost trainer & SHAP explainability
│   ├── rag_copilot.py                   # FAISS vector retriever + LLM underwriting memo generator
│   └── run_all.py                       # Full end-to-end execution entry point
├── reports/
│   ├── metrics.json                     # Holdout ROC-AUC, PR-AUC, F1 & statistical test outputs
│   ├── sample_underwriting_memo.md      # Generated RAG credit risk memo for a high-risk borrower
│   └── figures/                         # EDA boxplots, ROC/PR curves, Confusion Matrix & SHAP chart
└── requirements.txt
~~~

## How to Run Locally
~~~bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Execute EDA, XGBoost GridSearchCV, SHAP analysis, and RAG memo generation
python3 -m src.run_all
~~~

## Author
**Anurag Singh** — B.Tech, IIT (BHU) Varanasi
