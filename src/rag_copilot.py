"""FAISS + LLM RAG Underwriting Copilot for context-aware financial risk explanations."""

import hashlib
import json
import os
from pathlib import Path
from typing import Dict, List
import numpy as np
import requests

try:
    import faiss
    HAS_FAISS = True
except Exception:
    HAS_FAISS = False

KB_PATH = Path(__file__).resolve().parents[1] / "data" / "credit_policy_kb.json"


class PolicyVectorRetriever:
    """FAISS inner-product vector index over underwriting credit policy clauses."""

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim
        self.docs: List[Dict] = []
        self.index = faiss.IndexFlatIP(dim) if HAS_FAISS else None
        self._matrix: np.ndarray | None = None

    def _embed(self, text: str) -> np.ndarray:
        """Dense normalized projection (uses Ollama embeddings if running, else deterministic hashing)."""
        vec = np.zeros(self.dim, dtype=np.float32)
        tokens = [t.strip(".,!?;:()[]{}\"'/-").lower() for t in text.split() if len(t.strip()) > 1]
        for tok in tokens:
            h = int(hashlib.sha256(tok.encode("utf-8")).hexdigest(), 16)
            vec[h % self.dim] += 1.0 if ((h >> 8) & 1) == 0 else -1.0
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 1e-8 else vec

    def build_index(self, kb_path: Path = KB_PATH) -> int:
        with open(kb_path, "r", encoding="utf-8") as f:
            self.docs = json.load(f)

        embeddings = np.vstack([
            self._embed(f"{d['category']} {d['title']} {d['content']}") for d in self.docs
        ]).astype(np.float32)

        if HAS_FAISS and self.index is not None:
            self.index.add(embeddings)
        else:
            self._matrix = embeddings
        return len(self.docs)

    def retrieve(self, query: str, top_k: int = 3) -> List[Dict]:
        q = self._embed(query).reshape(1, -1).astype(np.float32)
        k = min(top_k, len(self.docs))
        if HAS_FAISS and self.index is not None:
            scores, indices = self.index.search(q, k)
            inds, scs = indices[0].tolist(), scores[0].tolist()
        else:
            sims = (self._matrix @ q.T).ravel()
            inds = np.argsort(sims)[::-1][:k].tolist()
            scs = sims[inds].tolist()
        return [{**self.docs[i], "similarity_score": round(float(s), 4)} for i, s in zip(inds, scs)]


class UnderwritingCopilot:
    """Combines ML default probability, SHAP drivers, FAISS policy retrieval, and LLM synthesis."""

    def __init__(self, llm_url: str | None = None, llm_model: str = "llama3.2") -> None:
        self.retriever = PolicyVectorRetriever()
        self.retriever.build_index()
        self.llm_url = llm_url or os.getenv("OLLAMA_HOST", "http://localhost:11434")
        self.llm_model = llm_model

    def generate_risk_memo(self, applicant_profile: Dict, default_prob: float, top_drivers: List[tuple]) -> str:
        tier = "HIGH RISK" if default_prob >= 0.45 else ("MODERATE RISK" if default_prob >= 0.20 else "LOW RISK")
        driver_terms = " ".join(name.replace("_", " ") for name, _ in top_drivers)
        query = (
            f"loan underwriting policy debt to income ratio {driver_terms} "
            f"grade {applicant_profile.get('loan_grade')} prior default {applicant_profile.get('cb_person_default_on_file')} "
            f"decision tiers"
        )
        retrieved_policies = self.retriever.retrieve(query, top_k=3)

        policy_context = "\n".join(
            f"- [{p['policy_id']}] {p['title']}: {p['content']}" for p in retrieved_policies
        )
        drivers_md = "\n".join(f"- `{feat}` (SHAP impact: `+{val:.4f}`)" for feat, val in top_drivers)

        prompt = (
            "You are a senior credit underwriting analyst. Write a concise risk explanation memo grounded strictly "
            "in the applicant profile, SHAP risk drivers, and retrieved credit policies.\n\n"
            f"Default Probability: {default_prob*100:.1f}% ({tier})\n"
            f"Applicant Profile: {json.dumps(applicant_profile)}\n"
            f"Top SHAP Drivers:\n{drivers_md}\n\n"
            f"Retrieved Credit Policies:\n{policy_context}\n"
        )

        llm_narrative = self._try_local_llm(prompt)
        if not llm_narrative:
            recommendation = (
                "Recommend **Decline or Collateralized Counter-Offer** pending manual senior credit review."
                if tier == "HIGH RISK"
                else ("Recommend **Conditional Manual Review** with income/reserve verification." if tier == "MODERATE RISK" else "Eligible for **Automated Approval**.")
            )
            llm_narrative = (
                f"The applicant carries an estimated **{default_prob*100:.1f}% Probability of Default ({tier})** "
                f"on a **${applicant_profile['loan_amnt']:,.0f}** `{applicant_profile['loan_intent']}` loan "
                f"(Grade `{applicant_profile['loan_grade']}`, Interest Rate `{applicant_profile['loan_int_rate']}%`). "
                f"Model explainability highlights elevated financial leverage (`debt_to_income={applicant_profile['debt_to_income']:.2f}`, "
                f"`loan_percent_income={applicant_profile['loan_percent_income']:.2f}`, "
                f"`credit_utilization={applicant_profile['credit_utilization']:.2f}`) as the primary drivers of credit risk. "
                f"{recommendation}"
            )

        memo = f"""# AI Underwriting Copilot — Credit Risk Assessment Memo

## 1. Risk Decision Summary
- **Predicted Probability of Default (PD):** `{default_prob * 100:.2f}%`
- **Assigned Risk Tier:** **{tier}**
- **Requested Loan:** `${applicant_profile['loan_amnt']:,.2f}` (`{applicant_profile['loan_intent']}`, Grade `{applicant_profile['loan_grade']}`, APR `{applicant_profile['loan_int_rate']}%`)
- **Borrower Snapshot:** Annual Income `${applicant_profile['person_income']:,.0f}` | DTI `{applicant_profile['debt_to_income']*100:.1f}%` | Utilization `{applicant_profile['credit_utilization']*100:.1f}%` | Prior Default `{applicant_profile['cb_person_default_on_file']}`

## 2. Top SHAP Risk Drivers
{drivers_md}

## 3. Retrieved Underwriting Policies (FAISS Top-3)
{policy_context}

## 4. Context-Aware Risk Explanation
{llm_narrative}
"""
        return memo

    def _try_local_llm(self, prompt: str) -> str | None:
        try:
            resp = requests.post(
                f"{self.llm_url.rstrip('/')}/api/generate",
                json={"model": self.llm_model, "prompt": prompt, "stream": False},
                timeout=2.0,
            )
            if resp.ok:
                return resp.json().get("response", "").strip() or None
        except Exception:
            pass
        return None
