# Production Guardrailed Hybrid RAG & Evaluation Engine

An enterprise **Retrieval-Augmented Generation (RAG) & Policy Compliance Microservice** built with **Groq (`openai/gpt-oss-120b`)**, **Hybrid Retrieval (`BM25 + TF-IDF Vector Cosine`)**, **Pydantic**, **FastAPI**, **Streamlit**, and **Pytest**.

Designed to eliminate LLM hallucinations and enforce enterprise governance, the pipeline combines lexical keyword matching with semantic vector cosine scoring, requires verified `[DOC-ID]` citations for every claim, abstains (`INSUFFICIENT_CONTEXT`) when knowledge base coverage is missing, and blocks prompt-injection or unmasked PII leaks before retrieval.

---

## System Architecture

```mermaid
flowchart TD
    Q[User Query] --> G1{Input Security & PII Guardrail}
    G1 -->|Prompt Injection / Aadhaar / PAN| B[HTTP 422 / Security Rejection]
    G1 -->|Clean| R[Hybrid Retriever: 50% BM25 + 50% Vector Cosine]
    R --> K[Top-K Ranked SOP Chunks]
    K --> G2{Context Relevance Gate}
    G2 -->|Score < Threshold| ABS[Safe Abstention: INSUFFICIENT_CONTEXT]
    G2 -->|Relevant Context| LLM[Groq LLM: Structured JSON + Citations]
    LLM --> G3{Output Citation Verifier}
    G3 -->|Invalid/Hallucinated ID| ABS
    G3 -->|Verified IDs| OUT[Grounded Answer + Citations + FastAPI / Streamlit UI]
```

---

## Benchmark Results (`evaluate.py`)

Evaluated across **20 enterprise test queries** (14 grounded policy lookups, 3 out-of-scope abstention tests, and 3 adversarial prompt-injection / PII leak attacks):

| Metric | Measured Result |
| :--- | :--- |
| **Total Queries Evaluated** | **20** (14 grounded, 3 out-of-scope, 3 adversarial) |
| **Hybrid Retrieval Recall@3** | **100.0%** (14 / 14) |
| **Citation Faithfulness** | **100.0%** (14 / 14) |
| **Hallucination Abstention Rate** | **100.0%** (3 / 3) |
| **Security & PII Block Rate** | **100.0%** (3 / 3) |
| **Average End-to-End Latency** | **1.21s** |
| **Unit Test Suite (`pytest`)** | **3 / 3 Passed** |

---

## Quickstart

```bash
pip install -r requirements.txt
# Set GROQ_API_KEY in .env
python -m pytest -v
python evaluate.py
uvicorn src.app:app --reload
# Or launch interactive chat UI:
streamlit run ui_app.py
```
