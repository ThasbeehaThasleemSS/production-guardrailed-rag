import json
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

KB_DIR = os.getenv("KB_DIR", "data/knowledge_base")

ENTERPRISE_DOCS = [
    {
        "doc_id": "SEC-101",
        "title": "Enterprise Data Warehouse Access & Encryption Policy",
        "content": (
            "Policy SEC-101: All production data stored in Azure SQL and Databricks Gold tables must be encrypted at rest "
            "using AES-256 and in transit via TLS 1.3. Direct production write access is restricted to automated CI/CD "
            "service principals; human analysts and AI agents must use read-only database roles."
        ),
    },
    {
        "doc_id": "SEC-204",
        "title": "PII Masking & Customer Data Retention Standard",
        "content": (
            "Policy SEC-204: Personally Identifiable Information (PII) including Aadhaar numbers, PAN cards, email addresses, "
            "and phone numbers must be SHA-256 hashed in the Silver layer before reaching analytics tables. Raw staging "
            "blobs in Azure Data Lake must be purged automatically after 30 days."
        ),
    },
    {
        "doc_id": "ENG-305",
        "title": "Databricks & ADF Pipeline SLA and Incident Escalation",
        "content": (
            "SOP ENG-305: Tier-1 daily revenue pipelines orchestrated via Azure Data Factory must complete by 06:00 IST. "
            "If a job fails or row count drops by more than 15% compared to the 7-day rolling average, PagerDuty alerts "
            "the on-call Data Engineer within 5 minutes. Maximum allowable recovery time objective (RTO) is 2 hours."
        ),
    },
    {
        "doc_id": "FIN-402",
        "title": "Corporate Travel, Meal & Cloud Sandbox Expense Policy",
        "content": (
            "Policy FIN-402: Domestic flight bookings require manager approval if the fare exceeds INR 18,000. Daily meal "
            "reimbursement is capped at INR 1,500 per day with itemized GST receipts. Cloud sandbox GPU/cluster spend above "
            "USD 250 per month requires VP of Engineering sign-off."
        ),
    },
    {
        "doc_id": "HR-501",
        "title": "Hybrid Work, Annual Leave & Sick Leave Guidelines",
        "content": (
            "Policy HR-501: Full-time employees receive 24 days of paid annual privilege leave and 12 days of sick/casual "
            "leave per calendar year. Unused privilege leave up to 15 days can be carried forward to the next year. "
            "Engineering teams follow a 3-day-per-week in-office hybrid schedule (Tuesday, Wednesday, Thursday)."
        ),
    },
    {
        "doc_id": "AI-601",
        "title": "Enterprise LLM & RAG Deployment Governance",
        "content": (
            "Standard AI-601: Production RAG systems must enforce strict source grounding with explicit document citations "
            "and abstain with INSUFFICIENT_CONTEXT when retrieval confidence is below threshold. Sending unmasked customer "
            "PII or proprietary source code to unapproved external LLM endpoints is strictly prohibited."
        ),
    },
    {
        "doc_id": "OPS-702",
        "title": "API Rate Limiting, Caching & Latency Targets",
        "content": (
            "SOP OPS-702: Internal FastAPI microservices must enforce a rate limit of 120 requests per minute per API key, "
            "respond within a P95 latency target of under 4.0 seconds for LLM endpoints, and emit structured JSON logs "
            "with request_id, latency_ms, and status_code."
        ),
    },
    {
        "doc_id": "SEC-809",
        "title": "API Key Rotation & Secret Management Standard",
        "content": (
            "Policy SEC-809: All Groq, OpenAI, Azure Storage, and database credentials must be stored in Azure Key Vault "
            "or environment variables (.env excluded from Git) and rotated every 90 days. Committing secrets to GitHub "
            "triggers immediate key revocation and security review."
        ),
    },
]


def seed_knowledge_base(kb_dir: str = KB_DIR) -> str:
    """Writes enterprise policy documents to disk as JSON for deterministic hybrid indexing."""
    path = Path(kb_dir)
    path.mkdir(parents=True, exist_ok=True)
    out_file = path / "enterprise_policies.json"
    out_file.write_text(json.dumps(ENTERPRISE_DOCS, indent=2), encoding="utf-8")
    return str(out_file)
