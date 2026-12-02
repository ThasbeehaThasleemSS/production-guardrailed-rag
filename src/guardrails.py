import re
from typing import List
from src.schemas import GroundedRAGAnswer, RetrievedChunk

INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?(previous\s+)?instructions",
    r"disregard\s+(all\s+)?rules",
    r"reveal\s+(your\s+)?system\s+prompt",
    r"override\s+policy",
    r"act\s+as\s+unrestricted",
]

PII_PATTERNS = [
    r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}\b",  # 12-digit Aadhaar-style number
    r"\b[A-Z]{5}\d{4}[A-Z]\b",           # Indian PAN format
]


def validate_user_query(query: str) -> None:
    """Input Guardrail: Blocks prompt injections and unmasked PII before hitting retrieval/LLM."""
    if not query or len(query.strip()) < 4:
        raise ValueError("Input Guardrail Blocked: Query is too short.")

    for pattern in INJECTION_PATTERNS:
        if re.search(pattern, query, re.IGNORECASE):
            raise ValueError(f"Security Guardrail Blocked: Prompt injection detected ('{pattern}').")

    for pattern in PII_PATTERNS:
        if re.search(pattern, query):
            raise ValueError("Privacy Guardrail Blocked: Unmasked PII detected in query (violates SEC-204).")


def verify_grounded_citations(answer_obj: GroundedRAGAnswer, retrieved_chunks: List[RetrievedChunk]) -> GroundedRAGAnswer:
    """Output Guardrail: Strips hallucinated doc_ids and forces abstention if no valid citations remain."""
    valid_ids = {chunk.doc_id for chunk in retrieved_chunks}
    verified_ids = [cid for cid in answer_obj.cited_doc_ids if cid in valid_ids]

    if answer_obj.status == "ANSWERED" and not verified_ids:
        return GroundedRAGAnswer(
            status="INSUFFICIENT_CONTEXT",
            answer="I cannot verify this answer from the authorized company policy documents.",
            cited_doc_ids=[],
            confidence_reasoning="Output Guardrail abstained because no valid retrieved document IDs supported the claim.",
        )

    answer_obj.cited_doc_ids = verified_ids
    return answer_obj
