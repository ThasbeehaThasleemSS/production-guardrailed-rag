from typing import List, Literal, Optional
from pydantic import BaseModel, Field


class RetrievedChunk(BaseModel):
    doc_id: str
    title: str
    content: str
    hybrid_score: float


class GroundedRAGAnswer(BaseModel):
    status: Literal["ANSWERED", "INSUFFICIENT_CONTEXT"] = Field(
        ..., description="Use INSUFFICIENT_CONTEXT if the retrieved documents do not contain the answer."
    )
    answer: str = Field(..., description="Clear, factual answer grounded ONLY in the retrieved context.")
    cited_doc_ids: List[str] = Field(
        default_factory=list, description="Exact doc_id values used to support the answer."
    )
    confidence_reasoning: str = Field(
        ..., description="Brief explanation of how the cited documents verify the answer."
    )


class RAGResponse(BaseModel):
    question: str
    status: str
    answer: str
    cited_doc_ids: List[str] = Field(default_factory=list)
    retrieved_chunks: List[RetrievedChunk] = Field(default_factory=list)
    latency_seconds: float = 0.0
