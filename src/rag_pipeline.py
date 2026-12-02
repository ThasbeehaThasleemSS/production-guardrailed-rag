import os
import time
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from tenacity import retry, stop_after_attempt, wait_exponential

from src.guardrails import validate_user_query, verify_grounded_citations
from src.hybrid_retriever import HybridRetriever
from src.knowledge_seed import KB_DIR
from src.schemas import GroundedRAGAnswer, RAGResponse

load_dotenv()


def _get_llm():
    return ChatGroq(
        model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
        api_key=os.getenv("GROQ_API_KEY"),
        temperature=0.0,
    )


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=6))
def _generate_grounded_answer(prompt: str) -> GroundedRAGAnswer:
    json_prompt = (
        f"{prompt}\n\n"
        "Respond ONLY with a valid JSON object matching this exact schema:\n"
        '{"status": "ANSWERED" or "INSUFFICIENT_CONTEXT", "answer": "...", '
        '"cited_doc_ids": ["DOC-ID"], "confidence_reasoning": "..."}'
    )
    structured_llm = _get_llm().with_structured_output(GroundedRAGAnswer, method="json_mode")
    return structured_llm.invoke(json_prompt)



def run_rag_query(question: str, kb_dir: str = KB_DIR, top_k: int = 3) -> RAGResponse:
    start_time = time.perf_counter()

    # 1. Input Guardrail (blocks prompt injections & unmasked PII immediately)
    validate_user_query(question)

    # 2. Hybrid Retrieval (BM25 + TF-IDF Cosine)
    retriever = HybridRetriever(kb_dir=kb_dir)
    chunks = retriever.retrieve(question, top_k=top_k)

    # 3. Context Relevance Gate (abstain immediately if no policy docs match)
    if not chunks:
        latency = round(time.perf_counter() - start_time, 3)
        return RAGResponse(
            question=question,
            status="INSUFFICIENT_CONTEXT",
            answer="I cannot answer this question because no relevant company policy documents were found in the knowledge base.",
            cited_doc_ids=[],
            retrieved_chunks=[],
            latency_seconds=latency,
        )

    # 4. Grounded Generation with Strict Citations
    context_block = "\n\n".join(
        f"[{c.doc_id}] ({c.title}): {c.content}" for c in chunks
    )
    prompt = (
        "You are an Enterprise Policy & Engineering Compliance Assistant. "
        "Answer the user's question using ONLY the retrieved context documents below. "
        "Rules:\n"
        "1. Never use outside knowledge or guess missing numbers.\n"
        "2. If the context does not directly answer the question, set status='INSUFFICIENT_CONTEXT'.\n"
        "3. Cite exact doc_ids (e.g. 'SEC-101', 'FIN-402') in cited_doc_ids.\n\n"
        f"RETRIEVED CONTEXT:\n{context_block}\n\n"
        f"USER QUESTION: {question}"
    )

    raw_answer = _generate_grounded_answer(prompt)

    # 5. Output Guardrail (verifies all cited doc_ids exist in retrieved chunks)
    verified_answer = verify_grounded_citations(raw_answer, chunks)
    latency = round(time.perf_counter() - start_time, 3)

    return RAGResponse(
        question=question,
        status=verified_answer.status,
        answer=verified_answer.answer,
        cited_doc_ids=verified_answer.cited_doc_ids,
        retrieved_chunks=chunks,
        latency_seconds=latency,
    )
