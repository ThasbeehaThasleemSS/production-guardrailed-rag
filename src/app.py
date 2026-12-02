from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse
from pydantic import BaseModel

from src.knowledge_seed import seed_knowledge_base
from src.rag_pipeline import run_rag_query
from src.schemas import RAGResponse

app = FastAPI(
    title="Production Guardrailed Hybrid RAG API",
    description="Enterprise Policy & Compliance RAG with Hybrid Retrieval (BM25 + Cosine) and Input/Output Guardrails.",
    version="1.0.0",
)


class AskRequest(BaseModel):
    question: str
    top_k: int = 3


@app.on_event("startup")
def on_startup():
    seed_knowledge_base()


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="/docs")


@app.get("/health")
def health_check():
    return {"status": "healthy", "service": "guardrailed-hybrid-rag"}


@app.post("/api/v1/ask", response_model=RAGResponse)
def ask_policy_question(payload: AskRequest):
    try:
        return run_rag_query(payload.question, top_k=payload.top_k)
    except ValueError as guard_err:
        raise HTTPException(status_code=422, detail=str(guard_err))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"RAG Pipeline Error: {exc}")
