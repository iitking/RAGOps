"""FastAPI application exposing ingestion, query, feedback, and evaluation endpoints."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional
try:
    from pydantic import BaseModel, Field
except ImportError:
    class BaseModel:  # type: ignore[no-redef]
        def __init__(self, **kwargs: Any) -> None:
            for k, v in kwargs.items():
                setattr(self, k, v)
        def model_dump(self) -> Dict[str, Any]:
            return self.__dict__
        def dict(self) -> Dict[str, Any]:
            return self.__dict__

    def Field(default: Any = None, **kwargs: Any) -> Any:  # type: ignore[no-redef]
        return default

try:
    from fastapi import FastAPI, HTTPException, Request, Response, status
    from fastapi.middleware.cors import CORSMiddleware
except ImportError:
    # If FastAPI is not installed, mock classes to allow imports
    Request = Any  # type: ignore[misc, assignment]
    Response = Any  # type: ignore[misc, assignment]

    class FastAPI:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None: pass
        def include_router(self, *args: Any, **kwargs: Any) -> None: pass
        def add_middleware(self, *args: Any, **kwargs: Any) -> None: pass
        def post(self, *args: Any, **kwargs: Any):
            def d(f): return f
            return d
        def get(self, *args: Any, **kwargs: Any):
            def d(f): return f
            return d

    class HTTPException(Exception):  # type: ignore[no-redef]
        def __init__(self, status_code: int, detail: str) -> None:
            super().__init__(detail)
            self.status_code = status_code
            self.detail = detail

from app.caching import get_query_cache
from app.config import get_settings
from app.evaluation.metrics import LLMJudge
from app.evaluation.run_eval import ensure_index_populated, run_evaluation
from app.feedback.routes import router as feedback_router
from app.generation.answer import Citation, GenerationResult, LLMGenerator
from app.guardrails import get_guardrails_engine
from app.ingestion.chunking import Chunk, RecursiveTextChunker
from app.ingestion.loaders import DirectoryLoader, Document, load_document
from app.observability.tracing import TraceEvent, get_trace_collector
from app.rate_limit import RateLimitResult, get_rate_limiter
from app.retrieval.retriever import Retriever


# Pydantic Request / Response models
class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, description="User question to answer")
    top_k: Optional[int] = Field(default=None, ge=1, le=20, description="Override top-k retrieved chunks")


class CitationModel(BaseModel):
    document_id: str
    chunk_id: str
    source: str
    section: str
    text_snippet: str


class QueryResponse(BaseModel):
    answer: str
    citations: List[CitationModel]
    trace_id: str
    model: str
    prompt_version: str
    retrieval_latency_ms: float
    generation_latency_ms: float
    total_latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    faithfulness: float = 1.0
    hallucination_rate: float = 0.0
    quality_gate_passed: bool = True
    claims: List[Dict[str, Any]] = Field(default_factory=list)
    cached: bool = False
    guardrails: Dict[str, Any] = Field(default_factory=dict)


class IngestRequest(BaseModel):
    path: Optional[str] = Field(default=None, description="Path to raw document file or folder")
    document_id: Optional[str] = Field(default=None, description="Explicit document ID")
    content: Optional[str] = Field(default=None, description="Inline raw content to index directly")


class EvaluateRequest(BaseModel):
    dataset_path: Optional[str] = Field(default="data/eval/test.jsonl")
    output_path: Optional[str] = Field(default="reports/eval.json")
    regress: bool = Field(default=False, description="Simulate regressed pipeline to test gate failure")


# App initialization
app = FastAPI(
    title="RAGOps API",
    version="0.1.0",
    description="Enterprise RAG with Automated Evaluation & Tracing",
)

try:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
except Exception:
    pass

app.include_router(feedback_router)

# Lazy singletons
_retriever: Optional[Retriever] = None
_generator: Optional[LLMGenerator] = None
_judge: Optional[LLMJudge] = None


def get_pipeline() -> tuple[Retriever, LLMGenerator, LLMJudge]:
    global _retriever, _generator, _judge
    if _retriever is None:
        _retriever = Retriever()
        ensure_index_populated(_retriever)
    if _generator is None:
        _generator = LLMGenerator()
    if _judge is None:
        _judge = LLMJudge()
    return _retriever, _generator, _judge


UI_HTML_PATH = Path(__file__).parent / "static" / "index.html"


@app.get("/", tags=["UI"], include_in_schema=False)
@app.get("/ui", tags=["UI"])
def serve_ui() -> Any:
    """Serve the interactive animated RAGOps Dashboard."""
    if UI_HTML_PATH.exists():
        content = UI_HTML_PATH.read_text(encoding="utf-8")
        try:
            from fastapi.responses import HTMLResponse
            return HTMLResponse(content=content)
        except ImportError:
            return {"status": "available", "file": str(UI_HTML_PATH)}
    return {"status": "not_found", "message": "UI static file missing"}


def _extract_client_id(request: Optional[Request]) -> str:
    """Extract a stable client identifier for rate limiting."""
    if request is not None:
        forwarded = getattr(request, "headers", {}).get("x-forwarded-for") if hasattr(request, "headers") else None
        if forwarded:
            return forwarded.split(",")[0].strip()
        client = getattr(request, "client", None)
        if client and getattr(client, "host", None):
            return str(client.host)
    return "default"


def _enforce_rate_limit(request: Optional[Request], response: Optional[Response] = None) -> RateLimitResult:
    """Enforce sliding-window rate limit and attach standard headers."""
    limiter = get_rate_limiter()
    result = limiter.check(_extract_client_id(request))
    if response is not None and hasattr(response, "headers"):
        for k, v in result.to_headers().items():
            response.headers[k] = v
    if not result.allowed:
        raise HTTPException(
            status_code=429,
            detail=f"Rate limit exceeded. Retry after {result.retry_after_seconds}s.",
        )
    return result


@app.get("/health", tags=["System"])
def health_check() -> Dict[str, Any]:
    """Health and readiness probe."""
    settings = get_settings()
    retriever, _, _ = get_pipeline()
    cache_stats = get_query_cache().get_stats()
    rate_stats = get_rate_limiter().get_stats()
    guard_stats = get_guardrails_engine().get_stats()
    return {
        "status": "healthy",
        "vector_store_type": settings.vector_store_type,
        "indexed_chunks": retriever.vector_store.count(),
        "embedding_provider": settings.embedding_provider,
        "llm_provider": settings.llm_provider,
        "guardrails_enabled": bool(guard_stats["enabled"]),
        "cache_enabled": cache_stats["enabled"],
        "cache_size": cache_stats["size"],
        "rate_limiting_enabled": rate_stats["enabled"],
    }


@app.get("/metrics", tags=["Observability"])
def operational_metrics() -> Dict[str, Any]:
    """Expose operational latency, token, feedback, cache, rate-limit, and guardrail metrics."""
    collector = get_trace_collector()
    summary = collector.get_metrics_summary()
    summary["cache"] = get_query_cache().get_stats()
    summary["rate_limiter"] = get_rate_limiter().get_stats()
    summary["guardrails"] = get_guardrails_engine().get_stats()
    return summary


@app.post("/cache/clear", tags=["System"])
def clear_cache() -> Dict[str, Any]:
    """Flush all cached query responses."""
    cleared = get_query_cache().clear()
    return {"status": "cleared", "entries_removed": cleared}


def ingest_documents(
    payload: IngestRequest,
    request: Optional[Request] = None,
    response: Optional[Response] = None,
) -> Dict[str, Any]:
    """Ingest documents or raw text into the vector store and invalidate query cache."""
    _enforce_rate_limit(request, response)
    settings = get_settings()
    retriever, _, _ = get_pipeline()
    chunker = RecursiveTextChunker(chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap)

    docs: List[Document] = []
    if payload.content:
        doc_id = payload.document_id or f"doc-custom-{int(time.time())}"
        docs.append(Document(id=doc_id, content=payload.content, metadata={"source": "api_payload"}))
    elif payload.path:
        target = Path(payload.path)
        if target.is_dir():
            docs = DirectoryLoader(target).load()
        elif target.exists():
            docs = [load_document(target)]
        else:
            raise HTTPException(status_code=404, detail=f"Target path not found: {payload.path}")
    else:
        # Default to configured raw_data_dir
        if settings.raw_data_dir.exists():
            docs = DirectoryLoader(settings.raw_data_dir).load()

    if not docs:
        return {"status": "no_documents_found", "indexed_chunks": 0}

    chunks = chunker.chunk_documents(docs)
    count = retriever.index_chunks(chunks)
    get_query_cache().clear()

    return {
        "status": "success",
        "documents_ingested": len(docs),
        "chunks_indexed": count,
        "total_store_count": retriever.vector_store.count(),
    }


@app.post("/ingest", tags=["Ingestion"])
def ingest_documents_endpoint(
    payload: IngestRequest,
    request: Request,
    response: Response,
) -> Dict[str, Any]:
    """HTTP endpoint for document ingestion."""
    return ingest_documents(payload, request=request, response=response)


def query_rag(
    payload: QueryRequest,
    request: Optional[Request] = None,
    response: Optional[Response] = None,
) -> QueryResponse:
    """Run rate limiting, input guardrails, cache lookup, RAG pipeline, output guardrails, and tracing."""
    start_total = time.perf_counter()
    _enforce_rate_limit(request, response)

    guardrails = get_guardrails_engine()
    cache = get_query_cache()

    # 1. Input Guardrails (prompt injection block + PII redaction)
    in_guard = guardrails.validate_input(payload.question)
    if not in_guard.allowed:
        raise HTTPException(status_code=400, detail=in_guard.blocked_reason or "Blocked by input guardrails.")
    sanitized_question = in_guard.sanitized_text

    # 2. Cache lookup
    cached_entry = cache.get(sanitized_question, payload.top_k)
    if cached_entry is not None:
        if response is not None and hasattr(response, "headers"):
            response.headers["X-Cache"] = "HIT"
        cache_latency = round((time.perf_counter() - start_total) * 1000.0, 2)
        cached_entry["total_latency_ms"] = cache_latency
        cached_entry["cached"] = True
        cached_entry["guardrails"] = {
            "input_pii_redactions": in_guard.pii_redactions,
            "output_pii_redactions": cached_entry.get("guardrails", {}).get("output_pii_redactions", 0),
            "flags": sorted(set(in_guard.flags + cached_entry.get("guardrails", {}).get("flags", []))),
        }
        return QueryResponse(**cached_entry)

    if response is not None and hasattr(response, "headers"):
        response.headers["X-Cache"] = "MISS"

    retriever, generator, judge = get_pipeline()

    # 3. Retrieve evidence chunks
    results, retrieval_latency = retriever.retrieve(sanitized_question, top_k=payload.top_k)

    # 4. Generate answer
    gen_result = generator.generate(sanitized_question, results)

    # 5. Real-time LLM-as-a-Judge Evaluation of the response
    contexts = [r.text for r in results]
    faithfulness, claim_details = judge.evaluate_faithfulness(gen_result.answer, contexts)
    hallucination_rate = round(max(0.0, 1.0 - faithfulness), 4)
    gate_passed = (faithfulness >= 0.85) and (hallucination_rate <= 0.02)

    # 6. Output Guardrails (PII redaction + safety check)
    out_guard = guardrails.validate_output(gen_result.answer)
    final_answer = out_guard.sanitized_text
    total_latency = (time.perf_counter() - start_total) * 1000.0

    guardrail_summary = {
        "input_pii_redactions": in_guard.pii_redactions,
        "output_pii_redactions": out_guard.pii_redactions,
        "flags": sorted(set(in_guard.flags + out_guard.flags)),
    }

    # 7. Create and record trace event
    citations_data = [c.to_dict() for c in gen_result.citations]
    retrieved_data = [r.to_dict() for r in results]

    event = TraceEvent(
        endpoint="/query",
        query=sanitized_question,
        retrieved_chunks=retrieved_data,
        answer=final_answer,
        citations=citations_data,
        model=gen_result.model,
        prompt_version=gen_result.prompt_version,
        retrieval_latency_ms=round(retrieval_latency, 2),
        generation_latency_ms=round(gen_result.generation_latency_ms, 2),
        total_latency_ms=round(total_latency, 2),
        prompt_tokens=gen_result.prompt_tokens,
        completion_tokens=gen_result.completion_tokens,
        total_tokens=gen_result.total_tokens,
    )

    collector = get_trace_collector()
    collector.record_trace(event)

    citations_models = [
        CitationModel(
            document_id=c.document_id,
            chunk_id=c.chunk_id,
            source=c.source,
            section=c.section,
            text_snippet=c.text_snippet,
        )
        for c in gen_result.citations
    ]
    claims_list = [
        {
            "text": c.get("claim", ""),
            "supported": c.get("supported", True),
            "ref": "Supported Context" if c.get("supported", True) else "UNSUPPORTED CLAIM",
        }
        for c in claim_details
    ]

    response_payload: Dict[str, Any] = {
        "answer": final_answer,
        "citations": citations_models,
        "trace_id": event.trace_id,
        "model": gen_result.model,
        "prompt_version": gen_result.prompt_version,
        "retrieval_latency_ms": round(retrieval_latency, 2),
        "generation_latency_ms": round(gen_result.generation_latency_ms, 2),
        "total_latency_ms": round(total_latency, 2),
        "prompt_tokens": gen_result.prompt_tokens,
        "completion_tokens": gen_result.completion_tokens,
        "total_tokens": gen_result.total_tokens,
        "faithfulness": round(faithfulness, 4),
        "hallucination_rate": hallucination_rate,
        "quality_gate_passed": gate_passed,
        "claims": claims_list,
        "cached": False,
        "guardrails": guardrail_summary,
    }

    if out_guard.allowed:
        cache.set(sanitized_question, payload.top_k, response_payload)

    return QueryResponse(**response_payload)


@app.post("/query", response_model=QueryResponse, tags=["Retrieval & Generation"])
def query_rag_endpoint(
    payload: QueryRequest,
    request: Request,
    response: Response,
) -> QueryResponse:
    """HTTP endpoint for RAG query execution."""
    return query_rag(payload, request=request, response=response)


@app.post("/evaluate", tags=["Evaluation"])
def trigger_evaluation(payload: EvaluateRequest) -> Dict[str, Any]:
    """Trigger an authorized evaluation job across test benchmark dataset."""
    d_path = Path(payload.dataset_path or "data/eval/test.jsonl")
    o_path = Path(payload.output_path or "reports/eval.json")

    report = run_evaluation(d_path, o_path, regress=payload.regress)
    return {
        "status": "completed",
        "report_path": str(o_path),
        "metrics": report["metrics"],
    }


def start() -> None:
    """Entry point for running uvicorn server."""
    import uvicorn
    settings = get_settings()
    uvicorn.run("app.api:app", host=settings.host, port=settings.port, reload=settings.debug)


if __name__ == "__main__":
    start()
