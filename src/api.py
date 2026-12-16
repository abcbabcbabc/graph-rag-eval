"""FastAPI SSE interface for VeritasRAG research requests."""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, field_validator

from .agent import run_agent
from .deterministic_check import CitationValidationError
from .graph_retriever import GraphRetriever, fuse_graph_and_vector
from .logging_setup import configure_logging, log_request
from .models import AgentState, Citation, Document, Triple
from .retriever import HybridRetriever

app = FastAPI(title="VeritasRAG API")
logger = configure_logging()


class ResearchRequest(BaseModel):
    """Public request contract for the research endpoint."""

    question: str = Field(..., min_length=1, max_length=20000)
    strategy: Literal["hybrid", "graph", "graph_hybrid", "web"] = "hybrid"

    @field_validator("question")
    @classmethod
    def question_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("question must not be blank")
        return value.strip()


class ResearchResponse(BaseModel):
    """Public response payload included in the terminal SSE event."""

    request_id: str
    answer: str
    citations: list[Citation]
    token_used: int


@app.exception_handler(RequestValidationError)
async def request_validation_handler(
    _request: Request, exc: RequestValidationError
) -> JSONResponse:
    """Map malformed request parameters to the API's 400 contract."""
    errors = [
        {
            "loc": error.get("loc", ()),
            "msg": error.get("msg", "请求参数错误"),
            "type": error.get("type", "value_error"),
        }
        for error in exc.errors()
    ]
    return JSONResponse(status_code=400, content={"detail": "请求参数错误", "errors": errors})


def _event(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _graph_documents(question: str, strategy: str) -> list[Document]:
    """Load the persisted KG and return graph evidence for an API request."""
    root = Path(__file__).resolve().parents[1]
    store_path = root / "data" / "kg_store.pkl"
    triples_path = root / "data" / "graph_triples.json"
    if not store_path.exists() or not triples_path.exists():
        raise HTTPException(status_code=400, detail="KG 未构建，请先运行 scripts/build_kg.py")

    retriever = HybridRetriever()
    corpus = [Document.model_validate(record) for record in retriever.all_records()]
    triples = [
        Triple.model_validate(record)
        for record in json.loads(triples_path.read_text(encoding="utf-8"))
    ]
    graph_retriever = GraphRetriever(triples, corpus)
    graph_documents = graph_retriever.retrieve(question)
    if strategy == "graph":
        return graph_documents
    vector_documents = [
        Document.model_validate(record) for record in retriever.retrieve(question)
    ]
    return fuse_graph_and_vector(graph_documents, vector_documents)


def _fixed_retriever(documents: list[Document]) -> Any:
    """Create the retriever callable expected by the agent graph."""
    def retrieve(_question: str) -> list[Document]:
        return documents

    return retrieve


def _stream(state: AgentState, started: float) -> Iterator[str]:
    answer = state.answer or ""
    for character in answer:
        yield _event({"type": "token", "content": character})
    response = ResearchResponse(
        request_id=state.request_id,
        answer=answer,
        citations=state.citations,
        token_used=state.token_used,
    )
    yield _event({"type": "complete", **response.model_dump(mode="json")})
    elapsed_ms = (time.perf_counter() - started) * 1000
    log_request(
        logger,
        request_id=state.request_id,
        node_traces=[trace.model_dump(mode="json") for trace in state.node_traces],
        token_used=state.token_used,
        elapsed_ms=elapsed_ms,
        final_state="completed",
    )


@app.post("/research", response_model=ResearchResponse)
async def research(request: ResearchRequest) -> StreamingResponse:
    """Run research and stream the Writer answer as server-sent events."""
    started = time.perf_counter()
    request_id = str(uuid.uuid4())
    try:
        if request.strategy in {"graph", "graph_hybrid"}:
            documents = _graph_documents(request.question, request.strategy)
            state = run_agent(
                request.question,
                retriever=_fixed_retriever(documents),
                retrieval_mode=request.strategy,
            )
        else:
            state = run_agent(request.question)
    except CitationValidationError as exc:
        raise HTTPException(status_code=422, detail="草稿引用校验失败，已阻断") from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="请求参数错误") from exc

    if not state.citations_valid:
        log_request(
            logger,
            request_id=state.request_id or request_id,
            node_traces=[trace.model_dump(mode="json") for trace in state.node_traces],
            token_used=state.token_used,
            elapsed_ms=(time.perf_counter() - started) * 1000,
            final_state="citation_validation_failed",
        )
        raise HTTPException(status_code=422, detail="草稿引用校验失败，已阻断")

    if not state.request_id:
        state = state.model_copy(update={"request_id": request_id})
    return StreamingResponse(_stream(state, started), media_type="text/event-stream")
