"""LangGraph orchestration for planning, retrieval, writing and citation critique."""

from __future__ import annotations

import re
import time
import uuid
from collections.abc import Callable
from typing import Any

from langgraph.graph import END, START, StateGraph

from .cache import QueryCache
from .deterministic_check import CitationValidationError, validate_citations
from .graph_retriever import fuse_graph_and_vector
from .llm import FALLBACK_ANSWER, LLMClient
from .mcp_client import MCPWebSearchClient
from .models import AgentState, Citation, Document, NodeTrace

Retriever = Callable[[str], list[Document]]


def _trace(
    state: AgentState, node: str, started: float, output: str, tokens: int = 0
) -> AgentState:
    trace = NodeTrace(
        node=node,
        input_summary=state.question[:200],
        output_summary=output[:200],
        elapsed_ms=(time.perf_counter() - started) * 1000,
        token_used=tokens,
    )
    return state.model_copy(update={"node_traces": [*state.node_traces, trace]})


def build_graph(
    retriever: Retriever | None = None,
    llm: LLMClient | None = None,
    mcp_client: MCPWebSearchClient | None = None,
    cache: QueryCache | None = None,
    retrieval_mode: str = "hybrid",
    top_k: int = 5,
    chunk_size: int = 512,
    graph_retriever: Retriever | Any | None = None,
) -> Any:
    """Build and compile the agent graph with injectable offline collaborators."""
    model = llm or LLMClient()
    retrieve = retriever or (lambda _question: [])
    retrieve_graph: Retriever
    if graph_retriever is None:
        def retrieve_graph(_question: str) -> list[Document]:
            return []
    elif callable(graph_retriever):
        retrieve_graph = graph_retriever
    else:
        retrieve_graph = graph_retriever.retrieve
    web_client = mcp_client or MCPWebSearchClient()

    def cache_lookup(state: AgentState) -> AgentState:
        started = time.perf_counter()
        if cache is None:
            return _trace(state, "cache", started, "cache_hit=false")
        cached = cache.get(state.question, retrieval_mode, top_k, chunk_size)
        if cached is None:
            return _trace(state, "cache", started, "cache_hit=false")
        citations = [Citation.model_validate(item) for item in cached.get("citations", [])]
        result = state.model_copy(update={
            "answer": str(cached.get("answer", "")),
            "citations": citations,
            "citations_valid": bool(cached.get("citations_valid", True)),
            "critic_feedback": "cache hit",
            "request_id": state.request_id or str(uuid.uuid4()),
        })
        return _trace(result, "cache", started, "cache_hit=true")

    def planner(state: AgentState) -> AgentState:
        started = time.perf_counter()
        live = any(word in state.question.casefold() for word in ("today", "latest", "实时"))
        graph_terms = ("之间关系", "如何影响", "依赖", "链路", "多跳", "关系")
        strategy = "web" if live else (
            "graph" if any(term in state.question for term in graph_terms) else "hybrid"
        )
        result = state.model_copy(update={
            "use_web_search": live,
            "retrieval_strategy": strategy,
            "planner_reasoning": (
                "实时问题使用 WebSearch 占位节点"
                if live
                else ("关系问题使用 GraphRAG" if strategy == "graph" else "使用本地混合检索")
            ),
            "request_id": state.request_id or str(uuid.uuid4()),
        })
        return _trace(result, "planner", started, result.planner_reasoning)

    def retriever_node(state: AgentState) -> AgentState:
        started = time.perf_counter()
        vector_documents = retrieve(state.question)
        if state.retrieval_strategy == "graph":
            documents = fuse_graph_and_vector(
                retrieve_graph(state.question), vector_documents, top_k
            )
        else:
            documents = vector_documents
        result = state.model_copy(update={"documents": documents})
        return _trace(result, "retriever", started, f"retrieved {len(documents)} documents")

    def web_search_node(state: AgentState) -> AgentState:
        started = time.perf_counter()
        search_result = web_client.search(state.question)
        documents = [
            Document(
                chunk_id=f"web-{index}",
                text=document.text,
                source=document.source,
                score=document.score,
            )
            for index, document in enumerate(search_result.documents, start=1)
        ]
        result = state.model_copy(update={"documents": documents})
        summary = f"mcp_status={search_result.status}; retrieved {len(documents)} documents"
        if search_result.error:
            summary = f"{summary}; {search_result.error}"
        return _trace(result, "web_search", started, summary)

    def writer(state: AgentState) -> AgentState:
        started = time.perf_counter()
        context = "\n".join(
            f"[chunk_id:{document.chunk_id}] {document.text}" for document in state.documents
        )
        prompt = (
            f"Question: {state.question}\nContext:\n{context}\n"
            "回答时在所用证据处标注 [[chunk_id]]。"
        )
        answer = model.generate(prompt)
        requested_ids = re.findall(r"\[\[([^\]]+)\]\]", answer)
        if requested_ids:
            source_by_id = {document.chunk_id: document.source for document in state.documents}
            citations = [
                Citation(
                    chunk_id=chunk_id,
                    claim=answer[:120],
                    source=source_by_id.get(chunk_id, ""),
                )
                for chunk_id in requested_ids
            ]
        else:
            citations = []
        result = state.model_copy(update={
            "answer": answer,
            "citations": citations,
            "token_used": model.token_used,
        })
        return _trace(result, "writer", started, answer, model.token_used)

    def critic(state: AgentState) -> AgentState:
        started = time.perf_counter()
        valid = False
        feedback = ""
        if not state.citations:
            feedback = "answer contains no citations"
        else:
            try:
                validate_citations(state.citations, state.documents)
                valid = True
                feedback = "citations passed deterministic validation"
            except CitationValidationError as error:
                feedback = str(error)
        result = state.model_copy(update={
            "citations_valid": valid,
            "critic_feedback": feedback,
            "retry_count": state.retry_count if valid else state.retry_count + 1,
        })
        return _trace(result, "critic", started, feedback)

    def fallback(state: AgentState) -> AgentState:
        started = time.perf_counter()
        result = state.model_copy(update={
            "answer": FALLBACK_ANSWER,
            "citations_valid": False,
            "critic_feedback": "retry limit or token budget exceeded",
        })
        return _trace(result, "fallback", started, result.answer or "")

    def cache_write(state: AgentState) -> AgentState:
        started = time.perf_counter()
        wrote_cache = cache is not None and state.citations_valid
        if wrote_cache:
            assert cache is not None
            cache.set(
                state.question,
                {
                    "answer": state.answer,
                    "citations": [citation.model_dump() for citation in state.citations],
                    "citations_valid": state.citations_valid,
                    "source": "agent",
                    "request_id": state.request_id,
                },
                retrieval_mode,
                top_k,
                chunk_size,
            )
        return _trace(
            state,
            "cache",
            started,
            "cache_write=true" if wrote_cache else "cache_write=skipped",
        )

    def choose_after_cache(state: AgentState) -> str:
        return END if state.answer is not None else "planner"

    def choose_retrieval(state: AgentState) -> str:
        return "web_search" if state.retrieval_strategy == "web" else "retriever"

    def choose_after_critic(state: AgentState) -> str:
        if model.budget_exceeded:
            return "fallback"
        if state.citations_valid:
            return "cache_write"
        if state.retry_count >= 3:
            return "fallback"
        return "writer"

    graph = StateGraph(AgentState)
    graph.add_node("planner", planner)
    graph.add_node("cache_lookup", cache_lookup)
    graph.add_node("retriever", retriever_node)
    graph.add_node("web_search", web_search_node)
    graph.add_node("writer", writer)
    graph.add_node("critic", critic)
    graph.add_node("fallback", fallback)
    graph.add_node("cache_write", cache_write)
    graph.add_edge(START, "cache_lookup")
    graph.add_conditional_edges(
        "cache_lookup", choose_after_cache, {"planner": "planner", END: END}
    )
    graph.add_conditional_edges(
        "planner", choose_retrieval, {"retriever": "retriever", "web_search": "web_search"}
    )
    graph.add_edge("retriever", "writer")
    graph.add_edge("web_search", "writer")
    graph.add_edge("writer", "critic")
    graph.add_conditional_edges(
        "critic",
        choose_after_critic,
        {"writer": "writer", "fallback": "fallback", "cache_write": "cache_write"},
    )
    graph.add_edge("fallback", "cache_write")
    graph.add_edge("cache_write", END)
    return graph.compile()


def run_agent(
    question: str,
    retriever: Retriever | None = None,
    llm: LLMClient | None = None,
    cache: QueryCache | None = None,
    retrieval_mode: str = "hybrid",
    top_k: int = 5,
    chunk_size: int = 512,
    graph_retriever: Retriever | Any | None = None,
) -> AgentState:
    """Execute the compiled graph and return a Pydantic state."""
    graph = build_graph(
        retriever=retriever,
        llm=llm,
        cache=cache,
        retrieval_mode=retrieval_mode,
        top_k=top_k,
        chunk_size=chunk_size,
        graph_retriever=graph_retriever,
    )
    result = graph.invoke(AgentState(question=question))
    return result if isinstance(result, AgentState) else AgentState.model_validate(result)


create_agent_graph = build_graph
