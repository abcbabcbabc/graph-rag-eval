"""LangGraph orchestration for planning, retrieval, writing and citation critique."""

from __future__ import annotations

import re
import time
import uuid
from collections.abc import Callable
from typing import Any

from langgraph.graph import END, START, StateGraph

from .deterministic_check import CitationValidationError, validate_citations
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
) -> Any:
    """Build and compile the agent graph with injectable offline collaborators."""
    model = llm or LLMClient()
    retrieve = retriever or (lambda _question: [])
    web_client = mcp_client or MCPWebSearchClient()

    def planner(state: AgentState) -> AgentState:
        started = time.perf_counter()
        live = any(word in state.question.casefold() for word in ("today", "latest", "实时"))
        result = state.model_copy(update={
            "use_web_search": live,
            "planner_reasoning": "实时问题使用 WebSearch 占位节点" if live else "使用本地混合检索",
            "request_id": state.request_id or str(uuid.uuid4()),
        })
        return _trace(result, "planner", started, result.planner_reasoning)

    def retriever_node(state: AgentState) -> AgentState:
        started = time.perf_counter()
        documents = retrieve(state.question)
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
        context = "\n".join(document.text for document in state.documents)
        answer = model.generate(f"Question: {state.question}\nContext:\n{context}")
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

    def choose_retrieval(state: AgentState) -> str:
        return "web_search" if state.use_web_search else "retriever"

    def choose_after_critic(state: AgentState) -> str:
        if model.budget_exceeded:
            return "fallback"
        if state.citations_valid:
            return END
        if state.retry_count >= 3:
            return "fallback"
        return "writer"

    graph = StateGraph(AgentState)
    graph.add_node("planner", planner)
    graph.add_node("retriever", retriever_node)
    graph.add_node("web_search", web_search_node)
    graph.add_node("writer", writer)
    graph.add_node("critic", critic)
    graph.add_node("fallback", fallback)
    graph.add_edge(START, "planner")
    graph.add_conditional_edges(
        "planner", choose_retrieval, {"retriever": "retriever", "web_search": "web_search"}
    )
    graph.add_edge("retriever", "writer")
    graph.add_edge("web_search", "writer")
    graph.add_edge("writer", "critic")
    graph.add_conditional_edges(
        "critic", choose_after_critic, {"writer": "writer", "fallback": "fallback", END: END}
    )
    graph.add_edge("fallback", END)
    return graph.compile()


def run_agent(
    question: str, retriever: Retriever | None = None, llm: LLMClient | None = None
) -> AgentState:
    """Execute the compiled graph and return a Pydantic state."""
    graph = build_graph(retriever=retriever, llm=llm)
    result = graph.invoke(AgentState(question=question))
    return result if isinstance(result, AgentState) else AgentState.model_validate(result)


create_agent_graph = build_graph
