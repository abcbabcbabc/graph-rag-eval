"""Pydantic state and evidence models shared by the agent pipeline."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class Document(BaseModel):
    chunk_id: str
    text: str
    source: str
    score: float = 0.0


class Citation(BaseModel):
    chunk_id: str
    claim: str
    source: str


class Triple(BaseModel):
    """An offline graph edge linked to its source evidence chunk."""

    subject: str
    predicate: str
    object: str
    source_chunk_id: str


class NodeTrace(BaseModel):
    node: str
    input_summary: str = ""
    output_summary: str = ""
    elapsed_ms: float = 0.0
    token_used: int = 0


class AgentState(BaseModel):
    question: str
    use_web_search: bool = False
    retrieval_strategy: Literal["graph", "hybrid", "web"] = "hybrid"
    documents: list[Document] = Field(default_factory=list)
    answer: str | None = None
    citations: list[Citation] = Field(default_factory=list)
    citations_valid: bool = False
    critic_feedback: str = ""
    retry_count: int = 0
    planner_reasoning: str = ""
    node_traces: list[NodeTrace] = Field(default_factory=list)
    token_used: int = 0
    request_id: str = ""
