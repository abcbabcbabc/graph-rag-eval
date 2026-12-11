from pathlib import Path

from src.agent import run_agent
from src.cache import QueryCache
from src.llm import FALLBACK_ANSWER, LLMClient
from src.models import Document


def _documents(_question: str) -> list[Document]:
    return [Document(chunk_id="known", text="evidence", source="test")]


def test_agent_accepts_valid_citation_without_external_model() -> None:
    state = run_agent("question", _documents, LLMClient(lambda _prompt: "[[known]] supported"))
    assert state.citations_valid is True
    assert state.retry_count == 0
    assert state.citations[0].chunk_id == "known"


def test_invalid_citation_retries_then_uses_fallback() -> None:
    state = run_agent("question", _documents, LLMClient(lambda _prompt: "[[missing]]"))
    assert state.citations_valid is False
    assert state.retry_count == 3
    assert state.answer == FALLBACK_ANSWER
    assert [trace.node for trace in state.node_traces].count("critic") == 3


def test_budget_exhaustion_uses_fallback() -> None:
    state = run_agent("question", _documents, LLMClient(lambda _prompt: "supported", budget=1))
    assert state.answer == FALLBACK_ANSWER
    assert state.citations_valid is False


def test_answer_without_markers_is_rejected() -> None:
    state = run_agent(
        "question", _documents, LLMClient(lambda _prompt: "hallucinated answer without markers")
    )
    assert state.citations_valid is False
    assert state.retry_count == 3
    assert state.answer == FALLBACK_ANSWER


def test_chinese_text_counts_toward_token_budget() -> None:
    client = LLMClient(lambda _prompt: "should not run", budget=8000)
    text = "中" * 8001
    assert client.count_tokens(text) == 8001
    assert client.generate(text) == FALLBACK_ANSWER
    assert client.budget_exceeded is True


def test_query_cache_normalizes_questions(tmp_path: Path) -> None:
    cache = QueryCache(tmp_path / "cache.sqlite3")
    cache.set("  What is RAG? ", {"answer": "cached", "citations": []})
    assert cache.get("what IS rag?") == {"answer": "cached", "citations": []}
