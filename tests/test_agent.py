from pathlib import Path

from src.agent import run_agent
from src.cache import QueryCache
from src.llm import FALLBACK_ANSWER, LLMClient
from src.mcp_client import MCPSearchResult, MCPWebSearchClient
from src.models import Document


def _documents(_question: str) -> list[Document]:
    return [Document(chunk_id="known", text="evidence", source="test")]


def test_agent_accepts_valid_citation_without_external_model() -> None:
    state = run_agent("question", _documents, LLMClient(lambda _prompt: "[[known]] supported"))
    assert state.citations_valid is True
    assert state.retry_count == 0
    assert state.citations[0].chunk_id == "known"


def test_writer_prompt_includes_chunk_id_and_citation_instruction() -> None:
    prompts: list[str] = []

    def generate(prompt: str) -> str:
        prompts.append(prompt)
        return "supported [[known]]"

    run_agent("question", _documents, LLMClient(generate))
    assert "[chunk_id:known]" in prompts[0]
    assert "[[chunk_id]]" in prompts[0]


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


def test_second_call_hits_cache_without_llm(tmp_path: Path) -> None:
    calls = 0

    def generate(_prompt: str) -> str:
        nonlocal calls
        calls += 1
        return "[[known]] supported"

    cache = QueryCache(tmp_path / "cache.sqlite3")
    client = LLMClient(generate)
    run_agent("cached question", _documents, client, cache=cache)
    second = run_agent(" cached   question ", _documents, client, cache=cache)
    assert calls == 1
    assert second.answer == "[[known]] supported"
    assert any("cache_hit=true" in trace.output_summary for trace in second.node_traces)


def test_invalid_result_is_not_written_to_cache(tmp_path: Path) -> None:
    calls = 0

    def generate(_prompt: str) -> str:
        nonlocal calls
        calls += 1
        return "unsupported [[missing]]"

    cache = QueryCache(tmp_path / "cache.sqlite3")
    first = run_agent("invalid cached question", _documents, LLMClient(generate), cache=cache)
    second = run_agent("invalid cached question", _documents, LLMClient(generate), cache=cache)
    assert first.citations_valid is False
    assert second.citations_valid is False
    assert calls == 6
    assert all(
        trace.output_summary != "cache_write=true" for trace in first.node_traces
    )


def test_cache_fingerprint_separates_retrieval_settings(tmp_path: Path) -> None:
    cache = QueryCache(tmp_path / "cache.sqlite3")
    cache.set("question", {"answer": "cached"}, retrieval_mode="hybrid", top_k=5)
    assert cache.get("question", retrieval_mode="vector", top_k=5) is None
    assert cache.get("question", retrieval_mode="hybrid", top_k=10) is None


def test_explicit_vector_mode_disables_web_routing() -> None:
    calls = 0

    async def web_search(_question: str, _max_results: int) -> MCPSearchResult:
        nonlocal calls
        calls += 1
        return MCPSearchResult()

    state = run_agent(
        "\u5b9e\u65f6 AI Agent \u65b0\u95fb",
        _documents,
        LLMClient(lambda _prompt: "supported [[known]]"),
        retrieval_mode="vector",
        mcp_client=MCPWebSearchClient(caller=web_search),
    )
    assert calls == 0
    assert state.use_web_search is False
    assert state.retrieval_strategy == "hybrid"
    assert state.planner_reasoning == (
        "\u663e\u5f0f retrieval_mode\uff1a\u7981\u7528\u81ea\u52a8\u8def\u7531"
    )


def test_web_documents_are_truncated() -> None:
    long_text = "x" * 600

    async def web_search(_question: str, _max_results: int) -> MCPSearchResult:
        return MCPSearchResult(
            documents=[Document(chunk_id="remote", text=long_text, source="web")]
        )

    state = run_agent(
        "\u5b9e\u65f6 AI Agent \u65b0\u95fb",
        llm=LLMClient(lambda _prompt: "supported [[web-1]]"),
        mcp_client=MCPWebSearchClient(caller=web_search),
    )
    assert len(state.documents) == 1
    assert state.documents[0].text == long_text[:500]


def test_long_context_retry_does_not_hit_budget() -> None:
    documents = [
        Document(chunk_id="known", text="a" * 1500, source="test"),
        Document(chunk_id="second", text="b" * 1500, source="test"),
        Document(chunk_id="omitted", text="c" * 1500, source="test"),
    ]
    prompts: list[str] = []

    def generate(prompt: str) -> str:
        prompts.append(prompt)
        return "[[missing]]" if len(prompts) == 1 else "supported [[known]]"

    state = run_agent(
        "question",
        lambda _question: documents,
        LLMClient(generate),
        retrieval_mode="vector",
    )
    assert state.citations_valid is True
    assert state.answer == "supported [[known]]"
    assert state.answer != FALLBACK_ANSWER
    assert len(prompts) == 2
    assert "[chunk_id:omitted]" not in prompts[0]
