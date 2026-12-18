from collections.abc import Iterator
from pathlib import Path

from fastapi import HTTPException
from fastapi.testclient import TestClient
from pytest import MonkeyPatch, fixture

from src import api
from src.models import AgentState, Citation, Document, NodeTrace

client = TestClient(api.app)


@fixture(autouse=True)
def reset_api_singletons() -> Iterator[None]:
    api.INDEX_DIR = Path(".")
    api.BM25_INDEX_PATH = Path("pyproject.toml")
    api._retriever_instance = None
    api._writer_instance = None
    api._web_client_instance = None
    yield
    api.INDEX_DIR = Path("./chroma_db")
    api.BM25_INDEX_PATH = api.INDEX_DIR / "bm25_index.pkl"
    api._retriever_instance = None
    api._writer_instance = None
    api._web_client_instance = None


def _valid_state() -> AgentState:
    return AgentState(
        question="What is RAG?",
        answer="RAG[[known]]",
        citations=[Citation(chunk_id="known", claim="RAG", source="test")],
        documents=[Document(chunk_id="known", text="evidence", source="test")],
        citations_valid=True,
        request_id="request-1",
        token_used=4,
        node_traces=[NodeTrace(node="writer", output_summary="RAG[[known]]")],
    )


def test_research_streams_writer_tokens_and_completion(
    monkeypatch: MonkeyPatch,
) -> None:
    monkeypatch.setattr(api, "get_writer_llm", lambda: object())
    monkeypatch.setattr(api, "run_agent", lambda _question, **_kwargs: _valid_state())

    response = client.post("/research", json={"question": "What is RAG?"})

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert '"type": "token"' in response.text
    assert '"content": "R"' in response.text
    assert '"type": "complete"' in response.text
    assert '"request_id": "request-1"' in response.text


def test_research_blocks_invalid_citations_with_422(
    monkeypatch: MonkeyPatch,
) -> None:
    monkeypatch.setattr(api, "get_writer_llm", lambda: object())
    invalid = _valid_state().model_copy(update={"citations_valid": False})
    monkeypatch.setattr(api, "run_agent", lambda _question, **_kwargs: invalid)

    response = client.post("/research", json={"question": "What is RAG?"})

    assert response.status_code == 422
    assert response.json()["detail"] == "草稿引用校验失败，已阻断"


def test_research_maps_invalid_parameters_to_400() -> None:
    response = client.post("/research", json={"question": "   "})

    assert response.status_code == 400
    assert response.json()["detail"] == "请求参数错误"


def test_research_complete_event_contains_documents(monkeypatch: MonkeyPatch) -> None:
    monkeypatch.setattr(api, "INDEX_DIR", Path("."))
    monkeypatch.setattr(api, "BM25_INDEX_PATH", Path("pyproject.toml"))
    class FakeRetriever:
        def retrieve(self, _question: str) -> list[Document]:
            return [_valid_state().documents[0]]

    monkeypatch.setattr(api, "get_retriever", lambda: FakeRetriever())
    monkeypatch.setattr(api, "get_writer_llm", lambda: object())

    def fake_run_agent(_question: str, **_kwargs: object) -> AgentState:
        return _valid_state()

    monkeypatch.setattr(api, "run_agent", fake_run_agent)
    response = client.post("/research", json={"question": "What is RAG?"})

    assert response.status_code == 200
    assert '"citations":' in response.text
    assert '"documents":' in response.text
    assert '"chunk_id": "known"' in response.text


def test_research_returns_400_when_local_index_is_missing(
    monkeypatch: MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(api, "INDEX_DIR", tmp_path / "missing")
    monkeypatch.setattr(api, "BM25_INDEX_PATH", tmp_path / "missing" / "bm25_index.pkl")
    response = client.post("/research", json={"question": "What is RAG?"})

    assert response.status_code == 400
    assert "本地索引未构建" in response.json()["detail"]


def test_research_returns_400_when_writer_is_not_configured(
    monkeypatch: MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(api, "INDEX_DIR", tmp_path)
    index_path = tmp_path / "bm25_index.pkl"
    index_path.write_bytes(b"placeholder")
    monkeypatch.setattr(api, "BM25_INDEX_PATH", index_path)
    class FakeRetriever:
        def retrieve(self, _question: str) -> list[Document]:
            return []

    monkeypatch.setattr(api, "get_retriever", lambda: FakeRetriever())
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("LLM_MODEL_WRITER", raising=False)
    monkeypatch.setattr(api, "_writer_instance", None)

    response = client.post("/research", json={"question": "What is RAG?"})

    assert response.status_code == 400
    assert "OPENAI_API_KEY" in response.json()["detail"]


def test_research_graph_strategy_uses_graph_retriever(
    monkeypatch: MonkeyPatch, tmp_path: Path
) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "kg_store.pkl").write_bytes(b"")
    (data_dir / "graph_triples.json").write_text("[]", encoding="utf-8")
    monkeypatch.setattr(api, "__file__", str(tmp_path / "src" / "api.py"))

    class FakeHybridRetriever:
        def all_records(self) -> list[dict[str, object]]:
            return [{"chunk_id": "graph-1", "text": "evidence", "source": "test"}]

        def retrieve(self, _question: str) -> list[object]:
            return []

    class FakeGraphRetriever:
        def __init__(self, _triples: object, _documents: object) -> None:
            pass

        def retrieve(self, _question: str) -> list[Document]:
            return [Document(chunk_id="graph-1", text="evidence", source="test", score=1.0)]

    captured: dict[str, object] = {}

    def fake_run_agent(_question: str, **kwargs: object) -> AgentState:
        captured.update(kwargs)
        return _valid_state()

    monkeypatch.setattr(api, "HybridRetriever", FakeHybridRetriever)
    monkeypatch.setattr(api, "get_retriever", lambda: FakeHybridRetriever())
    monkeypatch.setattr(api, "GraphRetriever", FakeGraphRetriever)
    monkeypatch.setattr(api, "get_writer_llm", lambda: object())
    monkeypatch.setattr(api, "run_agent", fake_run_agent)

    response = client.post("/research", json={"question": "关系问题", "strategy": "graph"})

    assert response.status_code == 200
    assert "retriever" in captured
    assert captured["retrieval_mode"] == "graph"


def test_research_graph_strategy_returns_400_when_kg_missing(
    monkeypatch: MonkeyPatch,
) -> None:
    def missing(_question: str, _strategy: str) -> None:
        raise HTTPException(status_code=400, detail="KG 未构建，请先运行 scripts/build_kg.py")

    monkeypatch.setattr(api, "_graph_documents", missing)

    response = client.post("/research", json={"question": "关系问题", "strategy": "graph"})

    assert response.status_code == 400
    assert response.json()["detail"] == "KG 未构建，请先运行 scripts/build_kg.py"


def test_research_rejects_unknown_strategy() -> None:
    response = client.post("/research", json={"question": "RAG", "strategy": "unknown"})

    assert response.status_code == 400
    assert response.json()["detail"] == "请求参数错误"
