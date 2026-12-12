from fastapi.testclient import TestClient

from src import api
from src.models import AgentState, Citation, Document, NodeTrace

client = TestClient(api.app)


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


def test_research_streams_writer_tokens_and_completion(monkeypatch) -> None:
    monkeypatch.setattr(api, "run_agent", lambda _question: _valid_state())

    response = client.post("/research", json={"question": "What is RAG?"})

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert '"type": "token"' in response.text
    assert '"content": "R"' in response.text
    assert '"type": "complete"' in response.text
    assert '"request_id": "request-1"' in response.text


def test_research_blocks_invalid_citations_with_422(monkeypatch) -> None:
    invalid = _valid_state().model_copy(update={"citations_valid": False})
    monkeypatch.setattr(api, "run_agent", lambda _question: invalid)

    response = client.post("/research", json={"question": "What is RAG?"})

    assert response.status_code == 422
    assert response.json()["detail"] == "草稿引用校验失败，已阻断"


def test_research_maps_invalid_parameters_to_400() -> None:
    response = client.post("/research", json={"question": "   "})

    assert response.status_code == 400
    assert response.json()["detail"] == "请求参数错误"
