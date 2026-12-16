import asyncio

from _pytest.monkeypatch import MonkeyPatch

from src.mcp_client import MCPSearchResult, MCPWebSearchClient
from src.mcp_server import TavilySearchResponse, web_search


def test_web_search_tool_calls_tavily_with_schema(monkeypatch: MonkeyPatch) -> None:
    class Response:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, list[dict[str, object]]]:
            return {"results": [{"title": "T", "url": "https://example.test", "content": "C"}]}

    class Client:
        def __init__(self, **kwargs: object) -> None:
            self.kwargs = kwargs

        async def __aenter__(self) -> "Client":
            return self

        async def __aexit__(self, *args: object) -> None:
            return None

        async def post(self, _url: str, *, json: dict[str, object]) -> Response:
            assert json["query"] == "MCP"
            assert json["max_results"] == 2
            return Response()

    monkeypatch.setenv("TAVILY_API_KEY", "test-key")
    monkeypatch.setattr("src.mcp_server.httpx.AsyncClient", Client)
    result = asyncio.run(web_search("MCP", 2))
    assert isinstance(result, TavilySearchResponse)
    assert result.results[0].url == "https://example.test"


def test_mcp_client_timeout_degrades_to_empty_result() -> None:
    async def slow_caller(_query: str, _max_results: int) -> MCPSearchResult:
        await asyncio.sleep(0.05)
        return MCPSearchResult()

    result = MCPWebSearchClient(caller=slow_caller, timeout_seconds=0.001).search("slow")
    assert result.documents == []
    assert result.status == "timeout"


def test_mcp_client_failure_degrades_to_empty_result() -> None:
    async def failing_caller(_query: str, _max_results: int) -> MCPSearchResult:
        raise RuntimeError("transport unavailable")

    result = MCPWebSearchClient(caller=failing_caller).search("failure")
    assert result.documents == []
    assert result.status == "error"
    assert "transport unavailable" in result.error


def test_mcp_client_parses_successful_tool_payload() -> None:
    async def successful_caller(_query: str, _max_results: int) -> dict[str, object]:
        return {"results": [{"url": "https://example.test", "content": "evidence", "score": 0.8}]}

    result = MCPWebSearchClient(caller=successful_caller).search("success")
    assert result.status == "ok"
    assert result.documents[0].chunk_id == "web-1"
