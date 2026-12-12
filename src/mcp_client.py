"""MCP client for the web-search tool with bounded failure handling."""

from __future__ import annotations

import asyncio
import os
import sys
from collections.abc import Awaitable, Callable
from datetime import timedelta
from typing import Any

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from pydantic import BaseModel, Field

from .models import Document

MCP_TIMEOUT_SECONDS = 10.0
ToolCaller = Callable[[str, int], Awaitable[Any]]


class MCPSearchResult(BaseModel):
    """Search documents and an explicit operational status marker."""

    documents: list[Document] = Field(default_factory=list)
    status: str = "ok"
    error: str = ""


class MCPWebSearchClient:
    """Call the local MCP server over stdio, or an injected caller in tests."""

    def __init__(
        self,
        caller: ToolCaller | None = None,
        timeout_seconds: float = MCP_TIMEOUT_SECONDS,
        server_cwd: str | None = None,
    ) -> None:
        self._caller = caller
        self.timeout_seconds = timeout_seconds
        self.server_cwd = server_cwd

    async def _call_stdio(self, query: str, max_results: int) -> Any:
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "src.mcp_server"],
            env={"TAVILY_API_KEY": os.environ.get("TAVILY_API_KEY", "")},
            cwd=self.server_cwd,
        )
        async with (
            stdio_client(params) as (read_stream, write_stream),
            ClientSession(read_stream, write_stream) as session,
        ):
            await session.initialize()
            return await session.call_tool(
                "web_search",
                {"query": query, "max_results": max_results},
                read_timeout_seconds=timedelta(seconds=self.timeout_seconds),
            )

    async def search_async(self, query: str, max_results: int = 5) -> MCPSearchResult:
        """Call MCP and degrade timeout or transport failures to empty results."""
        caller = self._caller or self._call_stdio
        try:
            raw = await asyncio.wait_for(caller(query, max_results), self.timeout_seconds)
            return self._parse_response(raw)
        except TimeoutError:
            return MCPSearchResult(status="timeout", error="MCP web search timed out")
        except Exception as error:  # transport and remote tool failures are recoverable
            return MCPSearchResult(status="error", error=f"MCP web search failed: {error}")

    def search(self, query: str, max_results: int = 5) -> MCPSearchResult:
        """Synchronous adapter used by the synchronous LangGraph node."""
        return asyncio.run(self.search_async(query, max_results))

    @staticmethod
    def _parse_response(raw: Any) -> MCPSearchResult:
        if isinstance(raw, MCPSearchResult):
            return raw
        if isinstance(raw, dict):
            return MCPWebSearchClient._from_payload(raw)
        structured = getattr(raw, "structuredContent", None)
        if structured:
            return MCPWebSearchClient._from_payload(structured)
        content = getattr(raw, "content", [])
        for item in content:
            text = getattr(item, "text", None)
            if text:
                try:
                    return MCPWebSearchClient._from_payload_json(text)
                except ValueError:
                    continue
        return MCPSearchResult(status="error", error="MCP response had no structured results")

    @staticmethod
    def _from_payload(payload: Any) -> MCPSearchResult:
        if "documents" in payload or "status" in payload:
            return MCPSearchResult.model_validate(payload)
        results = payload.get("results") if isinstance(payload, dict) else None
        if not isinstance(results, list):
            return MCPSearchResult(status="error", error="MCP response had no results")
        documents = [
            Document(
                chunk_id=f"web-{index}",
                text=str(item.get("content", "")),
                source=str(item.get("url", "")),
                score=float(item.get("score", 0.0)),
            )
            for index, item in enumerate(results, start=1)
            if isinstance(item, dict)
        ]
        return MCPSearchResult(documents=documents)

    @staticmethod
    def _from_payload_json(text: str) -> MCPSearchResult:
        import json

        return MCPWebSearchClient._from_payload(json.loads(text))


def search_web(query: str, max_results: int = 5) -> MCPSearchResult:
    """Convenience entry point for callers that do not need a client object."""
    return MCPWebSearchClient().search(query, max_results)
