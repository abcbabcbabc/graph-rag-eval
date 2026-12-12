"""MCP server exposing Tavily web search.

The server is intentionally a thin MCP boundary.  The Tavily credential is
read only when the tool is called, so importing this module never requires a
secret and never performs network I/O.
"""

from __future__ import annotations

import os
from typing import Any

import httpx
from mcp.server.fastmcp import FastMCP
from pydantic import BaseModel, Field

TAVILY_ENDPOINT = "https://api.tavily.com/search"
DEFAULT_MAX_RESULTS = 5

mcp = FastMCP("graph-rag-web-search")


class TavilyResult(BaseModel):
    """One result returned by Tavily."""

    title: str = ""
    url: str = ""
    content: str = ""
    score: float = 0.0


class TavilySearchResponse(BaseModel):
    """Stable response shape used across the MCP boundary."""

    results: list[TavilyResult] = Field(default_factory=list)


@mcp.tool(name="web_search", description="Search the web with Tavily.")
async def web_search(query: str, max_results: int = DEFAULT_MAX_RESULTS) -> TavilySearchResponse:
    """Run a Tavily search using the environment-provided API key."""
    api_key = os.environ.get("TAVILY_API_KEY", "")
    if not api_key:
        return TavilySearchResponse()
    bounded_max_results = max(1, min(max_results, 20))
    payload: dict[str, Any] = {
        "api_key": api_key,
        "query": query,
        "max_results": bounded_max_results,
        "search_depth": "advanced",
        "include_answer": False,
    }
    async with httpx.AsyncClient(timeout=10.0) as client:
        response = await client.post(TAVILY_ENDPOINT, json=payload)
        response.raise_for_status()
        data = response.json()
    raw_results = data.get("results", [])
    return TavilySearchResponse(
        results=[
            TavilyResult(
                title=str(item.get("title", "")),
                url=str(item.get("url", "")),
                content=str(item.get("content", "")),
                score=float(item.get("score", 0.0)),
            )
            for item in raw_results
            if isinstance(item, dict)
        ]
    )


if __name__ == "__main__":
    mcp.run()
