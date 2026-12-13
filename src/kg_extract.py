"""Offline LLM-assisted knowledge-graph extraction with chunk-level caching."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from .models import Document, Triple

DEFAULT_CACHE_DIR = Path("kg_cache")
PROMPT_ENV = "KG_EXTRACTION_PROMPT"


def _prompt(document: Document) -> str:
    template = os.getenv(PROMPT_ENV, "Extract subject, predicate, object triples as JSON.")
    return f"{template}\nchunk_id: {document.chunk_id}\ntext:\n{document.text}"


def _cache_path(cache_dir: Path, chunk_id: str) -> Path:
    digest = hashlib.sha256(chunk_id.encode("utf-8")).hexdigest()
    return cache_dir / f"{digest}.json"


def _call_llm(llm: Callable[[str], str] | Any, prompt: str) -> str:
    if callable(llm):
        return str(llm(prompt))
    generate = getattr(llm, "generate", None)
    if callable(generate):
        return str(generate(prompt))
    raise TypeError("llm must be callable or provide generate(prompt)")


def _parse_response(raw: str, chunk_id: str) -> list[Triple]:
    text = raw.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    payload: Any = json.loads(text)
    if isinstance(payload, dict):
        payload = payload.get("triples", [payload])
    if not isinstance(payload, list):
        raise ValueError("LLM extraction response must be a JSON list")
    result: list[Triple] = []
    for item in payload:
        if not isinstance(item, dict):
            raise ValueError("each extracted triple must be an object")
        value = dict(item)
        value["source_chunk_id"] = chunk_id
        result.append(Triple.model_validate(value))
    return result


def extract_triples(
    documents: Iterable[Document | dict[str, Any]],
    llm: Callable[[str], str] | Any,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> list[Triple]:
    """Extract triples, using one JSON cache entry per chunk ID hash."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    triples: list[Triple] = []
    for item in documents:
        document = item if isinstance(item, Document) else Document.model_validate(item)
        path = _cache_path(cache_dir, document.chunk_id)
        if path.exists():
            cached: Any = json.loads(path.read_text(encoding="utf-8"))
            triples.extend(Triple.model_validate(value) for value in cached)
            continue
        extracted = _parse_response(_call_llm(llm, _prompt(document)), document.chunk_id)
        path.write_text(
            json.dumps([value.model_dump() for value in extracted], ensure_ascii=False),
            encoding="utf-8",
        )
        triples.extend(extracted)
    return triples
