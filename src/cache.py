"""SQLite query cache keyed by normalized question hashes."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any


def normalize_question(question: str) -> str:
    return " ".join(question.strip().casefold().split())


def question_key(
    question: str,
    retrieval_mode: str = "hybrid",
    top_k: int = 5,
    chunk_size: int = 512,
) -> str:
    """Build a stable key from the normalized question and retrieval settings."""
    fingerprint = json.dumps(
        {
            "retrieval_mode": retrieval_mode,
            "top_k": top_k,
            "chunk_size": chunk_size,
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    payload = f"{normalize_question(question)}\n{fingerprint}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class QueryCache:
    def __init__(self, path: str | Path = "cache.sqlite3") -> None:
        self.path = str(path)
        with sqlite3.connect(self.path) as connection:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS query_cache "
                "(key TEXT PRIMARY KEY, value TEXT NOT NULL)"
            )

    def get(
        self,
        question: str,
        retrieval_mode: str = "hybrid",
        top_k: int = 5,
        chunk_size: int = 512,
    ) -> dict[str, Any] | None:
        with sqlite3.connect(self.path) as connection:
            row = connection.execute(
                "SELECT value FROM query_cache WHERE key = ?",
                (question_key(question, retrieval_mode, top_k, chunk_size),),
            ).fetchone()
        return json.loads(row[0]) if row else None

    def set(
        self,
        question: str,
        value: dict[str, Any],
        retrieval_mode: str = "hybrid",
        top_k: int = 5,
        chunk_size: int = 512,
    ) -> None:
        encoded = json.dumps(value, ensure_ascii=False)
        with sqlite3.connect(self.path) as connection:
            connection.execute(
                "INSERT OR REPLACE INTO query_cache(key, value) VALUES (?, ?)",
                (question_key(question, retrieval_mode, top_k, chunk_size), encoded),
            )


SQLiteQueryCache = QueryCache
