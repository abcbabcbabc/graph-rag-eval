"""Deterministic hybrid retrieval and reciprocal-rank fusion."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import chromadb
import jieba
from rank_bm25 import BM25Okapi

RRF_K = 60


def rrf_scores(
    vector_results: list[str], bm25_results: list[str], k: int = RRF_K
) -> dict[str, float]:
    """Return deterministic RRF scores for two ranked document-id lists."""
    if k <= 0:
        raise ValueError("k must be positive")
    scores: dict[str, float] = {}
    for ranked_ids in (vector_results, bm25_results):
        for rank, doc_id in enumerate(ranked_ids, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return scores


def reciprocal_rank_fusion(
    vector_results: list[str], bm25_results: list[str], k: int = RRF_K
) -> list[str]:
    """Fuse two ranked lists using deterministic RRF scores and tie-breaking."""
    scores = rrf_scores(vector_results, bm25_results, k)
    first_seen: dict[str, int] = {}
    for position, doc_id in enumerate(vector_results + bm25_results):
        first_seen.setdefault(doc_id, position)
    return sorted(scores, key=lambda doc_id: (-scores[doc_id], first_seen[doc_id], doc_id))


rrf_fuse = reciprocal_rank_fusion


class HybridRetriever:
    """Query Chroma and BM25, then combine their ranked document IDs with RRF."""

    def __init__(
        self,
        chroma_path: str = "./chroma_db",
        bm25_path: Path = Path("./chroma_db/bm25_index.pkl"),
        collection_name: str = "documents",
    ) -> None:
        self._client: Any = chromadb.PersistentClient(path=chroma_path)
        self._collection: Any = self._client.get_collection(name=collection_name)
        with bm25_path.open("rb") as handle:
            payload: dict[str, Any] = pickle.load(handle)
        self._bm25: BM25Okapi = payload["index"]
        self._records: list[dict[str, str]] = payload["records"]

    def retrieve(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        """Return fused records with their deterministic RRF scores."""
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        vector_ids = self.retrieve_vector(query, top_k)
        bm25_ids = self.retrieve_bm25(query, top_k)
        fused_ids = reciprocal_rank_fusion(vector_ids, bm25_ids)
        scores = rrf_scores(vector_ids, bm25_ids)
        records_by_id = {record["chunk_id"]: record for record in self._records}
        return [
            {**records_by_id[doc_id], "score": scores[doc_id]}
            for doc_id in fused_ids[:top_k]
            if doc_id in records_by_id
        ]

    def retrieve_vector(self, query: str, top_k: int = 5) -> list[str]:
        """Return the ranked document IDs from Chroma vector search."""
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        vector_response: dict[str, Any] = self._collection.query(
            query_texts=[query], n_results=top_k
        )
        return list(vector_response.get("ids", [[]])[0])

    def retrieve_bm25(self, query: str, top_k: int = 5) -> list[str]:
        """Return the ranked document IDs from BM25 search."""
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        bm25_scores = self._bm25.get_scores(list(jieba.cut(query)))
        bm25_order = sorted(
            range(len(bm25_scores)),
            key=lambda index: (-float(bm25_scores[index]), self._records[index]["chunk_id"]),
        )[:top_k]
        return [self._records[index]["chunk_id"] for index in bm25_order]

    def records_for_ids(self, chunk_ids: list[str]) -> list[dict[str, Any]]:
        """Return stored records in the order requested by chunk IDs."""
        records_by_id = {record["chunk_id"]: record for record in self._records}
        return [records_by_id[chunk_id] for chunk_id in chunk_ids if chunk_id in records_by_id]

    def all_records(self) -> list[dict[str, Any]]:
        """Return a copy of every indexed record in index order."""
        return [dict(record) for record in self._records]
