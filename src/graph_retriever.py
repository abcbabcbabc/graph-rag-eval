"""Deterministic entity-linked graph retrieval without LLM calls."""

from __future__ import annotations

import re
from collections import defaultdict, deque
from collections.abc import Iterable

from .models import Document, Triple
from .retriever import reciprocal_rank_fusion


class GraphRetrievalError(ValueError):
    """Graph evidence cannot be traced to an ingested chunk."""


class GraphRetriever:
    """Perform exact lexical entity linking and bounded one/two-hop expansion."""

    def __init__(
        self,
        triples: Iterable[Triple | dict[str, object]],
        documents: Iterable[Document | dict[str, object]],
    ) -> None:
        self.triples = [
            item if isinstance(item, Triple) else Triple.model_validate(item) for item in triples
        ]
        parsed_documents = [
            item if isinstance(item, Document) else Document.model_validate(item)
            for item in documents
        ]
        self.documents = {document.chunk_id: document for document in parsed_documents}
        missing = sorted({item.source_chunk_id for item in self.triples} - set(self.documents))
        if missing:
            raise GraphRetrievalError(
                "graph triple references unknown source_chunk_id: " + ", ".join(missing)
            )
        self._adjacency: dict[str, list[tuple[str, Triple]]] = defaultdict(list)
        for item in self.triples:
            self._adjacency[item.subject].append((item.object, item))
            self._adjacency[item.object].append((item.subject, item))
        for edges in self._adjacency.values():
            edges.sort(key=lambda pair: (pair[0], pair[1].predicate, pair[1].source_chunk_id))

    @staticmethod
    def _terms(text: str) -> set[str]:
        return {term.casefold() for term in re.findall(r"[\w\u4e00-\u9fff]+", text) if term}

    def link_entities(self, question: str) -> list[str]:
        question_terms = self._terms(question)
        return [
            entity
            for entity in sorted(self._adjacency)
            if entity.casefold() in question.casefold()
            or bool(self._terms(entity) & question_terms)
        ]

    def retrieve(self, question: str, top_k: int = 5, max_hops: int = 2) -> list[Document]:
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        if max_hops < 1 or max_hops > 2:
            raise ValueError("max_hops must be between 1 and 2")
        linked = self.link_entities(question)
        if not linked:
            return []
        queue: deque[tuple[str, int]] = deque((entity, 0) for entity in linked)
        seen_nodes = set(linked)
        evidence: dict[str, int] = {}
        while queue:
            node, hop = queue.popleft()
            if hop >= max_hops:
                continue
            for neighbour, item in self._adjacency.get(node, []):
                evidence[item.source_chunk_id] = min(
                    evidence.get(item.source_chunk_id, max_hops + 1), hop + 1
                )
                if neighbour not in seen_nodes:
                    seen_nodes.add(neighbour)
                    queue.append((neighbour, hop + 1))
        ranked = sorted(
            evidence,
            key=lambda chunk_id: (evidence[chunk_id], -self.documents[chunk_id].score, chunk_id),
        )
        return [
            self.documents[chunk_id].model_copy(update={"score": 1.0 / (1 + evidence[chunk_id])})
            for chunk_id in ranked[:top_k]
        ]


def fuse_graph_and_vector(
    graph_documents: list[Document], vector_documents: list[Document], top_k: int = 5
) -> list[Document]:
    """Fuse graph and vector evidence with deterministic reciprocal-rank fusion."""
    order = reciprocal_rank_fusion(
        [document.chunk_id for document in graph_documents],
        [document.chunk_id for document in vector_documents],
    )
    by_id = {document.chunk_id: document for document in [*graph_documents, *vector_documents]}
    return [by_id[chunk_id] for chunk_id in order[:top_k] if chunk_id in by_id]
