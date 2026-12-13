"""NetworkX knowledge-graph storage and deterministic JSON export."""

from __future__ import annotations

import json
import pickle
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import networkx as nx

from .models import Triple

DEFAULT_STORE_PATH = Path("data/kg_store.pkl")
DEFAULT_TRIPLES_PATH = Path("data/graph_triples.json")


class KnowledgeGraphStore:
    """A persisted directed graph with canonical entity aliases."""

    def __init__(
        self, graph: nx.MultiDiGraph, triples: list[Triple], aliases: dict[str, str]
    ) -> None:
        self.graph = graph
        self.triples = triples
        self.aliases = aliases

    @classmethod
    def from_triples(cls, triples: Iterable[Triple | dict[str, Any]]) -> KnowledgeGraphStore:
        parsed = [
            item if isinstance(item, Triple) else Triple.model_validate(item) for item in triples
        ]
        graph = nx.MultiDiGraph()
        aliases: dict[str, str] = {}
        for triple in parsed:
            graph.add_edge(
                triple.subject,
                triple.object,
                predicate=triple.predicate,
                source_chunk_id=triple.source_chunk_id,
            )
            aliases.setdefault(triple.subject.casefold(), triple.subject)
            aliases.setdefault(triple.object.casefold(), triple.object)
        return cls(graph, parsed, aliases)

    def lookup_alias(self, name: str) -> str | None:
        return self.aliases.get(name.casefold())

    def save(self, path: Path = DEFAULT_STORE_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as handle:
            pickle.dump(self, handle)

    @classmethod
    def load(cls, path: Path = DEFAULT_STORE_PATH) -> KnowledgeGraphStore:
        with path.open("rb") as handle:
            value = pickle.load(handle)
        if not isinstance(value, cls):
            raise ValueError("invalid knowledge graph store")
        return value

    def write_triples_json(self, path: Path = DEFAULT_TRIPLES_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                [triple.model_dump() for triple in self.triples], ensure_ascii=False, indent=2
            ),
            encoding="utf-8",
        )


def build_graph_from_triples(
    triples: Iterable[Triple | dict[str, Any]], path: Path = DEFAULT_STORE_PATH
) -> KnowledgeGraphStore:
    store = KnowledgeGraphStore.from_triples(triples)
    store.save(path)
    return store


def load_graph(path: Path = DEFAULT_STORE_PATH) -> KnowledgeGraphStore:
    return KnowledgeGraphStore.load(path)


def export_graph_triples(
    triples: Iterable[Triple | dict[str, Any]], path: Path = DEFAULT_TRIPLES_PATH
) -> None:
    KnowledgeGraphStore.from_triples(triples).write_triples_json(path)
