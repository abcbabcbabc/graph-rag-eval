import json
from pathlib import Path

import pytest

from src.kg_extract import extract_triples
from src.kg_store import KnowledgeGraphStore, build_graph_from_triples, load_graph
from src.models import Document, Triple


def test_triple_validation_and_json_export(tmp_path: Path) -> None:
    triple = Triple(subject="Agent", predicate="uses", object="RAG", source_chunk_id="c1")
    assert Triple.model_validate(triple.model_dump()) == triple
    store = build_graph_from_triples([triple], tmp_path / "kg.pkl")
    output = tmp_path / "graph_triples.json"
    store.write_triples_json(output)
    assert Triple.model_validate(json.loads(output.read_text(encoding="utf-8"))[0]) == triple


def test_extraction_cache_avoids_second_llm_call(tmp_path: Path) -> None:
    calls = 0

    def llm(_prompt: str) -> str:
        nonlocal calls
        calls += 1
        return '[{"subject":"A","predicate":"relates","object":"B"}]'

    document = Document(chunk_id="chunk-1", text="A relates to B", source="test")
    first = extract_triples([document], llm, tmp_path)
    second = extract_triples([document], llm, tmp_path)
    assert first == second
    assert calls == 1


def test_empty_documents_do_not_call_llm(tmp_path: Path) -> None:
    def fail(_prompt: str) -> str:
        pytest.fail("LLM should not be called")

    assert extract_triples([], fail, tmp_path) == []


def test_alias_lookup_and_persistence(tmp_path: Path) -> None:
    store = KnowledgeGraphStore.from_triples(
        [Triple(subject="OpenAI", predicate="creates", object="Agents", source_chunk_id="c1")]
    )
    assert store.lookup_alias("openai") == "OpenAI"
    path = tmp_path / "kg.pkl"
    store.save(path)
    loaded = load_graph(path)
    assert loaded.lookup_alias("AGENTS") == "Agents"
