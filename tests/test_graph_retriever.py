from eval.eval_runner import _mock_graph
from src.graph_retriever import GraphRetrievalError, GraphRetriever, fuse_graph_and_vector
from src.models import Document, Triple


def _docs() -> list[Document]:
    return [
        Document(chunk_id="c1", text="A connects B", source="a"),
        Document(chunk_id="c2", text="B connects C", source="b"),
    ]


def test_entity_linking_failure_and_empty_graph() -> None:
    retriever = GraphRetriever([], _docs())
    assert retriever.retrieve("unknown entity") == []


def test_two_hop_expansion_returns_source_chunks() -> None:
    retriever = GraphRetriever(
        [
            Triple(subject="A", predicate="relates", object="B", source_chunk_id="c1"),
            Triple(subject="B", predicate="relates", object="C", source_chunk_id="c2"),
        ],
        _docs(),
    )
    assert [doc.chunk_id for doc in retriever.retrieve("How does A relate to C?")] == ["c1", "c2"]


def test_unknown_source_chunk_is_rejected() -> None:
    try:
        GraphRetriever(
            [Triple(subject="A", predicate="relates", object="B", source_chunk_id="missing")],
            _docs(),
        )
    except GraphRetrievalError as error:
        assert "missing" in str(error)
    else:
        raise AssertionError("expected invalid graph evidence to be rejected")


def test_graph_and_vector_fusion_is_deterministic() -> None:
    docs = _docs()
    fused = fuse_graph_and_vector([docs[1]], docs)
    assert [doc.chunk_id for doc in fused] == ["c2", "c1"]
    assert [doc.chunk_id for doc in fused] != [doc.chunk_id for doc in docs]


def test_vector_documents_win_equal_rank_fusion_ties() -> None:
    graph = [Document(chunk_id="graph", text="graph", source="g")]
    vector = [Document(chunk_id="vector", text="vector", source="v")]
    assert [doc.chunk_id for doc in fuse_graph_and_vector(graph, vector, top_k=1)] == ["vector"]


def test_empty_graph_preserves_vector_order() -> None:
    vector = _docs()
    assert [doc.chunk_id for doc in fuse_graph_and_vector([], vector)] == ["c1", "c2"]


def test_entity_linking_uses_chinese_word_boundaries() -> None:
    docs = [Document(chunk_id="c1", text="检索证据", source="a")]
    retriever = GraphRetriever(
        [Triple(subject="向量检索", predicate="支持", object="RAG", source_chunk_id="c1")],
        docs,
    )
    assert retriever.link_entities("向量检索如何支持 RAG") == ["RAG", "向量检索"]


def test_mock_graph_triple_source_chunk_is_legal() -> None:
    graph_documents, triples = _mock_graph("什么是 AI Agent？")
    assert {triple.source_chunk_id for triple in triples} <= {
        document.chunk_id for document in graph_documents
    }
