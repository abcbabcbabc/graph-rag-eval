from src.retriever import RRF_K, HybridRetriever, reciprocal_rank_fusion, rrf_scores


def test_same_input_has_same_order() -> None:
    inputs = (["a", "b", "c"], ["c", "b", "a"])
    assert reciprocal_rank_fusion(*inputs) == reciprocal_rank_fusion(*inputs)


def test_scores_are_non_increasing_with_rank() -> None:
    scores = rrf_scores(["a", "b", "c"], [])
    assert scores["a"] >= scores["b"] >= scores["c"]
    assert scores["a"] == 1 / (RRF_K + 1)


def test_empty_results() -> None:
    assert reciprocal_rank_fusion([], []) == []
    assert rrf_scores([], []) == {}


def test_overlap_accumulates_scores() -> None:
    scores = rrf_scores(["shared", "vector-only"], ["bm25-only", "shared"])
    assert reciprocal_rank_fusion(["shared", "vector-only"], ["bm25-only", "shared"])[0] == "shared"
    assert scores["shared"] == 1 / (RRF_K + 1) + 1 / (RRF_K + 2)


def test_split_retrieval_matches_combined_retrieval() -> None:
    class Collection:
        def query(self, **_kwargs: object) -> dict[str, list[list[str]]]:
            return {"ids": [["v1", "shared"]]}

    class BM25:
        def get_scores(self, _tokens: list[str]) -> list[float]:
            return [0.8, 0.9]

    retriever = HybridRetriever.__new__(HybridRetriever)
    retriever._collection = Collection()
    retriever._bm25 = BM25()
    retriever._records = [
        {"chunk_id": "shared", "text": "s", "source": "x"},
        {"chunk_id": "v1", "text": "v", "source": "x"},
    ]
    combined = retriever.retrieve("q", top_k=2)
    expected_ids = reciprocal_rank_fusion(
        retriever.retrieve_vector("q", 2), retriever.retrieve_bm25("q", 2)
    )[:2]
    assert [record["chunk_id"] for record in combined] == expected_ids
