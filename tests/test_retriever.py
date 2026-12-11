from src.retriever import RRF_K, reciprocal_rank_fusion, rrf_scores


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
