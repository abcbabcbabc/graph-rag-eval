from __future__ import annotations

from eval.judge import JudgeResult, JudgeScores
from scripts.trial_run import build_csv_row, quality_gate_triggered, stratify_questions


def test_stratify_questions_gives_each_topic_a_slot() -> None:
    records = [
        {"question": "a", "topic": "z"},
        {"question": "b", "topic": "z"},
        {"question": "c", "topic": "a"},
        {"question": "d", "topic": "b"},
    ]
    selected = stratify_questions(records, limit=3)
    assert {item["topic"] for item in selected} == {"a", "b", "z"}


def test_build_csv_row_contains_scores_and_counts() -> None:
    judge = JudgeResult(
        scores=JudgeScores(faithfulness=4, relevance=3, citation_precision=5), model="qwen-max"
    )
    row = build_csv_row(
        baseline="hybrid",
        question_id="q1",
        question="问题",
        token_used=12,
        llm_calls=2,
        latency_ms=4.5678,
        judge=judge,
        citations_count=1,
        citations_valid=True,
        fallback=False,
    )
    assert row["faithfulness"] == 4
    assert row["citation_precision"] == 5
    assert row["latency_ms"] == 4.568
    assert row["llm_calls"] == 2


def test_quality_gate_triggers_above_half_zero_valid_citations() -> None:
    rows = [
        {"baseline": "vector", "citations_count": 0, "citations_valid": False},
        {"baseline": "vector", "citations_count": 0, "citations_valid": False},
        {"baseline": "vector", "citations_count": 1, "citations_valid": True},
    ]
    assert quality_gate_triggered(rows, "vector") is True
    assert quality_gate_triggered(rows, "bm25") is False
