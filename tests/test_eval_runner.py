from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from _pytest.monkeypatch import MonkeyPatch

from eval import eval_runner
from eval.judge import JudgeResult, JudgeScores
from src.llm import FALLBACK_ANSWER


def test_mock_report_has_cited_ids_and_writer_output_cost(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    report = tmp_path / "report.csv"
    monkeypatch.setattr(eval_runner, "REPORT_PATH", report)
    monkeypatch.setenv("WRITER_INPUT_PRICE_PER_1K", "1")
    monkeypatch.setenv("WRITER_OUTPUT_PRICE_PER_1K", "2")
    monkeypatch.setenv("JUDGE_INPUT_PRICE_PER_1K", "0")
    monkeypatch.setenv("JUDGE_OUTPUT_PRICE_PER_1K", "0")
    eval_runner.run_evaluation(limit=1, repeats=1, mock=True)
    with report.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert "cited_chunk_ids" in rows[0]
    assert any(row["baseline"] != "zero_retrieval" and row["cited_chunk_ids"] for row in rows)
    assert any(float(row["query_cost"]) > 0 for row in rows if row["baseline"] != "zero_retrieval")


def test_zero_retrieval_is_direct_answer_without_fallback(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    report = tmp_path / "report.csv"
    monkeypatch.setattr(eval_runner, "REPORT_PATH", report)
    captured: list[dict[str, Any]] = []

    def fake_judge(
        question: str,
        answer: str,
        documents: list[dict[str, Any]],
        citations: list[dict[str, Any]],
        *,
        mock: bool = False,
    ) -> JudgeResult:
        del question, mock
        captured.append({
            "answer": answer,
            "documents": documents,
            "citations": citations,
        })
        return JudgeResult(
            scores=JudgeScores(
                faithfulness=4, relevance=4, citation_precision=4
            ),
            model="stub-judge",
        )

    monkeypatch.setattr(eval_runner, "judge_answer", fake_judge)
    eval_runner.run_evaluation(limit=1, repeats=1, mock=True)
    with report.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    zero = next(row for row in rows if row["baseline"] == "zero_retrieval")
    assert zero["cited_chunk_ids"] == ""
    assert zero["trace"] == "[]"
    assert zero["token_used"] != "0"
    zero_judge_call = captured[0]
    assert zero_judge_call["answer"] != ""
    assert zero_judge_call["answer"] != FALLBACK_ANSWER
    assert zero_judge_call["documents"] == []
    assert zero_judge_call["citations"] == []
