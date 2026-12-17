from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from _pytest.monkeypatch import MonkeyPatch

from eval import eval_runner
from eval.judge import JudgeResult, JudgeScores, judge_answer
from src.llm import FALLBACK_ANSWER


def test_chunk_key_is_path_independent() -> None:
    assert (
        eval_runner.chunk_key("01_agent_basics-000000-1d1a04022da9c84a") == "01_agent_basics-000000"
    )
    assert eval_runner.chunk_key("01_agent_basics-000000") == "01_agent_basics-000000"
    assert eval_runner.chunk_key("") == ""
    assert eval_runner.chunk_key("invalid-id") == "invalid-id"


def test_citation_recall_matches_across_environment_hashes() -> None:
    assert (
        eval_runner.calculate_citation_recall(
            ["01_agent_basics-000000-662765b554e28da1"],
            ["01_agent_basics-000000-1d1a04022da9c84a"],
        )
        == 1.0
    )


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
        captured.append(
            {
                "answer": answer,
                "documents": documents,
                "citations": citations,
            }
        )
        return JudgeResult(
            scores=JudgeScores(faithfulness=4, relevance=4, citation_precision=4),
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


def test_failed_judge_is_written_and_does_not_stop_run(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    report = tmp_path / "report.csv"
    monkeypatch.setattr(eval_runner, "REPORT_PATH", report)
    original = judge_answer
    calls = 0

    def flaky(*args: Any, **kwargs: Any) -> JudgeResult:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise ValueError("judge failed once")
        return original(*args, **kwargs)

    monkeypatch.setattr("eval.eval_runner.judge_answer", flaky)
    eval_runner.run_evaluation(limit=1, repeats=1, mock=True)
    with report.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 5
    assert sum(row["status"] == "failed" for row in rows) == 1
    assert all(row["error"] for row in rows if row["status"] == "failed")


def test_resume_skips_ok_and_retries_failed_without_duplicates(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    report = tmp_path / "report.csv"
    monkeypatch.setattr(eval_runner, "REPORT_PATH", report)
    original = judge_answer
    failed_once = False

    def flaky(*args: Any, **kwargs: Any) -> JudgeResult:
        nonlocal failed_once
        if not failed_once:
            failed_once = True
            raise ValueError("retry me")
        return original(*args, **kwargs)

    monkeypatch.setattr("eval.eval_runner.judge_answer", flaky)
    eval_runner.run_evaluation(limit=1, repeats=1, mock=True)
    eval_runner.run_evaluation(limit=1, repeats=1, mock=True, resume=True)
    with report.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    keys = [(row["question"], row["baseline"], row["repeat"]) for row in rows]
    assert len(rows) == 5
    assert len(keys) == len(set(keys))
    assert all(row["status"] == "ok" for row in rows)


def test_report_is_written_incrementally(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    report = tmp_path / "report.csv"
    monkeypatch.setattr(eval_runner, "REPORT_PATH", report)
    observed: list[int] = []
    original = eval_runner._append_row

    def observing(row: dict[str, Any]) -> None:
        original(row)
        with report.open(encoding="utf-8") as handle:
            observed.append(sum(1 for _ in handle))

    monkeypatch.setattr(eval_runner, "_append_row", observing)
    eval_runner.run_evaluation(limit=1, repeats=1, mock=True)
    assert observed[0] == 2
