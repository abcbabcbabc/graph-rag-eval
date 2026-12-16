"""Run a small, real-LLM evaluation trial and estimate the full evaluation cost."""

from __future__ import annotations

import csv
import json
import os
import sys
import time
import uuid
from collections import defaultdict
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, cast

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("NO_PROXY", "dashscope.aliyuncs.com,api.deepseek.com")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

from eval.eval_runner import BASELINES, _documents, _load_real_graph  # noqa: E402
from eval.judge import JudgeResult, judge_answer  # noqa: E402
from src.agent import run_agent  # noqa: E402
from src.graph_retriever import fuse_graph_and_vector  # noqa: E402
from src.llm import LLMClient  # noqa: E402
from src.models import Document  # noqa: E402
from src.retriever import HybridRetriever  # noqa: E402

GOLDEN_PATH = ROOT / "eval" / "golden_qa.json"
REPORT_PATH = ROOT / "scripts" / "trial_report.csv"
TRIAL_SIZE = 10
FULL_QUESTION_COUNT = 40
FULL_REPEATS = 3
JUDGE_CALLS_PER_RUN = 1
CSV_FIELDS = (
    "request_id",
    "baseline",
    "question_id",
    "question",
    "token_used",
    "llm_calls",
    "latency_ms",
    "faithfulness",
    "relevance",
    "citation_precision",
    "citations_count",
    "citations_valid",
    "fallback",
    "judge_error",
)


def _topic(record: dict[str, Any]) -> str:
    explicit = record.get("topic")
    if explicit:
        return str(explicit)
    question = str(record.get("question", "")).casefold()
    buckets = (
        ("retrieval", ("检索", "bm25", "向量", "rrf")),
        ("evaluation", ("评估", "评测", "faithfulness", "citation")),
        ("orchestration", ("agent", "planner", "critic", "工具", "tool")),
        ("rag", ("rag", "知识库", "证据")),
    )
    for name, terms in buckets:
        if any(term.casefold() in question for term in terms):
            return name
    return "general"


def stratify_questions(
    records: Iterable[dict[str, Any]], limit: int = TRIAL_SIZE
) -> list[dict[str, Any]]:
    """Select at most ``limit`` records by topic, giving every topic one slot first."""
    if limit <= 0:
        return []
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        groups[_topic(record)].append(record)
    selected: list[dict[str, Any]] = []
    topics = sorted(groups)
    for topic in topics:
        if len(selected) == limit:
            break
        selected.append(groups[topic].pop(0))
    while len(selected) < limit:
        added = False
        for topic in topics:
            if groups[topic] and len(selected) < limit:
                selected.append(groups[topic].pop(0))
                added = True
        if not added:
            break
    return selected


def build_csv_row(
    *,
    baseline: str,
    question_id: str,
    question: str,
    token_used: int,
    llm_calls: int,
    latency_ms: float,
    judge: JudgeResult | None,
    citations_count: int,
    citations_valid: bool,
    fallback: bool,
    judge_error: str = "",
    request_id: str = "",
) -> dict[str, object]:
    """Build one stable, CSV-serialisable trial row."""
    scores = judge.scores if judge is not None else None
    return {
        "request_id": request_id or str(uuid.uuid4()),
        "baseline": baseline,
        "question_id": question_id,
        "question": question,
        "token_used": token_used,
        "llm_calls": llm_calls,
        "latency_ms": round(latency_ms, 3),
        "faithfulness": scores.faithfulness if scores else "",
        "relevance": scores.relevance if scores else "",
        "citation_precision": scores.citation_precision if scores else "",
        "citations_count": citations_count,
        "citations_valid": citations_valid,
        "fallback": fallback,
        "judge_error": judge_error,
    }


def quality_gate_triggered(rows: Iterable[dict[str, object]], baseline: str) -> bool:
    """Return whether a baseline has more than half runs with zero valid citations."""
    # zero_retrieval ??????????????????????
    if baseline == "zero_retrieval":
        return False
    baseline_rows = [row for row in rows if str(row.get("baseline")) == baseline]
    # ?? 2 ????????????????????
    if len(baseline_rows) < 2:
        return False
    zero_valid = 0
    for row in baseline_rows:
        raw_count = row.get("citations_count", 0)
        count = int(raw_count) if isinstance(raw_count, (int, str)) else 0
        valid = str(row.get("citations_valid", "False")).casefold() == "true"
        if count == 0 or not valid:
            zero_valid += 1
    return zero_valid / len(baseline_rows) > 0.5


def _records_for_baseline(
    baseline: str, question: str, retriever: HybridRetriever, graph: Any
) -> list[Document]:
    if baseline == "zero_retrieval":
        return []
    if baseline == "vector":
        ids = retriever.retrieve_vector(question)
        return _documents(retriever.records_for_ids(ids))
    if baseline == "bm25":
        ids = retriever.retrieve_bm25(question)
        return _documents(retriever.records_for_ids(ids))
    vector_documents = _documents(retriever.retrieve(question))
    if baseline == "graph_hybrid":
        return fuse_graph_and_vector(graph.retrieve(question), vector_documents)
    return vector_documents


class _CountingModel:
    def __init__(self, model: Callable[[str], str]) -> None:
        self.model = model
        self.calls = 0

    def __call__(self, prompt: str) -> str:
        self.calls += 1
        return self.model(prompt)


def _write_csv(rows: list[dict[str, object]]) -> None:
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with REPORT_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _summary(rows: list[dict[str, object]]) -> None:
    print(
        "baseline | runs | faithfulness | relevance | citation_precision | "
        "latency_ms | token | fallback_rate"
    )
    for baseline in BASELINES:
        items = [row for row in rows if row["baseline"] == baseline]
        if not items:
            continue
        def mean(field: str, values_rows: list[dict[str, object]] = items) -> float:
            values = [
                float(value)
                for row in values_rows
                for value in [row[field]]
                if isinstance(value, (int, float, str)) and value != ""
            ]
            return sum(values) / len(values) if values else 0.0
        fallback_rate = sum(bool(row["fallback"]) for row in items) / len(items)
        print(
            f"{baseline} | {len(items)} | {mean('faithfulness'):.2f} | {mean('relevance'):.2f} | "
            f"{mean('citation_precision'):.2f} | {mean('latency_ms'):.1f} | "
            f"{mean('token_used'):.1f} | {fallback_rate:.1%}"
        )


def _extrapolate(rows: list[dict[str, object]]) -> None:
    runs = FULL_QUESTION_COUNT * len(BASELINES) * FULL_REPEATS
    judge_runs = runs * JUDGE_CALLS_PER_RUN
    values = [
        int(value)
        for row in rows
        for value in [row["token_used"]]
        if isinstance(value, (int, str))
    ]
    # ``token_used`` includes the writer and judge usage for one completed run.
    low = min(values) * runs if values else 0
    high = max(values) * runs if values else 0
    print("full extrapolation | runs | judge_calls | token_lower_bound | token_upper_bound")
    print(f"40x5x3 | {runs} | {judge_runs} | {low} | {high}")


def run_trial() -> Path:
    from eval.eval_runner import _writer_factory

    with GOLDEN_PATH.open(encoding="utf-8") as handle:
        records = cast(list[dict[str, Any]], json.load(handle))
    questions = stratify_questions(records)
    os.environ["LLM_MODEL_WRITER"] = "deepseek-chat"
    os.environ["LLM_MODEL_CRITIC"] = "deepseek-chat"
    os.environ["LLM_MODEL_JUDGE"] = "qwen-max"
    retriever = HybridRetriever()
    graph = _load_real_graph(retriever)
    writer_model = _CountingModel(_writer_factory(False))
    rows: list[dict[str, object]] = []
    judge_error_streak = 0
    stopped = False
    for index, item in enumerate(questions, start=1):
        question = str(item["question"])
        question_id = str(item.get("question_id", item.get("id", index)))
        for baseline in BASELINES:
            documents = _records_for_baseline(baseline, question, retriever, graph)
            writer = LLMClient(model=writer_model)
            started = time.perf_counter()

            def fixed_retriever(
                _question: str, docs: list[Document] = documents
            ) -> list[Document]:
                return docs

            calls_before = writer_model.calls
            state = run_agent(
                question,
                retriever=fixed_retriever,
                llm=writer,
                cache=None,
                retrieval_mode=baseline,
            )
            judge: JudgeResult | None = None
            judge_error = ""
            try:
                judge = judge_answer(
                    question,
                    state.answer or "",
                    [doc.model_dump() for doc in documents],
                    [citation.model_dump() for citation in state.citations],
                    mock=False,
                )
                judge_error_streak = 0
            except Exception as error:
                judge_error = str(error)
                judge_error_streak += 1
            row = build_csv_row(
                baseline=baseline,
                question_id=question_id,
                question=question,
                token_used=writer.token_used
                + (judge.input_tokens + judge.output_tokens if judge else 0),
                llm_calls=(writer_model.calls - calls_before)
                + (JUDGE_CALLS_PER_RUN if judge or judge_error else 0),
                latency_ms=(time.perf_counter() - started) * 1000,
                judge=judge,
                citations_count=len(state.citations),
                citations_valid=state.citations_valid,
                fallback=(state.answer or "").startswith("无可靠引用"),
                judge_error=judge_error,
                request_id=state.request_id,
            )
            rows.append(row)
            _write_csv(rows)
            if judge_error_streak >= 3 or quality_gate_triggered(rows, baseline):
                stopped = True
                print(
                    f"QUALITY_GATE_STOP baseline={baseline} "
                    f"judge_error_streak={judge_error_streak}"
                )
                break
        if stopped:
            break
    _summary(rows)
    _extrapolate(rows)
    print(f"trial_report={REPORT_PATH}")
    return REPORT_PATH


if __name__ == "__main__":
    run_trial()
