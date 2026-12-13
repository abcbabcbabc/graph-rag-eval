"""Run the four retrieval ablations and write eval_report.csv."""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

from src.agent import run_agent
from src.llm import LLMClient
from src.models import Document
from src.retriever import HybridRetriever

from .judge import JudgeResult, judge_answer

ROOT = Path(__file__).resolve().parents[1]
GOLDEN_PATH = ROOT / "eval" / "golden_qa.json"
REPORT_PATH = ROOT / "eval_report.csv"
BASELINES = ("zero_retrieval", "vector", "bm25", "hybrid")


def _documents(records: list[dict[str, Any]]) -> list[Document]:
    return [Document.model_validate(record) for record in records]


def _writer_factory(mock: bool) -> Callable[[str], str]:
    if mock:
        def mock_writer(prompt: str) -> str:
            marker = ""
            if "chunk_id:" in prompt:
                marker = "[[" + prompt.split("chunk_id:")[-1].split("]")[0] + "]]"
            return "基于检索证据生成的离线试跑答案。" + marker

        return mock_writer
    api_key = os.getenv("OPENAI_API_KEY", "")
    model_name = os.getenv("LLM_MODEL_WRITER", "")
    if not api_key or not model_name:
        raise RuntimeError("OPENAI_API_KEY and LLM_MODEL_WRITER are required for evaluation")
    from openai import OpenAI

    client = OpenAI(api_key=api_key, base_url=os.getenv("LLM_BASE_URL") or None)

    def call(prompt: str) -> str:
        response = client.chat.completions.create(
            model=model_name,
            temperature=0,
            messages=[
                {"role": "system", "content": "回答问题。每个使用的证据引用写成 [[chunk_id]]。"},
                {"role": "user", "content": prompt},
            ],
        )
        return response.choices[0].message.content or ""

    return call


def _cost(input_tokens: int, output_tokens: int, side: str) -> float:
    input_price = float(os.getenv(f"{side.upper()}_INPUT_PRICE_PER_1K", "0"))
    output_price = float(os.getenv(f"{side.upper()}_OUTPUT_PRICE_PER_1K", "0"))
    return input_tokens / 1000 * input_price + output_tokens / 1000 * output_price


def _load_questions(limit: int) -> list[dict[str, Any]]:
    with GOLDEN_PATH.open(encoding="utf-8") as handle:
        return cast(list[dict[str, Any]], json.load(handle)[:limit])


def run_evaluation(limit: int = 10, repeats: int = 3, mock: bool = False) -> Path:
    questions = _load_questions(limit)
    retriever: HybridRetriever | None = None
    if not mock:
        retriever = HybridRetriever()
    rows: list[dict[str, Any]] = []
    for item in questions:
        question = str(item["question"])
        for baseline in BASELINES:
            for repeat in range(1, repeats + 1):
                if mock and baseline != "zero_retrieval":
                    records = [{
                        "chunk_id": f"mock-{baseline}-1",
                        "text": "AI Agent 检索证据",
                        "source": "mock",
                        "score": 1.0,
                    }]
                elif baseline == "zero_retrieval":
                    records = []
                else:
                    assert retriever is not None
                    if baseline == "vector":
                        ids = retriever.retrieve_vector(question)
                    elif baseline == "bm25":
                        ids = retriever.retrieve_bm25(question)
                    else:
                        records = retriever.retrieve(question)
                        ids = []
                    if ids:
                        records = retriever.records_for_ids(ids)
                documents = _documents(records)
                writer = LLMClient(model=_writer_factory(mock))
                started = time.perf_counter()

                def fixed_retriever(
                    _question: str, fixed_documents: list[Document] = documents
                ) -> list[Document]:
                    return fixed_documents

                execution_question = question.replace("实时", "当前") if mock else question
                state = run_agent(
                    execution_question,
                    retriever=fixed_retriever,
                    llm=writer,
                    cache=None,
                    retrieval_mode=baseline,
                )
                latency_ms = (time.perf_counter() - started) * 1000
                citation_dicts = [citation.model_dump() for citation in state.citations]
                judge: JudgeResult = judge_answer(
                    question,
                    state.answer or "",
                    [doc.model_dump() for doc in documents],
                    citation_dicts,
                    mock=mock,
                )
                total_tokens = state.token_used + judge.input_tokens + judge.output_tokens
                rows.append({
                    "request_id": state.request_id or str(uuid.uuid4()),
                    "question": question,
                    "baseline": baseline,
                    "repeat": repeat,
                    "faithfulness": judge.scores.faithfulness,
                    "relevance": judge.scores.relevance,
                    "citation_precision": judge.scores.citation_precision,
                    "latency_ms": round(latency_ms, 3),
                    "token_used": total_tokens,
                    "query_cost": round(
                        _cost(writer.token_used, 0, "writer")
                        + _cost(judge.input_tokens, judge.output_tokens, "judge"),
                        8,
                    ),
                    "cache_hit": False,
                    "trace": json.dumps(
                        [trace.model_dump() for trace in state.node_traces], ensure_ascii=False
                    ),
                })
    with REPORT_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer_csv = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer_csv.writeheader()
        writer_csv.writerows(rows)
    return REPORT_PATH


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--mock", action="store_true")
    args = parser.parse_args()
    print(run_evaluation(args.limit, args.repeats, args.mock))


if __name__ == "__main__":
    main()
