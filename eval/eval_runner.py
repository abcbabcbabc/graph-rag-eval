"""Run the five retrieval ablations and write eval_report.csv."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

from dotenv import load_dotenv

from src.agent import run_agent
from src.graph_retriever import GraphRetriever, fuse_graph_and_vector
from src.llm import LLMClient
from src.models import AgentState, Document, Triple
from src.retriever import HybridRetriever

from .judge import JudgeResult, judge_answer

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
GOLDEN_PATH = ROOT / "eval" / "golden_qa.json"
REPORT_PATH = ROOT / "eval_report.csv"
BASELINES = ("zero_retrieval", "vector", "bm25", "hybrid", "graph_hybrid")


def chunk_key(chunk_id: str) -> str:
    """Return the path-independent stem and ordinal of a chunk identifier."""
    if not chunk_id:
        return ""
    if re.fullmatch(r".+-\d{6}-[0-9a-f]{16}", chunk_id):
        return chunk_id.rsplit("-", 1)[0]
    return chunk_id


def calculate_citation_recall(expected_citations: list[str], cited_chunk_ids: list[str]) -> float:
    """Calculate deterministic recall using path-independent chunk keys."""
    expected = {chunk_key(value) for value in expected_citations}
    cited = {chunk_key(value) for value in cited_chunk_ids}
    return len(expected & cited) / len(expected) if expected else 0.0


def _documents(records: list[dict[str, Any]]) -> list[Document]:
    return [Document.model_validate(record) for record in records]


def _writer_factory(mock: bool) -> Callable[[str], str]:
    if mock:

        def mock_writer(prompt: str) -> str:
            marker = ""
            match = re.search(r"\[chunk_id:([^\]\n]+)\]", prompt)
            if match:
                marker = "[[" + match.group(1) + "]]"
            return "基于检索证据生成的离线试跑答案。" + marker

        return mock_writer
    api_key = os.getenv("OPENAI_API_KEY", "")
    model_name = os.getenv("LLM_MODEL_WRITER", "")
    if not api_key or not model_name:
        raise RuntimeError("OPENAI_API_KEY and LLM_MODEL_WRITER are required for evaluation")
    from openai import OpenAI

    client = OpenAI(
        api_key=api_key,
        base_url=os.getenv("LLM_BASE_URL") or None,
        timeout=60.0,
        max_retries=1,
    )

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


def _mock_graph(question: str) -> tuple[list[Document], list[Triple]]:
    """Build a tiny graph whose entity is lexically present in the question."""
    graph_document = Document(
        chunk_id="mock-graph_hybrid-1",
        text="mock graph evidence for the queried entity",
        source="mock-graph",
        score=1.0,
    )
    entity = question[:2] or "AI"
    triple = Triple(
        subject=entity,
        predicate="supports",
        object="mock-target",
        source_chunk_id=graph_document.chunk_id,
    )
    return [graph_document], [triple]


def _load_real_graph(retriever: HybridRetriever) -> GraphRetriever:
    graph_path = Path(os.getenv("GRAPH_TRIPLES_PATH", str(ROOT / "data" / "graph_triples.json")))
    if not graph_path.exists():
        raise RuntimeError(
            f"GraphRAG triples are not ready at {graph_path}. Run KG extraction first."
        )
    with graph_path.open(encoding="utf-8") as handle:
        triples = [Triple.model_validate(item) for item in json.load(handle)]
    corpus = [Document.model_validate(record) for record in retriever.all_records()]
    return GraphRetriever(triples, corpus)


CSV_FIELDS = [
    "request_id",
    "question",
    "baseline",
    "repeat",
    "faithfulness",
    "relevance",
    "citation_precision",
    "citation_recall",
    "cited_chunk_ids",
    "latency_ms",
    "token_used",
    "query_cost",
    "cache_hit",
    "trace",
    "status",
    "error",
]


def _prepare_report(resume: bool) -> set[tuple[str, str, int]]:
    completed: set[tuple[str, str, int]] = set()
    if not resume or not REPORT_PATH.exists():
        with REPORT_PATH.open("w", newline="", encoding="utf-8") as handle:
            csv.DictWriter(handle, fieldnames=CSV_FIELDS).writeheader()
        return completed
    with REPORT_PATH.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    valid_rows = [row for row in rows if row.get("status", "ok") == "ok"]
    with REPORT_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for row in valid_rows:
            row.setdefault("status", "ok")
            row.setdefault("error", "")
            writer.writerow({field: row.get(field, "") for field in CSV_FIELDS})
            completed.add((row["question"], row["baseline"], int(row["repeat"])))
    return completed


def _append_row(row: dict[str, Any]) -> None:
    with REPORT_PATH.open("a", newline="", encoding="utf-8") as handle:
        csv.DictWriter(handle, fieldnames=CSV_FIELDS).writerow(row)
        handle.flush()


def run_evaluation(
    limit: int = 10, repeats: int = 3, mock: bool = False, *, resume: bool = False
) -> Path:
    questions = _load_questions(limit)
    retriever: HybridRetriever | None = None
    real_graph: GraphRetriever | None = None
    if not mock:
        retriever = HybridRetriever()
        real_graph = _load_real_graph(retriever)
    completed = _prepare_report(resume)
    scope = {
        (str(item["question"]), baseline, repeat)
        for item in questions
        for baseline in BASELINES
        for repeat in range(1, repeats + 1)
    }
    completed &= scope
    total = len(questions) * len(BASELINES) * repeats
    finished = len(completed)
    for item in questions:
        question = str(item["question"])
        for baseline in BASELINES:
            for repeat in range(1, repeats + 1):
                key = (question, baseline, repeat)
                if key in completed:
                    continue
                print(f"[{finished}/{total}] 开始 {baseline} {repeat} {question[:20]}", flush=True)
                row: dict[str, Any]
                try:
                    if mock and baseline == "graph_hybrid":
                        graph_records, triples = _mock_graph(question)
                        vector_records = [
                            {
                                "chunk_id": "mock-hybrid-1",
                                "text": "AI Agent 向量检索证据",
                                "source": "mock-vector",
                                "score": 1.0,
                            }
                        ]
                        vector_documents = _documents(vector_records)
                        mock_graph = GraphRetriever(triples, [*graph_records, *vector_documents])
                        documents = fuse_graph_and_vector(
                            mock_graph.retrieve(question), vector_documents
                        )
                        records = [document.model_dump() for document in documents]
                    elif mock and baseline != "zero_retrieval":
                        records = [
                            {
                                "chunk_id": f"mock-{baseline}-1",
                                "text": "AI Agent 检索证据",
                                "source": "mock",
                                "score": 1.0,
                            }
                        ]
                    elif baseline == "zero_retrieval":
                        records = []
                    else:
                        assert retriever is not None
                        if baseline == "vector":
                            ids = retriever.retrieve_vector(question)
                        elif baseline == "bm25":
                            ids = retriever.retrieve_bm25(question)
                        elif baseline == "graph_hybrid":
                            records = []
                            ids = []
                        else:
                            records = retriever.retrieve(question)
                            ids = []
                        if ids:
                            records = retriever.records_for_ids(ids)
                    documents = _documents(records)
                    if baseline == "graph_hybrid" and not mock:
                        assert retriever is not None and real_graph is not None
                        vector_documents = _documents(retriever.retrieve(question))
                        graph_documents = real_graph.retrieve(question)
                        documents = fuse_graph_and_vector(graph_documents, vector_documents)
                    writer = LLMClient(model=_writer_factory(mock))
                    started = time.perf_counter()

                    def fixed_retriever(
                        _question: str, fixed_documents: list[Document] = documents
                    ) -> list[Document]:
                        return fixed_documents

                    execution_question = question.replace("实时", "当前") if mock else question
                    state: AgentState | None = None
                    if baseline == "zero_retrieval":
                        answer = writer.generate(execution_question)
                        citation_dicts: list[dict[str, Any]] = []
                        request_id = str(uuid.uuid4())
                        trace_dicts: list[dict[str, Any]] = []
                    else:
                        state = run_agent(
                            execution_question,
                            retriever=fixed_retriever,
                            llm=writer,
                            cache=None,
                            retrieval_mode=baseline,
                        )
                        answer = state.answer or ""
                        citation_dicts = [citation.model_dump() for citation in state.citations]
                        request_id = state.request_id or str(uuid.uuid4())
                        trace_dicts = [trace.model_dump() for trace in state.node_traces]
                    latency_ms = (time.perf_counter() - started) * 1000
                    cited_full_ids = [str(value.get("chunk_id", "")) for value in citation_dicts]
                    expected_full_ids = [str(value) for value in item.get("expected_citations", [])]
                    citation_recall = calculate_citation_recall(expected_full_ids, cited_full_ids)
                    cited_chunk_ids = ";".join(
                        sorted(
                            str(value.get("chunk_id", ""))
                            for value in citation_dicts
                            if value.get("chunk_id")
                        )
                    )
                    judge: JudgeResult = judge_answer(
                        question,
                        answer,
                        [doc.model_dump() for doc in documents],
                        citation_dicts,
                        mock=mock,
                    )
                    total_tokens = writer.token_used + judge.input_tokens + judge.output_tokens
                    row = {
                        "request_id": request_id,
                        "question": question,
                        "baseline": baseline,
                        "repeat": repeat,
                        "faithfulness": judge.scores.faithfulness,
                        "relevance": judge.scores.relevance,
                        "citation_precision": judge.scores.citation_precision,
                        "citation_recall": round(citation_recall, 6),
                        "cited_chunk_ids": cited_chunk_ids,
                        "latency_ms": round(latency_ms, 3),
                        "token_used": total_tokens,
                        "query_cost": round(
                            _cost(
                                writer.token_used,
                                LLMClient.count_tokens(answer),
                                "writer",
                            )
                            + _cost(judge.input_tokens, judge.output_tokens, "judge"),
                            8,
                        ),
                        "cache_hit": False,
                        "trace": json.dumps(trace_dicts, ensure_ascii=False),
                        "status": "ok",
                        "error": "",
                    }
                except Exception as exc:
                    row = {
                        "request_id": str(uuid.uuid4()),
                        "question": question,
                        "baseline": baseline,
                        "repeat": repeat,
                        "faithfulness": "",
                        "relevance": "",
                        "citation_precision": "",
                        "citation_recall": "",
                        "cited_chunk_ids": "",
                        "latency_ms": "",
                        "token_used": "",
                        "query_cost": "",
                        "cache_hit": "",
                        "trace": "[]",
                        "status": "failed",
                        "error": str(exc)[:500],
                    }
                    print(
                        f"[{finished}/{total}] 失败 {baseline} {repeat} {question[:20]}: "
                        f"{str(exc)[:200]}",
                        flush=True,
                    )
                _append_row(row)
                finished += 1
                print(f"[{finished}/{total}] 完成 {baseline} {repeat} {question[:20]}", flush=True)
    return REPORT_PATH


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    print(run_evaluation(args.limit, args.repeats, args.mock, resume=args.resume))


if __name__ == "__main__":
    main()
