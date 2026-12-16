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


def run_evaluation(limit: int = 10, repeats: int = 3, mock: bool = False) -> Path:
    questions = _load_questions(limit)
    retriever: HybridRetriever | None = None
    real_graph: GraphRetriever | None = None
    if not mock:
        retriever = HybridRetriever()
        real_graph = _load_real_graph(retriever)
    rows: list[dict[str, Any]] = []
    for item in questions:
        question = str(item["question"])
        for baseline in BASELINES:
            for repeat in range(1, repeats + 1):
                if mock and baseline == "graph_hybrid":
                    graph_records, triples = _mock_graph(question)
                    vector_records = [{
                        "chunk_id": "mock-hybrid-1",
                        "text": "AI Agent 向量检索证据",
                        "source": "mock-vector",
                        "score": 1.0,
                    }]
                    vector_documents = _documents(vector_records)
                    mock_graph = GraphRetriever(triples, [*graph_records, *vector_documents])
                    documents = fuse_graph_and_vector(
                        mock_graph.retrieve(question), vector_documents
                    )
                    records = [document.model_dump() for document in documents]
                elif mock and baseline != "zero_retrieval":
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
                expected_ids = {str(value) for value in item.get("expected_citations", [])}
                cited_ids = {str(value.get("chunk_id", "")) for value in citation_dicts}
                citation_recall = (
                    len(expected_ids & cited_ids) / len(expected_ids) if expected_ids else 0.0
                )
                cited_chunk_ids = ";".join(sorted(cited_ids - {""}))
                judge: JudgeResult = judge_answer(
                    question,
                    answer,
                    [doc.model_dump() for doc in documents],
                    citation_dicts,
                    mock=mock,
                )
                total_tokens = writer.token_used + judge.input_tokens + judge.output_tokens
                rows.append({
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
                    "trace": json.dumps(
                        trace_dicts, ensure_ascii=False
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
