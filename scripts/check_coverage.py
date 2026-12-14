"""Check golden-question lexical coverage in the hybrid retrieval index."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, cast

import jieba

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.retriever import HybridRetriever

ROOT = Path(__file__).resolve().parents[1]
GOLDEN_PATH = ROOT / "eval" / "golden_qa.json"
REPORT_PATH = ROOT / "eval" / "coverage_report.md"

TOPIC_BY_INDEX = (
    "Agent 基础",
    "ReAct 推理与行动",
    "多 Agent 编排",
    "RAG 基础",
    "混合检索与 RRF",
    "引用校验与 Critic",
    "工具规划与错误处理",
    "Token、trace 与缓存",
    "BM25 与中文分词",
    "切块、metadata 与 chunk_id",
    "评测指标与四组 baseline",
    "Judge rubric 与重复评分",
    "WebSearch 与统一证据",
    "重试、兜底与 API 边界",
    "Token、trace 与缓存",
    "Token、trace 与缓存",
    "BM25 与中文分词",
    "BM25 与中文分词",
    "向量数据库 metadata",
    "切块、metadata 与 chunk_id",
    "切块、metadata 与 chunk_id",
    "评测指标",
    "评测指标",
    "评测指标",
    "四组 baseline",
    "四组 baseline",
    "四组 baseline",
    "四组 baseline",
    "Judge rubric 与重复评分",
    "Judge rubric 与重复评分",
    "Judge rubric 与重复评分",
    "实时搜索判断",
    "WebSearch 与统一证据",
    "WebSearch 与统一证据",
    "引用校验与 Critic",
    "重试、兜底与 API 边界",
    "重试、兜底与 API 边界",
    "重试、兜底与 API 边界",
    "API 边界",
    "评测指标",
)


def _tokens(text: str) -> set[str]:
    """Return comparable non-whitespace jieba tokens."""
    return {token.strip() for token in jieba.cut(text) if token.strip()}


class _OfflineEmbedding:
    """Small deterministic adapter for environments without the local model cache."""

    def name(self) -> str:
        return "local-offline-synthetic"

    def __call__(self, input: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in input:
            vector = [0.0] * 64
            for token in jieba.cut(text):
                digest = hashlib.sha256(token.encode("utf-8")).digest()
                vector[int.from_bytes(digest[:2], "big") % len(vector)] += 1.0
            norm = sum(value * value for value in vector) ** 0.5 or 1.0
            vectors.append([value / norm for value in vector])
        return vectors

    def embed_query(self, input: list[str]) -> list[list[float]]:
        return self(input)


def overlap_rate(target: str, retrieved_text: str) -> float:
    """Compute target-token recall covered by one retrieved text."""
    target_tokens = _tokens(target)
    if not target_tokens:
        return 0.0
    return len(target_tokens & _tokens(retrieved_text)) / len(target_tokens)


def load_questions(path: Path = GOLDEN_PATH) -> list[dict[str, Any]]:
    """Load the golden QA records without changing the source file."""
    return cast(list[dict[str, Any]], json.loads(path.read_text(encoding="utf-8")))


def check_coverage(
    retriever: HybridRetriever,
    questions: list[dict[str, Any]],
    *,
    threshold: float = 0.12,
) -> list[dict[str, Any]]:
    """Retrieve top-five chunks and return one coverage record per question."""
    report: list[dict[str, Any]] = []
    for index, item in enumerate(questions, start=1):
        question = str(item["question"])
        target = f"{question} {item['golden_answer']}"
        retrieved = retriever.retrieve(question, top_k=5)
        rates = [overlap_rate(target, str(record["text"])) for record in retrieved]
        best_rate = max(rates, default=0.0)
        report.append(
            {
                "index": index,
                "question": question,
                "topic": TOPIC_BY_INDEX[index - 1] if index <= len(TOPIC_BY_INDEX) else "未分类",
                "rate": best_rate,
                "status": "通过" if best_rate >= threshold else "缺支撑",
                "chunk_ids": [str(record["chunk_id"]) for record in retrieved],
            }
        )
    return report


def write_report(
    records: list[dict[str, Any]],
    path: Path = REPORT_PATH,
    *,
    threshold: float = 0.12,
) -> None:
    """Write a one-line-per-question Markdown coverage report."""
    passed = sum(record["status"] == "通过" for record in records)
    missing = [record for record in records if record["status"] == "缺支撑"]
    lines = [
        "# Golden QA 覆盖核查",
        "",
        f"阈值：{threshold:.2f}，通过：{passed}/{len(records)}",
        "",
        "| 题号 | 主题 | 重叠率 | 状态 | 问题 |",
        "|---:|---|---:|---|---|",
    ]
    for record in records:
        question = str(record["question"]).replace("|", "\\|")
        lines.append(
            f"| {record['index']} | {record['topic']} | {record['rate']:.3f} "
            f"| {record['status']} | {question} |"
        )
    lines.extend(["", "## 缺失主题汇总", ""])
    if missing:
        for record in missing:
            lines.append(
                f"- {record['topic']}：第 {record['index']} 题，"
                f"重叠率 {record['rate']:.3f}"
            )
    else:
        lines.append("无，全部题目达到覆盖阈值。")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threshold", type=float, default=0.12)
    parser.add_argument("--golden", type=Path, default=GOLDEN_PATH)
    parser.add_argument("--report", type=Path, default=REPORT_PATH)
    parser.add_argument(
        "--offline-embedding",
        action="store_true",
        help="use the deterministic adapter when the configured local model is unavailable",
    )
    args = parser.parse_args()
    retriever = HybridRetriever()
    if args.offline_embedding:
        retriever._collection._embedding_function = _OfflineEmbedding()
    records = check_coverage(retriever, load_questions(args.golden), threshold=args.threshold)
    write_report(records, args.report, threshold=args.threshold)
    passed = sum(record["status"] == "通过" for record in records)
    print(f"coverage: {passed}/{len(records)}")


if __name__ == "__main__":
    main()
