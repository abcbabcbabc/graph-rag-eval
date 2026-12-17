"""Fill deterministic expected citation IDs into the golden dataset."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.retriever import HybridRetriever  # noqa: E402

GOLDEN_PATH = ROOT / "eval" / "golden_qa.json"

QUESTION_TOPIC: dict[str, str] = {
    "什么是 AI Agent，它与传统聊天机器人有什么区别？": "01_agent_basics",
    "ReAct 方法如何结合推理与行动？": "02_react",
    "多智能体系统中的 Planner、Retriever、Writer、Critic 分别承担什么职责？": (
        "03_multi_agent_orchestration"
    ),
    "RAG 为什么要把检索结果提供给生成模型？": "04_rag_fundamentals",
    "向量检索和 BM25 关键词检索各自擅长什么？": "05_hybrid_retrieval_rrf",
    "RRF 如何融合多个排序结果？": "05_hybrid_retrieval_rrf",
    "为什么 Agent 的引用需要先做确定性校验？": "06_citation_validation_critic",
    "Agent 工作流中的 Critic 重试通常如何避免无限循环？": "14_retries_fallback_api",
    "如何评估一个 RAG Agent 的 Faithfulness？": "11_rag_evaluation_baselines",
    "为什么评测时需要同时比较零检索、纯向量、纯 BM25 和全链路？": "11_rag_evaluation_baselines",
    "Agent 工具调用为什么需要超时与失败降级？": "07_tool_use_planning_errors",
    "什么是 tool-use planning？": "07_tool_use_planning_errors",
    "Agent 如何处理工具返回的错误？": "07_tool_use_planning_errors",
    "为什么需要限制 Agent 的 token 预算？": "08_token_trace_cache",
    "结构化 trace 对 Agent 评测有什么作用？": "08_token_trace_cache",
    "查询缓存为什么需要包含检索配置指纹？": "08_token_trace_cache",
    "BM25 中词频和逆文档频率分别表示什么？": "09_bm25_chinese_tokenization",
    "中文 RAG 为什么需要分词？": "09_bm25_chinese_tokenization",
    "向量数据库中的 metadata 有什么用途？": "10_chunking_metadata_ids",
    "为什么 chunk 需要全局唯一 ID？": "10_chunking_metadata_ids",
    "切块重叠有什么好处？": "10_chunking_metadata_ids",
    "切块过大可能带来什么问题？": "10_chunking_metadata_ids",
    "RAG 中的 citation recall 如何理解？": "11_rag_evaluation_baselines",
    "Citation precision 与 citation recall 有什么区别？": "11_rag_evaluation_baselines",
    "为什么评测要报告标准差？": "11_rag_evaluation_baselines",
    "零检索 baseline 的作用是什么？": "11_rag_evaluation_baselines",
    "纯向量 baseline 的作用是什么？": "11_rag_evaluation_baselines",
    "纯 BM25 baseline 的作用是什么？": "11_rag_evaluation_baselines",
    "全链路 baseline 包含哪些环节？": "11_rag_evaluation_baselines",
    "为什么 judge 需要固定 rubric？": "12_judge_rubric_repetition",
    "单 LLM judge 重复三次有什么作用？": "12_judge_rubric_repetition",
    "为什么生成测试集的模型不能和 judge 相同？": "12_judge_rubric_repetition",
    "Agent planner 如何判断是否需要实时搜索？": "13_websearch_evidence",
    "实时搜索结果如何进入统一 RAG 流程？": "13_websearch_evidence",
    "为什么 WebSearch 结果也要带 source？": "13_websearch_evidence",
    "Critic 失败时为什么不应抛异常？": "06_citation_validation_critic",
    "Agent 重试次数上限的意义是什么？": "14_retries_fallback_api",
    "什么是保守兜底答案？": "14_retries_fallback_api",
    "为什么 API 不应直接暴露 AgentState？": "14_retries_fallback_api",
    "RAG 评测中的 latency 应如何记录？": "11_rag_evaluation_baselines",
}


def chunk_key(chunk_id: str) -> str:
    """Normalize a generated chunk ID to its path-independent prefix."""
    if re.fullmatch(r".+-\d{6}-[0-9a-f]{16}", chunk_id):
        return chunk_id.rsplit("-", 1)[0]
    return chunk_id


def fill_expected_citations(
    golden_path: Path,
    records: list[dict[str, Any]],
    *,
    dry_run: bool = False,
) -> list[dict[str, Any]]:
    """Fill topic-level expected IDs and return changed records."""
    if not records:
        raise ValueError("retriever records are empty")
    by_topic: dict[str, list[str]] = {}
    for record in records:
        chunk_id = str(record.get("chunk_id", ""))
        for topic in set(QUESTION_TOPIC.values()):
            if chunk_id.startswith(f"{topic}-"):
                by_topic.setdefault(topic, []).append(chunk_key(chunk_id))
                break
    output: list[dict[str, Any]] = []
    for item in json.loads(golden_path.read_text(encoding="utf-8")):
        question = str(item["question"])
        topic_value = QUESTION_TOPIC.get(question)
        if topic_value is None:
            raise KeyError(f"question is missing from QUESTION_TOPIC: {question}")
        topic = topic_value
        ids = sorted(set(by_topic.get(topic, [])))
        if not ids:
            raise ValueError(f"no indexed chunks for topic {topic}")
        updated = dict(item)
        before = list(updated.get("expected_citations", []))
        updated["expected_citations"] = ids
        output.append(updated)
        print(f"{topic} expected_citations: {len(before)} -> {len(ids)}")
    if not dry_run:
        golden_path.write_text(
            json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    retriever = HybridRetriever()
    fill_expected_citations(GOLDEN_PATH, retriever.all_records(), dry_run=args.dry_run)
    print("citation scope: topic-level, deterministic")


if __name__ == "__main__":
    main()
