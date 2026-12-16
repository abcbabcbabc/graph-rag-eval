"""Single-model rubric judge for Faithfulness, Relevance and Citation Precision."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")


class JudgeScores(BaseModel):
    faithfulness: int = Field(ge=1, le=5)
    relevance: int = Field(ge=1, le=5)
    citation_precision: int = Field(ge=1, le=5)
    rationale: str = ""


class JudgeResult(BaseModel):
    scores: JudgeScores
    model: str
    input_tokens: int = 0
    output_tokens: int = 0


RUBRIC = (
    "Score each dimension from 1 to 5. Faithfulness measures whether claims are supported "
    "by supplied documents. Relevance measures whether the answer directly and completely "
    "addresses the question. Citation Precision measures whether each citation points to a "
    "supporting supplied document and is attached to the relevant claim. Return JSON with "
    "faithfulness, relevance, citation_precision, rationale."
)


def _mock_score(question: str, answer: str, citations: list[dict[str, Any]]) -> JudgeScores:
    del question
    length_score = 5 if answer.strip() else 1
    citation_score = 5 if citations else 1
    return JudgeScores(
        faithfulness=length_score,
        relevance=length_score,
        citation_precision=citation_score,
        rationale="offline mock judge",
    )


def judge_answer(
    question: str,
    answer: str,
    documents: list[dict[str, Any]],
    citations: list[dict[str, Any]],
    *,
    mock: bool = False,
) -> JudgeResult:
    """Judge one answer. The judge model and key are read only from environment variables."""
    model_name = os.getenv("LLM_MODEL_JUDGE", "")
    if mock:
        scores = _mock_score(question, answer, citations)
        return JudgeResult(scores=scores, model="mock-judge")
    api_key = (
        os.getenv("LLM_API_KEY_JUDGE")
        or os.getenv("DASHSCOPE_API_KEY")
        or os.getenv("OPENAI_API_KEY", "")
    )
    if not api_key or not model_name:
        raise RuntimeError(
            "LLM_MODEL_JUDGE and one of LLM_API_KEY_JUDGE, DASHSCOPE_API_KEY, or "
            "OPENAI_API_KEY are required for judging"
        )
    from openai import OpenAI

    client = OpenAI(
        api_key=api_key,
        base_url=(
            os.getenv("LLM_BASE_URL_JUDGE")
            or os.getenv("DASHSCOPE_BASE_URL")
            or os.getenv("LLM_BASE_URL")
            or None
        ),
    )
    prompt = json.dumps(
        {"question": question, "answer": answer, "documents": documents, "citations": citations},
        ensure_ascii=False,
    )
    response = client.chat.completions.create(
        model=model_name,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[{"role": "system", "content": RUBRIC}, {"role": "user", "content": prompt}],
    )
    content = response.choices[0].message.content or "{}"
    scores = JudgeScores.model_validate_json(content)
    usage = response.usage
    return JudgeResult(
        scores=scores,
        model=model_name,
        input_tokens=int(usage.prompt_tokens if usage else 0),
        output_tokens=int(usage.completion_tokens if usage else 0),
    )
