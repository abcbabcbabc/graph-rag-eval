"""Single-model rubric judge for Faithfulness, Relevance and Citation Precision."""

from __future__ import annotations

import json
import os
import re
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
    "Score each dimension from 1 to 5 using the complete anchors below. Faithfulness: 5 = "
    "every factual claim has direct support in the documents; 4 = the main content is "
    "supported with minor unsupported details or generalization; 3 = about half the claims "
    "are supported and some rely on model knowledge; 2 = most claims lack document support; "
    "1 = contradicts the documents or is entirely fabricated. Relevance: 5 = directly and "
    "completely answers every point; 4 = correct but misses minor points or is verbose; "
    "3 = answers only some points or is substantially off target; 2 = barely answers; "
    "1 = completely irrelevant. Citation Precision: 5 = every citation points to a given "
    "document that supports its attached sentence and the count is appropriate; 4 = citations "
    "are generally correct with a few weak attachments; 3 = some claim-citation mismatches or "
    "redundancy; 2 = most citations do not support their claims; 1 = no citations or all are "
    "invalid. If the answer has no citations, Citation Precision must be 1. Do not give 5 "
    "because an answer reads smoothly. Give 5 only when its dimension's 5 anchor is met. "
    "Citation Precision measures whether each citation points to a "
    "supporting supplied document and is attached to the relevant claim. Output exactly one "
    "JSON object and no text outside JSON. Use this format: "
    '{"faithfulness": 5, "relevance": 4, "citation_precision": 3, '
    '"rationale": "简短中文理由"}. The three score fields must be integer values '
    "from 1 to 5, never strings or comments. Put explanations only in rationale."
)


def parse_judge_scores(content: str) -> JudgeScores:
    """Parse and normalize a judge response without silently defaulting scores."""
    original = content.strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", original, flags=re.IGNORECASE)
    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start < 0 or end <= start:
            raise ValueError(f"judge JSON parse failed: {original[:500]}") from None
        try:
            payload = json.loads(cleaned[start : end + 1])
        except json.JSONDecodeError as exc:
            raise ValueError(f"judge JSON parse failed: {original[:500]}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"judge response is not an object: {original[:500]}")
    normalized: dict[str, Any] = {"rationale": str(payload.get("rationale", ""))}
    for field in ("faithfulness", "relevance", "citation_precision"):
        value = payload.get(field)
        if isinstance(value, bool):
            raise ValueError(f"invalid {field} score: {original[:500]}")
        if isinstance(value, int):
            score = value
        elif isinstance(value, str):
            match = re.search(
                r"(?:为|给|得分\s*[:：]?|score\s*[:：=]?)\s*([1-5])\s*(?:分)?",
                value,
                flags=re.IGNORECASE,
            )
            if not match:
                match = re.search(r"(?<!\d)([1-5])(?!\d)", value)
            if not match:
                raise ValueError(f"invalid {field} score: {original[:500]}")
            score = int(match.group(1))
        else:
            raise ValueError(f"missing or invalid {field} score: {original[:500]}")
        if score < 1 or score > 5:
            raise ValueError(f"invalid {field} score: {original[:500]}")
        normalized[field] = score
    try:
        return JudgeScores.model_validate(normalized)
    except Exception as exc:
        raise ValueError(f"judge score validation failed: {original[:500]}") from exc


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
        timeout=60.0,
        max_retries=1,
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
    last_content = ""
    last_error = ""
    response: Any = None
    for attempt in range(3):
        retry_hint = (
            f"\nPrevious invalid output: {last_content[:500]}\nError: {last_error}\n"
            "Return only the required JSON object."
            if attempt
            else ""
        )
        response = client.chat.completions.create(
            model=model_name,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": RUBRIC},
                {"role": "user", "content": prompt + retry_hint},
            ],
        )
        last_content = response.choices[0].message.content or ""
        try:
            scores = parse_judge_scores(last_content)
            break
        except ValueError as exc:
            last_error = str(exc)
    else:
        raise ValueError(f"judge response remained invalid after 3 attempts: {last_content[:500]}")
    usage = response.usage
    return JudgeResult(
        scores=scores,
        model=model_name,
        input_tokens=int(usage.prompt_tokens if usage else 0),
        output_tokens=int(usage.completion_tokens if usage else 0),
    )
