from __future__ import annotations

from types import SimpleNamespace

import pytest

from eval.judge import parse_judge_scores


def test_parse_judge_scores_accepts_json() -> None:
    scores = parse_judge_scores(
        '{"faithfulness": 5, "relevance": 4, "citation_precision": 3, "rationale": "简短理由"}'
    )
    assert scores.faithfulness == 5
    assert scores.relevance == 4
    assert scores.citation_precision == 3


def test_parse_judge_scores_accepts_code_fence_and_chinese_comments() -> None:
    scores = parse_judge_scores(
        '```json\n{"faithfulness": "关于忠实度，为4", "relevance": "4分", '
        '"citation_precision": "为3。"}\n```'
    )
    assert scores.model_dump() | {"rationale": ""} == {
        "faithfulness": 4,
        "relevance": 4,
        "citation_precision": 3,
        "rationale": "",
    }


def test_parse_judge_scores_prefers_explicit_score_phrase() -> None:
    scores = parse_judge_scores(
        '{"faithfulness": "采用5分制，给4分", "relevance": "得分：3", '
        '"citation_precision": "score=2"}'
    )
    assert (scores.faithfulness, scores.relevance, scores.citation_precision) == (4, 3, 2)


def test_parse_judge_scores_rejects_string_without_number() -> None:
    with pytest.raises(ValueError):
        parse_judge_scores(
            '{"faithfulness": "无法判断", "relevance": 3, "citation_precision": 3}'
        )


def test_judge_answer_retries_invalid_output(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, object]] = []
    outputs = [
        '{"faithfulness": "采用5分制，给4分", "relevance": "不确定", '
        '"citation_precision": 3}',
        '{"faithfulness": 4, "relevance": 4, "citation_precision": 3}',
    ]

    class FakeCompletions:
        def create(self, **kwargs: object) -> object:
            calls.append(kwargs)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=outputs.pop(0)))],
                usage=SimpleNamespace(prompt_tokens=2, completion_tokens=3),
            )

    class FakeOpenAI:
        def __init__(self, **kwargs: object) -> None:
            self.chat = SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setitem(__import__("sys").modules, "openai", SimpleNamespace(OpenAI=FakeOpenAI))
    monkeypatch.setenv("LLM_MODEL_JUDGE", "test-model")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    from eval.judge import judge_answer

    result = judge_answer("q", "a", [], [], mock=False)
    assert result.scores.faithfulness == 4
    assert len(calls) == 2
    assert "不确定" in str(calls[1]["messages"])


def test_judge_answer_raises_after_three_invalid_outputs(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeCompletions:
        def create(self, **kwargs: object) -> object:
            del kwargs
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="原始非法输出"))],
                usage=None,
            )

    class FakeOpenAI:
        def __init__(self, **kwargs: object) -> None:
            del kwargs
            self.chat = SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setitem(__import__("sys").modules, "openai", SimpleNamespace(OpenAI=FakeOpenAI))
    monkeypatch.setenv("LLM_MODEL_JUDGE", "test-model")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    from eval.judge import judge_answer

    with pytest.raises(ValueError, match="原始非法输出"):
        judge_answer("q", "a", [], [], mock=False)


@pytest.mark.parametrize(
    "content",
    [
        '{"faithfulness": 6, "relevance": 4, "citation_precision": 3}',
        '{"faithfulness": 4, "relevance": 4}',
        "not json",
    ],
)
def test_parse_judge_scores_rejects_invalid_content(content: str) -> None:
    with pytest.raises(ValueError):
        parse_judge_scores(content)
