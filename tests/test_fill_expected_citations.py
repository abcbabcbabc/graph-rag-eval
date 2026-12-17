from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.fill_expected_citations import fill_expected_citations


def test_mapping_and_topic_prefix_fill(tmp_path: Path) -> None:
    from scripts.fill_expected_citations import QUESTION_TOPIC

    question = next(iter(QUESTION_TOPIC))
    golden = tmp_path / "golden.json"
    golden.write_text(
        json.dumps([{"question": question, "expected_citations": []}], ensure_ascii=False),
        encoding="utf-8",
    )
    topic = QUESTION_TOPIC[question]
    result = fill_expected_citations(
        golden,
        [{"chunk_id": f"{topic}-000001-0123456789abcdef"}, {"chunk_id": "other-001"}],
    )
    assert result[0]["expected_citations"] == [f"{topic}-000001"]


def test_empty_records_raise(tmp_path: Path) -> None:
    golden = tmp_path / "golden.json"
    golden.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError):
        fill_expected_citations(golden, [])


def test_dry_run_does_not_write(tmp_path: Path) -> None:
    from scripts.fill_expected_citations import QUESTION_TOPIC

    question = next(iter(QUESTION_TOPIC))
    golden = tmp_path / "golden.json"
    original = json.dumps([{"question": question, "expected_citations": []}], ensure_ascii=False)
    golden.write_text(original, encoding="utf-8")
    fill_expected_citations(
        golden,
        [{"chunk_id": f"{QUESTION_TOPIC[question]}-001"}],
        dry_run=True,
    )
    assert golden.read_text(encoding="utf-8") == original
