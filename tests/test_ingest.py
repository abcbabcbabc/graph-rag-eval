"""Optional integration coverage for the real local embedding and Chroma path."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from src.ingest import ingest_directory


@pytest.mark.skipif(
    os.environ.get("RUN_INGEST_INTEGRATION") != "1",
    reason="offline integration test disabled by default",
)
def test_ingest_directory_with_local_embedding(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "sample.txt").write_text("多语言检索测试。" * 100, encoding="utf-8")
    count = ingest_directory(
        data_dir=data_dir,
        chroma_path=str(tmp_path / "chroma_db"),
        bm25_path=tmp_path / "bm25.pkl",
    )
    assert count > 0
