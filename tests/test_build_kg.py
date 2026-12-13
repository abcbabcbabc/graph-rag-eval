from pathlib import Path

from scripts.build_kg import build_kg, load_chunk_documents
from src.kg_extract import _cache_path


def test_build_kg_dry_run_counts_chunks_and_cache_hits(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "notes.txt").write_text("A" * 700, encoding="utf-8")
    cache_dir = tmp_path / "kg_cache"
    documents = load_chunk_documents(data_dir)
    cache_dir.mkdir()
    _cache_path(cache_dir, documents[0].chunk_id).write_text("[]", encoding="utf-8")

    total, hits = build_kg(data_dir=data_dir, cache_dir=cache_dir, dry_run=True)

    assert total == 2
    assert hits == 1
