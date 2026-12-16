"""Rebuild the local Chroma and BM25 indexes with the configured embedding model."""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HOME", str(ROOT / ".hf_cache"))

from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction  # noqa: E402

from src import ingest  # noqa: E402

CHROMA_PATH = ROOT / "chroma_db"


def rebuild_index() -> int:
    """Delete stale local indexes and ingest all supported data files."""
    embedding_function = ingest.get_embedding_function()
    if not isinstance(embedding_function, SentenceTransformerEmbeddingFunction):
        raise RuntimeError("embedding function must be an explicit sentence-transformers function")
    if CHROMA_PATH.exists():
        shutil.rmtree(CHROMA_PATH)
    return ingest.ingest_directory(
        data_dir=ROOT / "data",
        chroma_path=str(CHROMA_PATH),
        bm25_path=CHROMA_PATH / "bm25_index.pkl",
    )


def main() -> None:
    count = rebuild_index()
    print(f"重建完成：写入 {count} 个 chunk，embedding=paraphrase-multilingual-MiniLM-L12-v2")


if __name__ == "__main__":
    main()
