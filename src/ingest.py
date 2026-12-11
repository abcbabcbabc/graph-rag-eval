"""Document ingestion into Chroma and a persisted BM25 index."""

from __future__ import annotations

import hashlib
import pickle
from pathlib import Path
from typing import Any

import chromadb
import jieba
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from rank_bm25 import BM25Okapi

CHUNK_SIZE = 512
CHUNK_OVERLAP = 64
EMBEDDING_MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"
CHROMA_PATH = "./chroma_db"
BM25_INDEX_PATH = Path("./chroma_db/bm25_index.pkl")
COLLECTION_NAME = "documents"


def get_embedding_function() -> SentenceTransformerEmbeddingFunction:
    """Create the explicitly configured local sentence-transformers embedding function."""
    embedding_function = SentenceTransformerEmbeddingFunction(model_name=EMBEDDING_MODEL_NAME)
    if embedding_function is None:
        raise RuntimeError("embedding function must be explicitly configured")
    return embedding_function


def split_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into overlapping character chunks."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size")
    if not text:
        return []
    step = chunk_size - overlap
    return [text[start : start + chunk_size] for start in range(0, len(text), step)]


def read_documents(data_dir: Path = Path("data")) -> list[tuple[Path, str]]:
    """Read UTF-8 text and Markdown files from the data directory."""
    documents: list[tuple[Path, str]] = []
    for path in sorted(data_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in {".txt", ".md", ".markdown"}:
            documents.append((path, path.read_text(encoding="utf-8")))
    return documents


def _chunk_id(source: Path, ordinal: int, text: str) -> str:
    digest = hashlib.sha256(f"{source}:{ordinal}:{text}".encode()).hexdigest()[:16]
    return f"{source.stem}-{ordinal:06d}-{digest}"


def build_bm25_index(
    records: list[dict[str, str]], output_path: Path = BM25_INDEX_PATH
) -> None:
    """Build and pickle a BM25 index with chunk metadata."""
    tokenized = [list(jieba.cut(record["text"])) for record in records]
    index = BM25Okapi(tokenized)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as handle:
        pickle.dump({"index": index, "records": records, "tokenized": tokenized}, handle)


def ingest_directory(
    data_dir: Path = Path("data"),
    chroma_path: str = CHROMA_PATH,
    bm25_path: Path = BM25_INDEX_PATH,
) -> int:
    """Ingest all supported documents and return the number of stored chunks."""
    source_documents = read_documents(data_dir)
    records: list[dict[str, str]] = []
    for source, text in source_documents:
        for ordinal, chunk in enumerate(split_text(text)):
            records.append(
                {
                    "chunk_id": _chunk_id(source, ordinal, chunk),
                    "text": chunk,
                    "source": str(source),
                }
            )

    client: Any = chromadb.PersistentClient(path=chroma_path)
    collection: Any = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=get_embedding_function(),
    )
    if records:
        collection.upsert(
            ids=[record["chunk_id"] for record in records],
            documents=[record["text"] for record in records],
            metadatas=[
                {"chunk_id": record["chunk_id"], "source": record["source"]}
                for record in records
            ],
        )
    build_bm25_index(records, bm25_path)
    return len(records)


if __name__ == "__main__":
    ingest_directory()
