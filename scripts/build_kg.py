"""Build the offline knowledge graph from the documents under ``data/``."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

# Make ``python scripts/build_kg.py`` behave like ``python -m scripts.build_kg``.
if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ingest import _chunk_id, read_documents, split_text
from src.kg_extract import DEFAULT_CACHE_DIR, _cache_path, extract_triples
from src.kg_store import (
    DEFAULT_STORE_PATH,
    DEFAULT_TRIPLES_PATH,
    build_graph_from_triples,
)
from src.llm import LLMClient
from src.models import Document

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")


def load_chunk_documents(data_dir: Path) -> list[Document]:
    """Read supported files and split them using the ingest module's logic."""
    documents: list[Document] = []
    for source, text in read_documents(data_dir):
        for ordinal, chunk in enumerate(split_text(text)):
            documents.append(
                Document(
                    chunk_id=_chunk_id(source, ordinal, chunk),
                    text=chunk,
                    source=str(source),
                )
            )
    return documents


def count_cache_hits(documents: list[Document], cache_dir: Path) -> int:
    """Count chunks whose extraction result already exists in the cache."""
    return sum(_cache_path(cache_dir, document.chunk_id).exists() for document in documents)


def dry_run_summary(documents: list[Document], cache_dir: Path) -> tuple[int, int]:
    """Return total chunks and cache hits without invoking an LLM."""
    return len(documents), count_cache_hits(documents, cache_dir)


def _openai_generator(model_name: str, api_key: str) -> Callable[[str], str]:
    """Create an OpenAI-backed prompt callable for ``LLMClient``."""
    from openai import OpenAI

    client = OpenAI(
        api_key=api_key,
        base_url=(
            os.getenv("LLM_BASE_URL_KG")
            or os.getenv("DASHSCOPE_BASE_URL")
            or os.getenv("LLM_BASE_URL")
            or None
        ),
    )

    def generate(prompt: str) -> str:
        response: Any = client.chat.completions.create(
            model=model_name,
            temperature=0,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.choices[0].message.content or "[]"

    return generate


def build_kg(
    data_dir: Path = ROOT / "data",
    cache_dir: Path = ROOT / DEFAULT_CACHE_DIR,
    store_path: Path = ROOT / DEFAULT_STORE_PATH,
    triples_path: Path = ROOT / DEFAULT_TRIPLES_PATH,
    *,
    dry_run: bool = False,
) -> tuple[int, int]:
    """Extract triples and persist the graph, or report dry-run counts."""
    documents = load_chunk_documents(data_dir)
    total, cache_hits = dry_run_summary(documents, cache_dir)
    if dry_run:
        print(f"将抽取 {total} 个 chunk、预计缓存命中 {cache_hits} 个")
        return total, cache_hits

    model_name = os.getenv("LLM_MODEL_KG", "")
    api_key = (
        os.getenv("LLM_API_KEY_KG")
        or os.getenv("DASHSCOPE_API_KEY")
        or os.getenv("OPENAI_API_KEY", "")
    )
    if not model_name or not api_key:
        raise RuntimeError(
            "LLM_MODEL_KG and one of LLM_API_KEY_KG, DASHSCOPE_API_KEY, or OPENAI_API_KEY "
            "are required for KG extraction"
        )

    budget = sum(len(doc.text) + 256 for doc in documents)
    llm = LLMClient(model=_openai_generator(model_name, api_key), budget=budget)
    triples = extract_triples(documents, llm, cache_dir)
    build_graph_from_triples(triples, store_path)
    triples_path.parent.mkdir(parents=True, exist_ok=True)
    from src.kg_store import export_graph_triples

    export_graph_triples(triples, triples_path)
    return total, cache_hits


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="count chunks and cache hits only")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / DEFAULT_CACHE_DIR)
    parser.add_argument("--store-path", type=Path, default=ROOT / DEFAULT_STORE_PATH)
    parser.add_argument("--triples-path", type=Path, default=ROOT / DEFAULT_TRIPLES_PATH)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    total, cache_hits = build_kg(
        data_dir=args.data_dir,
        cache_dir=args.cache_dir,
        store_path=args.store_path,
        triples_path=args.triples_path,
        dry_run=args.dry_run,
    )
    if not args.dry_run:
        triples = json.loads(args.triples_path.read_text(encoding="utf-8"))
        print(
            f"KG 构建完成：处理 {total} 个 chunk（缓存命中 {cache_hits} 个），"
            f"抽取 {len(triples)} 条三元组，输出到 {args.triples_path}"
        )


if __name__ == "__main__":
    main()
