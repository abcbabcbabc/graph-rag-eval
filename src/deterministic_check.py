"""Deterministic citation checks. This module deliberately has no LLM dependency."""

from __future__ import annotations

import re
from collections.abc import Iterable

from .models import Citation, Document


class CitationValidationError(ValueError):
    """Raised when a citation points to evidence absent from the retrieval result."""


def validate_citations(citations: Iterable[Citation], documents: Iterable[Document]) -> bool:
    """Validate every citation chunk id against the current evidence set."""
    available = {document.chunk_id for document in documents}
    invalid = [citation.chunk_id for citation in citations if citation.chunk_id not in available]
    if invalid:
        raise CitationValidationError("unknown citation chunk_id: " + ", ".join(invalid))
    return True


def check_citations(citations: Iterable[Citation], documents: Iterable[Document]) -> bool:
    """Return a boolean citation result without hiding the detailed validator."""
    try:
        return validate_citations(citations, documents)
    except CitationValidationError:
        return False


def validate_answer_citations(answer: str, documents: Iterable[Document]) -> bool:
    """Validate bracketed ``[[chunk_id]]`` references embedded in an answer."""
    document_ids = {document.chunk_id for document in documents}
    referenced = re.findall(r"\[\[([^\]]+)\]\]", answer)
    invalid = [chunk_id for chunk_id in referenced if chunk_id not in document_ids]
    if invalid:
        raise CitationValidationError("unknown citation chunk_id: " + ", ".join(invalid))
    return True
