"""Structured JSON logging helpers for research requests."""

from __future__ import annotations

import json
import logging
import sys
from typing import Any


class JsonFormatter(logging.Formatter):
    """Serialize structured log records as one JSON object per line."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for field in (
            "request_id",
            "node_traces",
            "token_used",
            "elapsed_ms",
            "final_state",
        ):
            value = getattr(record, field, None)
            if value is not None:
                payload[field] = value
        return json.dumps(payload, ensure_ascii=False, default=str)


def configure_logging() -> logging.Logger:
    """Configure and return the application logger with a JSON stream handler."""
    logger = logging.getLogger("veritasrag")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(JsonFormatter())
        logger.addHandler(handler)
    logger.propagate = False
    return logger


def log_request(
    logger: logging.Logger,
    *,
    request_id: str,
    node_traces: list[dict[str, Any]],
    token_used: int,
    elapsed_ms: float,
    final_state: str,
) -> None:
    """Write one structured record for a completed research request."""
    logger.info(
        "research request completed",
        extra={
            "request_id": request_id,
            "node_traces": node_traces,
            "token_used": token_used,
            "elapsed_ms": elapsed_ms,
            "final_state": final_state,
        },
    )
