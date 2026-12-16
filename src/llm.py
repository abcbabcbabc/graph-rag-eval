"""Small model-client abstraction with deterministic token budgeting."""

from __future__ import annotations

import os
from collections.abc import Callable

FALLBACK_ANSWER = "无可靠引用，答案为模型常识，仅供参考"


class LLMClient:
    """Wrap a callable model and enforce a per-query input-token budget."""

    def __init__(
        self, model: Callable[[str], str] | None = None, budget: int | None = None
    ) -> None:
        self.model = model or (lambda prompt: prompt)
        configured = os.getenv("TOKEN_BUDGET_PER_QUERY", "8000")
        self.budget = budget if budget is not None else int(configured)
        self.token_used = 0
        self.budget_exceeded = False

    @staticmethod
    def count_tokens(text: str) -> int:
        """Estimate tokens conservatively, including one token per CJK character."""
        return len(text)

    def generate(self, prompt: str) -> str:
        requested = self.count_tokens(prompt)
        if self.token_used + requested > self.budget:
            self.budget_exceeded = True
            return FALLBACK_ANSWER
        self.token_used += requested
        return self.model(prompt)

    def reset(self) -> None:
        self.token_used = 0
        self.budget_exceeded = False
