"""Add up LLM token usage per request, so each query log row carries its own tokens.

Every provider call already reports its usage through base.log_result() with the
request id; the ledger sums those calls per model for the requests that opened an
entry. One query makes several calls (follow-up rewrite, cache check, grading,
search rewrite, answer) across two or three models, and cost accounting (TASKLIST
4.8) prices them per model, so the totals stay split by model.
"""

from pydantic import BaseModel


class ModelUsage(BaseModel):
    """Calls and tokens one request spent on one model.

    Providers that report no usage count as a call with zero tokens, so tokens are
    a lower bound when a provider omits them.
    """

    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0


class UsageLedger:
    """Running usage totals for the requests being tracked, keyed by request id.

    Calls for a request id with no open entry (an eval judge call, a health probe)
    are ignored, and close() removes the entry, so nothing accumulates.
    """

    def __init__(self) -> None:
        self._open: dict[str, dict[str, ModelUsage]] = {}

    def open(self, request_id: str) -> None:
        """Start counting calls made for *request_id*."""
        self._open.setdefault(request_id, {})

    def add(
        self, request_id: str, model: str, input_tokens: int | None, output_tokens: int | None
    ) -> None:
        """Count one finished call; a no-op unless *request_id* is open."""
        totals = self._open.get(request_id)
        if totals is None:
            return
        usage = totals.setdefault(model, ModelUsage())
        usage.calls += 1
        usage.input_tokens += input_tokens or 0
        usage.output_tokens += output_tokens or 0

    def close(self, request_id: str) -> dict[str, ModelUsage]:
        """Stop counting and return the per-model totals (empty if never opened)."""
        return self._open.pop(request_id, {})


# One per process: provider clients report into it, and RagPipeline opens and closes entries.
usage_ledger = UsageLedger()
