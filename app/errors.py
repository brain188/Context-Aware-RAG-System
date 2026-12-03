"""Map internal exceptions to HTTP status codes and the ErrorResponse envelope.

Used by the FastAPI exception handlers and by the SSE stream, which can no
longer change the status code once streaming has started. 5xx details are
shown only in dev; stack traces never reach the client.
"""

from app.guardrails.input_guard import InputRejectedError
from app.llm import LLMError, LLMSafetyBlockError
from app.models import ErrorResponse
from app.prompts import PromptNotFoundError
from app.retrieval.errors import RetrievalError


class IngestRequestError(ValueError):
    """An ingest request carries a file that cannot be ingested."""


class IngestConflictError(ValueError):
    """The book is already indexed, and the request did not ask to replace it."""


class UploadTooLargeError(ValueError):
    """The uploaded file is over INGEST_MAX_UPLOAD_MB."""


class IngestUnavailableError(RuntimeError):
    """The ingest queue (Redis) cannot be reached, so no job can be queued."""


class NotFoundError(LookupError):
    """The requested resource does not exist."""


class PrivateModeUnavailableError(ValueError):
    """A private query was asked for, but no local Ollama model is configured."""


class FeedbackRejectedError(ValueError):
    """Feedback that contradicts its query (e.g. a chunk the answer did not cite)."""


class FeedbackUnavailableError(RuntimeError):
    """Feedback is stored in Postgres, which is not configured or not reachable."""


# Most specific first; the first isinstance match wins.
_MAPPING: list[tuple[type[Exception], int, str]] = [
    (InputRejectedError, 400, "input_rejected"),
    (IngestRequestError, 400, "invalid_ingest_request"),
    (PrivateModeUnavailableError, 400, "private_mode_unavailable"),
    (NotFoundError, 404, "not_found"),
    (IngestConflictError, 409, "already_ingested"),
    (UploadTooLargeError, 413, "upload_too_large"),
    (IngestUnavailableError, 503, "ingest_unavailable"),
    (FeedbackRejectedError, 422, "invalid_feedback"),
    (FeedbackUnavailableError, 503, "feedback_unavailable"),
    # The provider refused this content: rephrasing can help, retrying cannot.
    (LLMSafetyBlockError, 422, "llm_safety_block"),
    (LLMError, 502, "llm_unavailable"),
    (RetrievalError, 503, "retrieval_unavailable"),
    (PromptNotFoundError, 500, "configuration_error"),
]


# Exception types with a defined status; main.py registers a handler for each.
MAPPED_EXCEPTIONS: tuple[type[Exception], ...] = tuple(t for t, _, _ in _MAPPING)


def error_response(
    exc: Exception, request_id: str | None, show_details: bool
) -> tuple[int, ErrorResponse]:
    """Return (status code, body) for *exc*."""
    for exc_type, status, code in _MAPPING:
        if isinstance(exc, exc_type):
            detail = str(exc) if status < 500 or show_details else None
            if isinstance(exc, InputRejectedError):
                code = f"{code}:{exc.reason}"
            return status, ErrorResponse(error=code, detail=detail, request_id=request_id)
    return 500, ErrorResponse(
        error="internal_error",
        detail=f"{type(exc).__name__}: {exc}" if show_details else None,
        request_id=request_id,
    )
