"""POST /api/feedback: thumbs up/down on an answer, stored next to its query log row."""

from fastapi import APIRouter, Depends, Request, status

from app.dependencies import Services, get_services
from app.models import ErrorResponse, FeedbackReceipt, FeedbackRequest
from app.services.feedback import FeedbackService

router = APIRouter(prefix="/api", tags=["feedback"])


@router.post(
    "/feedback",
    response_model=FeedbackReceipt,
    status_code=status.HTTP_201_CREATED,
    responses={
        404: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
)
async def feedback(
    body: FeedbackRequest, request: Request, services: Services = Depends(get_services)
) -> FeedbackReceipt:
    """Record a verdict on the answer to `request_id` (the answer's own request id).

    `chunk_id`, when set, is the citation the reader opened; it must be one the answer
    cited. 404: no query with that id was logged. 503: Postgres is not configured or down.
    """
    service = FeedbackService(services.database, services.settings)
    return await service.submit(body, request.state.request_id)
