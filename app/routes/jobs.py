"""GET /api/jobs/{job_id}: state, stage and progress of an ingest job."""

from fastapi import APIRouter, Depends

from app.dependencies import Services, get_services
from app.errors import NotFoundError
from app.models import ErrorResponse, IngestJobStatus

router = APIRouter(prefix="/api/jobs", tags=["ingest"])


@router.get(
    "/{job_id}",
    response_model=IngestJobStatus,
    responses={404: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
)
async def job_status(job_id: str, services: Services = Depends(get_services)) -> IngestJobStatus:
    """Where the job is: queued, running (with stage and progress), succeeded or failed."""
    status = await services.ingest_queue.get(job_id)
    if status is None:
        raise NotFoundError(f"No ingest job {job_id} (unknown, or older than its retention).")
    return status
