"""POST /api/ingest: upload a PDF and queue it; poll GET /api/jobs/{job_id} for progress."""

from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, Request, UploadFile

from app.dependencies import Services, get_services
from app.models import ErrorResponse, IngestJobStatus

router = APIRouter(prefix="/api/ingest", tags=["ingest"])


@router.post(
    "",
    response_model=IngestJobStatus,
    status_code=202,
    responses={
        400: {"model": ErrorResponse},
        409: {"model": ErrorResponse},
        413: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
)
async def start_ingest(
    request: Request,
    file: Annotated[UploadFile, File(..., description="The book, as a PDF")],
    title: str = Form(..., description="Title used as the book's metadata key and in citations"),
    force_reingest: bool = Form(False, description="Replace the book if it is already indexed"),
    services: Services = Depends(get_services),
) -> IngestJobStatus:
    """Store the PDF and queue it for the ingest worker; returns at once with the job."""
    return await services.ingest_queue.submit(file, title, force_reingest, request.state.request_id) 
