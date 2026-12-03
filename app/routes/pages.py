"""GET /api/pages: a cited page of an indexed PDF, rendered as PNG.

The document is named by its source_id or by a cited chunk, never by a path: the
file is looked up in the serving index build's record (app/services/page_renderer.py).
"""

from uuid import UUID

from fastapi import APIRouter, Depends, Query, Response
from fastapi.exceptions import RequestValidationError

from app.dependencies import Services, get_services
from app.models import ErrorResponse
from app.services.page_renderer import SOURCE_ID_PATTERN

router = APIRouter(prefix="/api", tags=["library"])

# A source_id names one version of one document, so its pages never change.
_IMMUTABLE = "public, max-age=31536000, immutable"


@router.get(
    "/pages",
    response_class=Response,
    responses={
        200: {"content": {"image/png": {}}, "description": "The page as PNG"},
        404: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
)
async def page_image(
    source_id: str | None = Query(None, pattern=SOURCE_ID_PATTERN, examples=["arxiv:1706.03762v7"]),
    page: int = Query(..., ge=1, le=100_000),
    dpi: int | None = Query(None, ge=50, le=200),
    chunk_id: UUID | None = Query(None, description="Highlight this cited chunk's lines"),
    services: Services = Depends(get_services),
) -> Response:
    """Page `page` of the document `source_id`, with the cited chunk `chunk_id` highlighted.

    Give `source_id`, `chunk_id`, or both: without `source_id` the page comes from the
    chunk's own document (citations from before chunk contract v2 have no source_id).
    404: unknown document or chunk, its PDF missing or changed since indexing, no such page.
    """
    if source_id is None and chunk_id is None:
        raise RequestValidationError(
            [
                {
                    "loc": ("query", "source_id"),
                    "msg": "give source_id or chunk_id",
                    "type": "missing",
                }
            ]
        )
    png = await services.page_renderer().render(
        source_id,
        page,
        dpi or services.settings.page_render_default_dpi,
        str(chunk_id) if chunk_id else None,
    )
    return Response(content=png, media_type="image/png", headers={"Cache-Control": _IMMUTABLE})
