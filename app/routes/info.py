"""GET /api/info: what this API offers (models, private mode), so clients can adapt."""

from fastapi import APIRouter, Depends

from app.dependencies import Services, get_services
from app.models import ApiInfo

router = APIRouter(prefix="/api", tags=["library"])


@router.get("/info", response_model=ApiInfo)
async def info(services: Services = Depends(get_services)) -> ApiInfo:
    """The default answering model, and the private (local Ollama) model if configured."""
    settings = services.settings
    private = services.private_pipeline
    return ApiInfo(
        model=f"{settings.llm_provider}:{settings.llm_generation_model}",
        private_model=f"ollama:{private.llm_model}" if private is not None else None,
    )
