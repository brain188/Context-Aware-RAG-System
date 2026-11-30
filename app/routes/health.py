"""GET /health (readiness: dependencies reachable) and GET /health/live (process up).

Status: healthy when everything is reachable; degraded when Redis or the
metadata store is down (sessions, the cache, or query log rows degrade; answers
still work); unhealthy (503) when Qdrant or the embedding model is unavailable.
"""

import asyncio
from collections.abc import Awaitable

from fastapi import APIRouter, Depends, Response

from app.dependencies import Services, get_services
from app.models import DependencyStatus, HealthResponse
from app.services.index_version import resolve_collection

router = APIRouter(tags=["health"])


async def _check(probe: Awaitable[object], timeout: float) -> DependencyStatus:
    """Run *probe*; any failure or timeout is reported, never raised."""
    try:
        await asyncio.wait_for(probe, timeout=timeout)
    except TimeoutError:
        return DependencyStatus(healthy=False, detail=f"no response within {timeout}s")
    except Exception as exc:
        return DependencyStatus(healthy=False, detail=f"{type(exc).__name__}: {exc}")
    return DependencyStatus(healthy=True)


@router.get("/health", response_model=HealthResponse)
async def health(response: Response, services: Services = Depends(get_services)) -> HealthResponse:
    """Check Qdrant (collection exists), Redis (ping), the embedding model (encodes), and
    the metadata store (SELECT 1) when one is configured."""
    timeout = services.settings.health_timeout_seconds
    loop = asyncio.get_running_loop()
    qdrant, redis, model, database = await asyncio.gather(
        _check(_index_build(services), timeout),
        _check(services.redis.ping(), timeout),
        _check(loop.run_in_executor(None, services.embedder.embed_query, "health"), timeout),
        _optional(services.database.ping() if services.database else None, timeout),
    )
    optional_ok = redis.healthy and (database is None or database.healthy)
    if qdrant.healthy and model.healthy:
        status = "healthy" if optional_ok else "degraded"
    else:
        status = "unhealthy"
        response.status_code = 503
    return HealthResponse(
        status=status, qdrant=qdrant, redis=redis, embedding_model=model, database=database
    )


async def _index_build(services: Services) -> None:
    """Fetch the index build's info; the alias is resolved first, as collection calls need."""
    build = await resolve_collection(services.qdrant, services.settings.qdrant_collection)
    await services.qdrant.get_collection(build)


async def _optional(probe: Awaitable[object] | None, timeout: float) -> DependencyStatus | None:
    """_check for a dependency that may not be configured (None: nothing to check)."""
    return None if probe is None else await _check(probe, timeout)


@router.get("/health/live")
async def live() -> dict[str, str]:
    """Liveness: the process is serving requests."""
    return {"status": "alive"}
