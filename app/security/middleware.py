"""Authenticate and rate-limit every request before it reaches a route (pure ASGI).

Order per request:
1. /health and /health/live pass untouched (load balancers and probes have no key).
   So do the API docs (/docs, /redoc, /openapi.json) in dev; in prod they need a key.
2. Auth: with API_KEYS set, X-API-Key must match one of them, else 401.
   Without API_KEYS (dev only; prod refuses to start) every caller is let in and
   is known by its address.
3. Rate limit: one token from the caller's bucket for this route, else 429 with
   Retry-After.

Refusals use the standard ErrorResponse envelope with the request id, which
RequestIdMiddleware (outside this one) has already set. The caller's key name
is put on request.state.api_key_name for the routes and logs.
"""

from starlette.datastructures import Headers
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from app.config import Settings, get_logger, get_settings
from app.models import ErrorResponse
from app.security.auth import API_KEY_HEADER, ApiKeyAuthenticator, parse_api_keys
from app.security.rate_limit import RateLimiter, bucket_for

logger = get_logger(__name__)

_PUBLIC = {"/health", "/health/live"}
_DOCS = {"/docs", "/docs/oauth2-redirect", "/redoc", "/openapi.json"}


class ApiKeyRequiredError(RuntimeError):
    """ENVIRONMENT=prod without API_KEYS: the API would be open to anyone."""


def check_auth_config(settings: Settings) -> ApiKeyAuthenticator:
    """The authenticator for *settings*; called at startup so bad config fails fast.

    Raises:
        ApiKeyConfigError: if API_KEYS is malformed.
        ApiKeyRequiredError: if ENVIRONMENT=prod and no key is configured.
    """
    authenticator = ApiKeyAuthenticator(parse_api_keys(settings.api_keys))
    if not authenticator.enabled:
        if settings.environment == "prod":
            raise ApiKeyRequiredError(
                "ENVIRONMENT=prod needs API_KEYS: make a key with "
                "`python -m app.security.auth new-key NAME` and add its entry."
            )
        logger.warning(
            "API_KEYS is not set: the API accepts requests without a key (dev only). "
            "Set it before the API is reachable from anywhere but this machine."
        )
    return authenticator


class SecurityMiddleware:
    """API-key auth and per-key rate limits for every route but health checks."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or self._is_public(scope):
            await self.app(scope, receive, send)
            return
        state = scope["app"].state
        settings: Settings = getattr(state, "settings", None) or get_settings()
        authenticator = getattr(state, "authenticator", None)
        if authenticator is None:
            authenticator = state.authenticator = check_auth_config(settings)

        if authenticator.enabled:
            caller = authenticator.identify(Headers(scope=scope).get(API_KEY_HEADER))
            if caller is None:
                await self._refuse(scope, receive, send, 401)
                return
        else:
            client = scope.get("client")
            caller = f"addr:{client[0] if client else 'unknown'}"
        scope.setdefault("state", {})["api_key_name"] = caller

        if settings.rate_limit_enabled:
            services = getattr(state, "services", None)
            if services is not None:
                limiter = getattr(state, "rate_limiter", None)
                if limiter is None:
                    limiter = state.rate_limiter = RateLimiter(services.redis, settings)
                decision = await limiter.hit(caller, bucket_for(scope["method"], scope["path"]))
                if not decision.allowed:
                    await self._refuse(scope, receive, send, 429, decision.retry_after)
                    return
        await self.app(scope, receive, send)

    @staticmethod
    def _is_public(scope: Scope) -> bool:
        path = scope["path"].rstrip("/") or "/"
        if path in _PUBLIC:
            return True
        if path in _DOCS:
            settings = getattr(scope["app"].state, "settings", None) or get_settings()
            return settings.environment == "dev"
        return False

    @staticmethod
    async def _refuse(
        scope: Scope, receive: Receive, send: Send, status: int, retry_after: int = 0
    ) -> None:
        request_id = scope.get("state", {}).get("request_id")
        if status == 401:
            body = ErrorResponse(
                error="unauthorized",
                detail=f"Send a valid API key in the {API_KEY_HEADER} header.",
                request_id=request_id,
            )
            headers = {"WWW-Authenticate": f'ApiKey header="{API_KEY_HEADER}"'}
            logger.warning(
                "Refused %s %s: no valid API key.",
                scope["method"],
                scope["path"],
                extra={"request_id": request_id or "-"},
            )
        else:
            body = ErrorResponse(
                error="rate_limited",
                detail=f"Too many requests; try again in {retry_after} s.",
                request_id=request_id,
            )
            headers = {"Retry-After": str(retry_after)}
            logger.warning(
                "Rate limited %s %s for %s; retry in %d s.",
                scope["method"],
                scope["path"],
                scope.get("state", {}).get("api_key_name", "?"),
                retry_after,
                extra={"request_id": request_id or "-"},
            )
        response = JSONResponse(body.model_dump(), status_code=status, headers=headers)
        await response(scope, receive, send)
