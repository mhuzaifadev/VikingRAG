"""Redis fixed-window rate limiter for /v1/* HTTP routes."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from typing import Any

from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.responses import JSONResponse

from vikingrag.observability.logging import get_logger

logger = get_logger(__name__)

_SKIP_PREFIXES = (
    "/health",
    "/v1/health",
    "/docs",
    "/redoc",
    "/openapi.json",
)


def _client_key(request: Request) -> str:
    auth = request.headers.get("authorization") or ""
    api_key = request.headers.get("x-api-key") or ""
    if auth.lower().startswith("bearer "):
        token = auth[7:].strip()
        if token:
            digest = hashlib.sha256(token.encode("utf-8")).hexdigest()[:16]
            return f"vikingrag:rl:key:{digest}"
    if api_key.strip():
        digest = hashlib.sha256(api_key.strip().encode("utf-8")).hexdigest()[:16]
        return f"vikingrag:rl:key:{digest}"
    peer = request.client.host if request.client else "unknown"
    return f"vikingrag:rl:ip:{peer}"


class RateLimitMiddleware(BaseHTTPMiddleware):
    def __init__(
        self,
        app: Any,
        *,
        settings_getter: Callable[[Request], Any],
        redis_getter: Callable[[Request], Any],
    ) -> None:
        super().__init__(app)
        self._settings_getter = settings_getter
        self._redis_getter = redis_getter

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        path = request.url.path
        if any(path == p or path.startswith(p + "/") for p in _SKIP_PREFIXES):
            return await call_next(request)

        settings = self._settings_getter(request)
        auth = settings.auth
        if not getattr(auth, "rate_limit_enabled", True):
            return await call_next(request)

        limit = int(getattr(auth, "rate_limit_per_minute", 60) or 60)
        if limit < 1:
            return await call_next(request)

        redis_wrapper = self._redis_getter(request)
        is_production = str(settings.app.env) == "production"
        key = _client_key(request)
        try:
            if redis_wrapper is None or getattr(redis_wrapper, "client", None) is None:
                raise RuntimeError("redis_not_configured")
            client = redis_wrapper.client
            count = await client.incr(key)
            if count == 1:
                await client.expire(key, 60)
            if int(count) > limit:
                ttl = await client.ttl(key)
                retry_after = str(max(1, int(ttl) if ttl and ttl > 0 else 60))
                return JSONResponse(
                    status_code=429,
                    content={
                        "error": "rate_limited",
                        "message": f"Rate limit exceeded ({limit}/minute)",
                    },
                    headers={"Retry-After": retry_after},
                )
        except Exception as exc:
            if is_production:
                logger.error("rate_limit_redis_failed", error=str(exc))
                return JSONResponse(
                    status_code=503,
                    content={
                        "error": "rate_limit_unavailable",
                        "message": "Rate limiter unavailable",
                    },
                )
            logger.warning("rate_limit_fail_open", error=str(exc))
        return await call_next(request)
