"""Production auth requirement and Redis rate limiter middleware."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from vikingrag.api.app import CorrelationMiddleware
from vikingrag.api.errors import register_exception_handlers
from vikingrag.api.middleware.rate_limit import RateLimitMiddleware
from vikingrag.api.routers import health_router
from vikingrag.settings.config import Settings, clear_settings_cache


def test_production_api_requires_auth_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VIKINGRAG_APP_ENV", "production")
    monkeypatch.setenv("VIKINGRAG_APP_PROCESS_ROLE", "api")
    monkeypatch.setenv("VIKINGRAG_AUTH_ENABLED", "false")
    monkeypatch.setenv("VIKINGRAG_LLM_PROVIDER", "openai_compatible")
    monkeypatch.setenv("VIKINGRAG_EMBEDDING_PROVIDER", "openai_compatible")
    monkeypatch.setenv("VIKINGRAG_RETRIEVAL_ASSESSOR_PROVIDER", "openai_compatible")
    clear_settings_cache()
    with pytest.raises(Exception, match="AUTH_ENABLED"):
        Settings()


def test_production_migrate_role_skips_auth_requirement(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VIKINGRAG_APP_ENV", "production")
    monkeypatch.setenv("VIKINGRAG_APP_PROCESS_ROLE", "migrate")
    monkeypatch.setenv("VIKINGRAG_AUTH_ENABLED", "false")
    clear_settings_cache()
    settings = Settings()
    assert settings.auth.enabled is False


@asynccontextmanager
async def _noop_lifespan(_app: FastAPI) -> AsyncIterator[None]:
    yield


def _rate_app(
    *,
    settings: Settings,
    redis: object,
) -> FastAPI:
    app = FastAPI(lifespan=_noop_lifespan)
    app.state.settings = settings
    app.state.redis = redis

    @app.get("/v1/ping")
    async def ping() -> dict[str, str]:
        return {"status": "ok"}

    app.add_middleware(CorrelationMiddleware)
    app.add_middleware(
        RateLimitMiddleware,
        settings_getter=lambda request: request.app.state.settings,
        redis_getter=lambda request: request.app.state.redis,
    )
    register_exception_handlers(app)
    app.include_router(health_router)
    return app


@pytest.mark.asyncio
async def test_rate_limiter_returns_429(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    del tmp_path
    monkeypatch.setenv("VIKINGRAG_APP_ENV", "test")
    monkeypatch.setenv("VIKINGRAG_AUTH_RATE_LIMIT_PER_MINUTE", "2")
    monkeypatch.setenv("VIKINGRAG_AUTH_RATE_LIMIT_ENABLED", "true")
    clear_settings_cache()
    settings = Settings()

    redis_client = MagicMock()
    redis_client.incr = AsyncMock(side_effect=[1, 2, 3])
    redis_client.expire = AsyncMock()
    redis_client.ttl = AsyncMock(return_value=30)
    redis = MagicMock()
    redis.client = redis_client

    app = _rate_app(settings=settings, redis=redis)
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        assert (await client.get("/v1/ping")).status_code == 200
        assert (await client.get("/v1/ping")).status_code == 200
        limited = await client.get("/v1/ping")
        assert limited.status_code == 429
        assert limited.headers.get("retry-after") == "30"
        # Health stays open
        assert (await client.get("/health/live")).status_code == 200


@pytest.mark.asyncio
async def test_rate_limiter_fail_open_outside_production(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VIKINGRAG_APP_ENV", "test")
    monkeypatch.setenv("VIKINGRAG_AUTH_RATE_LIMIT_ENABLED", "true")
    clear_settings_cache()
    settings = Settings()
    redis = MagicMock()
    redis.client = MagicMock()
    redis.client.incr = AsyncMock(side_effect=RuntimeError("down"))

    app = _rate_app(settings=settings, redis=redis)
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        ok = await client.get("/v1/ping")
        assert ok.status_code == 200


@pytest.mark.asyncio
async def test_rate_limiter_fail_closed_in_production(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VIKINGRAG_APP_ENV", "production")
    monkeypatch.setenv("VIKINGRAG_APP_PROCESS_ROLE", "api")
    monkeypatch.setenv("VIKINGRAG_AUTH_ENABLED", "true")
    monkeypatch.setenv("VIKINGRAG_AUTH_API_KEY", "secret")
    monkeypatch.setenv("VIKINGRAG_LLM_PROVIDER", "openai_compatible")
    monkeypatch.setenv("VIKINGRAG_EMBEDDING_PROVIDER", "openai_compatible")
    monkeypatch.setenv("VIKINGRAG_RETRIEVAL_ASSESSOR_PROVIDER", "openai_compatible")
    monkeypatch.setenv("VIKINGRAG_AUTH_RATE_LIMIT_ENABLED", "true")
    clear_settings_cache()
    settings = Settings()
    redis = MagicMock()
    redis.client = MagicMock()
    redis.client.incr = AsyncMock(side_effect=RuntimeError("down"))

    app = _rate_app(settings=settings, redis=redis)
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get("/v1/ping")
        assert resp.status_code == 503
