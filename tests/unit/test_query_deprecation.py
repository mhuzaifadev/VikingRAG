"""POST /v1/query is a deprecated alias of /v1/answers."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from vikingrag.api.app import CorrelationMiddleware
from vikingrag.api.errors import register_exception_handlers
from vikingrag.api.routers import answers_router, documents_router, experience_router
from vikingrag.domain.models.answer import AnswerResponse, AnswerStatus, ExecutionMode
from vikingrag.infrastructure.object_store.local import LocalObjectStore
from vikingrag.settings.config import Settings, clear_settings_cache


@asynccontextmanager
async def _noop_lifespan(_app: FastAPI) -> AsyncIterator[None]:
    yield


def _app(settings: Settings, tmp_path: Path) -> FastAPI:
    app = FastAPI(lifespan=_noop_lifespan)
    app.state.settings = settings
    app.state.object_store = LocalObjectStore(tmp_path / "objects")
    app.state.database = AsyncMock()
    app.state.redis = AsyncMock()
    app.state.embedding_provider = None
    app.state.llm_provider = None
    app.add_middleware(CorrelationMiddleware)
    register_exception_handlers(app)
    app.include_router(answers_router)
    app.include_router(documents_router)
    app.include_router(experience_router)
    return app


@pytest.mark.asyncio
async def test_query_emits_deprecation_headers(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("VIKINGRAG_APP_ENV", "test")
    monkeypatch.setenv("VIKINGRAG_AUTH_ENABLED", "false")
    monkeypatch.setenv("VIKINGRAG_RETRIEVAL_ALLOW_SCRIPTED_ASSESSOR", "true")
    clear_settings_cache()
    settings = Settings()
    app = _app(settings, tmp_path)

    fake = MagicMock()
    fake.generate = AsyncMock(
        return_value=AnswerResponse(
            query_id=uuid4(),
            status=AnswerStatus.ANSWERED,
            answer="ok",
            execution_mode=ExecutionMode.VIKINGRAG,
        )
    )

    monkeypatch.setattr(
        "vikingrag.api.routers.answers._answer_generator",
        lambda request: fake,
    )

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post("/v1/query", json={"question": "hi"})
        assert resp.status_code == 200
        assert resp.headers.get("deprecation") == "true"
        assert "/v1/answers" in resp.headers.get("link", "")
