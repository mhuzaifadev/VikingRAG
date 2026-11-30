"""SDK ask/explain derive ACL from Settings.auth (server-derived)."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

from vikingrag.application.answer.generate import intersect_document_scope
from vikingrag.client import VikingRAGClient
from vikingrag.domain.models.answer import AnswerResponse, AnswerStatus, ExecutionMode
from vikingrag.domain.models.document import DocumentId
from vikingrag.settings.config import AuthSettings, Settings


def _client_with_auth(allowed: str | None, *, enabled: bool = True) -> VikingRAGClient:
    settings = Settings()
    object.__setattr__(
        settings,
        "auth",
        AuthSettings(
            enabled=enabled,
            api_key="k" if enabled else "",
            allowed_document_ids=allowed,
        ),
    )
    return VikingRAGClient(
        settings=settings,
        database=MagicMock(),
        embedding=MagicMock(),
        llm=MagicMock(),
        object_store=MagicMock(),
        search_service=MagicMock(),
        list_service=MagicMock(),
        grep_service=MagicMock(),
        read_service=MagicMock(),
        search_plus=MagicMock(),
    )


@pytest.mark.asyncio
async def test_ask_passes_intersected_auth_scope() -> None:
    allowed = uuid4()
    other = uuid4()
    client = _client_with_auth(str(allowed))
    gen = MagicMock()
    gen.generate = AsyncMock(
        return_value=AnswerResponse(
            query_id=uuid4(),
            status=AnswerStatus.ANSWERED,
            answer="ok",
            execution_mode=ExecutionMode.VIKINGRAG,
        )
    )
    client._answer_generator = gen  # type: ignore[attr-defined]

    await client.ask("q?", document_ids=[allowed, other])
    call = gen.generate.await_args
    assert call is not None
    assert call.kwargs["permitted_document_ids"] == frozenset({DocumentId(allowed)})


@pytest.mark.asyncio
async def test_ask_unrestricted_when_auth_disabled() -> None:
    client = _client_with_auth("", enabled=False)
    gen = MagicMock()
    gen.generate = AsyncMock(
        return_value=AnswerResponse(
            query_id=uuid4(),
            status=AnswerStatus.ANSWERED,
            answer="ok",
            execution_mode=ExecutionMode.VIKINGRAG,
        )
    )
    client._answer_generator = gen  # type: ignore[attr-defined]
    doc = uuid4()
    await client.ask("q?", document_ids=[doc])
    call = gen.generate.await_args
    assert call is not None
    assert call.kwargs["permitted_document_ids"] == frozenset({DocumentId(doc)})


@pytest.mark.asyncio
async def test_explain_uses_settings_auth_not_caller_kwarg(monkeypatch: pytest.MonkeyPatch) -> None:
    allowed = uuid4()
    client = _client_with_auth(str(allowed))
    captured: dict[str, object] = {}

    async def _fake_explain(
        database: object, *, query_id: object, permitted_document_ids: object
    ) -> object:
        captured["permitted"] = permitted_document_ids
        return MagicMock()

    monkeypatch.setattr("vikingrag.client.explain_query_run", _fake_explain)
    await client.explain(uuid4())
    assert captured["permitted"] == frozenset({DocumentId(allowed)})


def test_intersect_helpers_match_api_semantics() -> None:
    a, b = DocumentId(uuid4()), DocumentId(uuid4())
    assert intersect_document_scope(None, ()) is None
    assert intersect_document_scope(None, (a,)) == frozenset({a})
    assert intersect_document_scope(frozenset({a, b}), (a,)) == frozenset({a})
    assert intersect_document_scope(frozenset(), (a,)) == frozenset()
