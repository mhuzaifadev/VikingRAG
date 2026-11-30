"""SSE StreamEvent formatting and generate_stream wiring."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

from vikingrag.application.answer.generate import AnswerGenerator
from vikingrag.application.answer.stream import StreamEvent, StreamEventType, format_sse_bytes
from vikingrag.application.budget import CancellationError
from vikingrag.domain.models.answer import (
    AnswerRequest,
    AnswerResponse,
    AnswerStatus,
    ExecutionMode,
)
from vikingrag.settings.config import Settings


def test_stream_event_sse_format() -> None:
    event = StreamEvent(type=StreamEventType.DONE, data={"ok": True})
    text = event.to_sse()
    assert text.startswith("event: done\n")
    assert '"ok":true' in text.replace(" ", "")
    assert format_sse_bytes(event).endswith(b"\n\n")


@pytest.mark.asyncio
async def test_generate_stream_emits_answer_and_done() -> None:
    settings = Settings()
    gen = AnswerGenerator(
        llm=MagicMock(),
        search=MagicMock(),
        list_service=MagicMock(),
        grep_service=MagicMock(),
        read_service=MagicMock(),
        settings=settings,
        search_plus=None,
        assessor=MagicMock(),
    )
    response = AnswerResponse(
        query_id=uuid4(),
        status=AnswerStatus.ANSWERED,
        answer="hello",
        execution_mode=ExecutionMode.VIKINGRAG,
        route="agentic",
        trace_events=({"event_type": "Search", "ok": True},),
    )
    gen.generate = AsyncMock(return_value=response)  # type: ignore[method-assign]

    events = [
        e
        async for e in gen.generate_stream(
            AnswerRequest(question="What fee?", execution_mode=ExecutionMode.VIKINGRAG)
        )
    ]
    types = [e.type for e in events]
    assert StreamEventType.TRACE in types
    assert StreamEventType.ANSWER in types
    assert types[-1] is StreamEventType.DONE
    assert events[-1].data["ok"] is True


@pytest.mark.asyncio
async def test_generate_stream_cancel_emits_error() -> None:
    settings = Settings()
    gen = AnswerGenerator(
        llm=MagicMock(),
        search=MagicMock(),
        list_service=MagicMock(),
        grep_service=MagicMock(),
        read_service=MagicMock(),
        settings=settings,
        assessor=MagicMock(),
    )

    async def _boom(*_a: object, **_k: object) -> AnswerResponse:
        raise CancellationError()

    gen.generate = _boom  # type: ignore[method-assign]
    events = [
        e
        async for e in gen.generate_stream(
            AnswerRequest(question="What fee?", execution_mode=ExecutionMode.VIKINGRAG)
        )
    ]
    assert events[0].type is StreamEventType.ERROR
    assert events[0].data["code"] == "cancelled"
    assert events[-1].type is StreamEventType.DONE
    assert events[-1].data["ok"] is False


@pytest.mark.asyncio
async def test_cancel_event_checked_at_generate_start() -> None:
    settings = Settings()
    gen = AnswerGenerator(
        llm=MagicMock(),
        search=MagicMock(),
        list_service=MagicMock(),
        grep_service=MagicMock(),
        read_service=MagicMock(),
        settings=settings,
        assessor=MagicMock(),
    )
    cancel = asyncio.Event()
    cancel.set()
    with pytest.raises(CancellationError):
        await gen.generate(
            AnswerRequest(question="What fee?", execution_mode=ExecutionMode.VIKINGRAG),
            cancel_event=cancel,
        )
