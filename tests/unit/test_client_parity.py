"""Client method parity: strategy, max_rounds, delete, typed index."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

from vikingrag.application.indexing import IndexingMetrics, IndexResult
from vikingrag.client import VikingRAGClient
from vikingrag.domain.models.answer import AnswerResponse, AnswerStatus, ExecutionMode
from vikingrag.domain.models.document import DocumentId, DocumentStatus, IngestionStrategy
from vikingrag.domain.models.representation import IndexStage
from vikingrag.ingestion.types import IngestionResult
from vikingrag.settings.config import Settings


def _client() -> VikingRAGClient:
    return VikingRAGClient(
        settings=Settings(),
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
async def test_ingest_forwards_strategy() -> None:
    client = _client()
    doc_id = DocumentId(uuid4())
    svc = MagicMock()
    svc.ingest = AsyncMock(
        return_value=IngestionResult(
            document_id=doc_id,
            content_hash="abc",
            status="ready",
            skipped=False,
            strategy=IngestionStrategy.REPLACE,
            structural_node_count=1,
            chunk_count=1,
            ingestion_id="i1",
            duration_ms=1.0,
        )
    )
    client._document_service = svc  # type: ignore[attr-defined]
    ref = await client.ingest(b"hello", filename="a.md", strategy=IngestionStrategy.REPLACE)
    assert ref.id == doc_id
    assert svc.ingest.await_args.kwargs["strategy"] is IngestionStrategy.REPLACE


@pytest.mark.asyncio
async def test_index_returns_typed_result() -> None:
    client = _client()
    doc_id = DocumentId(uuid4())
    expected = IndexResult(
        document_id=doc_id,
        status=DocumentStatus.READY,
        stage=IndexStage.INDEXED,
        metrics=IndexingMetrics(),
        force_summaries=True,
        force_embeddings=False,
    )
    svc = MagicMock()
    svc.index_document = AsyncMock(return_value=expected)
    client._indexing_service = svc  # type: ignore[attr-defined]
    result = await client.index(doc_id, force_summaries=True)
    assert isinstance(result, IndexResult)
    assert result.force_summaries is True
    assert svc.index_document.await_args.kwargs["force_summaries"] is True


@pytest.mark.asyncio
async def test_ask_forwards_max_rounds() -> None:
    client = _client()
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
    await client.ask("q?", max_rounds=3)
    req = gen.generate.await_args.args[0]
    assert req.max_rounds == 3


@pytest.mark.asyncio
async def test_delete_delegates() -> None:
    client = _client()
    svc = MagicMock()
    svc.delete_document = AsyncMock()
    client._document_service = svc  # type: ignore[attr-defined]
    doc_id = uuid4()
    await client.delete(doc_id)
    svc.delete_document.assert_awaited_once()
