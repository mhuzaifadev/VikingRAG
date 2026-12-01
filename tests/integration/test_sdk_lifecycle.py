"""SDK lifecycle: ingest → index → ask → explain → delete (Compose services)."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from vikingrag.api.app import CorrelationMiddleware
from vikingrag.api.errors import register_exception_handlers
from vikingrag.api.middleware.rate_limit import RateLimitMiddleware
from vikingrag.api.routers import health_router, search_router
from vikingrag.application.answer.stream import StreamEventType
from vikingrag.application.grep_primitive import GrepService
from vikingrag.application.list_primitive import ListService
from vikingrag.application.read_primitive import ReadService
from vikingrag.application.search import SemanticSearchService
from vikingrag.client import VikingRAGClient
from vikingrag.domain.models.answer import AnswerStatus, ExecutionMode
from vikingrag.domain.models.representation import RepresentationType, SearchHit
from vikingrag.infrastructure.cache.redis import RedisClient
from vikingrag.infrastructure.database.engine import Database
from vikingrag.infrastructure.object_store.local import LocalObjectStore
from vikingrag.providers.embeddings.deterministic import DeterministicEmbeddingProvider
from vikingrag.providers.llm.fake import (
    FakeLLMProvider,
    scripted_final_answer,
    scripted_tool_call,
)
from vikingrag.settings.config import Settings, clear_settings_cache

pytestmark = pytest.mark.integration

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "voca_faq" / "corpus"


def _readable_hit(candidates: tuple[SearchHit, ...]) -> SearchHit:
    """Prefer node_content hits so Read returns authoritative text."""
    for hit in candidates:
        if hit.representation_type is RepresentationType.NODE_CONTENT:
            return hit
    assert candidates, "expected searchable indexed candidates"
    return candidates[0]


def _client(
    database: Database, tmp_path: Path, settings: Settings, llm: FakeLLMProvider
) -> VikingRAGClient:
    embedding = DeterministicEmbeddingProvider(dimensions=1536, model="deterministic-hash-v1")
    search = SemanticSearchService(
        database=database,
        embedding_provider=embedding,
        retrieval_settings=settings.retrieval,
        embedding_settings=settings.embedding,
    )
    return VikingRAGClient(
        settings=settings,
        database=database,
        embedding=embedding,
        llm=llm,
        object_store=LocalObjectStore(tmp_path / "objects"),
        search_service=search,
        list_service=ListService(database=database),
        grep_service=GrepService(database=database),
        read_service=ReadService(database=database),
        _owns_database=False,
    )


@pytest.mark.asyncio
async def test_sdk_ingest_index_ask_explain_delete(
    database: Database,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VIKINGRAG_APP_ENV", "test")
    monkeypatch.setenv("VIKINGRAG_LLM_PROVIDER", "fake")
    monkeypatch.setenv("VIKINGRAG_EMBEDDING_PROVIDER", "deterministic")
    monkeypatch.setenv("VIKINGRAG_RETRIEVAL_ALLOW_SCRIPTED_ASSESSOR", "true")
    clear_settings_cache()
    settings = Settings()

    doc_path = FIXTURES / "cancellation.md"
    assert doc_path.exists()

    # Bootstrap client for ingest/index/search; ask uses a scripted LLM below.
    client = _client(database, tmp_path, settings, FakeLLMProvider(script=[]))

    ref = await client.ingest(doc_path)
    assert ref.skipped is False
    indexed = await client.index(ref.id)
    assert indexed.document_id == ref.id

    hits = await client.search(
        "cancellation window",
        document_ids=[ref.id],
        top_k=8,
    )
    hit = _readable_hit(hits.candidates)
    uri = hit.uri
    read = await client.read(uri)
    assert read.has_direct_content, f"expected direct content for {uri}"
    body = (read.text or hit.preview or "").strip()
    assert body, "expected readable content for citation quote"
    quote = "14 days" if "14 days" in body else body.split()[0]

    ask_llm = FakeLLMProvider(
        script=[
            scripted_tool_call(
                call_id="1",
                name="Search",
                arguments={"query": "cancellation window"},
            ),
            scripted_tool_call(
                call_id="2",
                name="Read",
                arguments={"uri": uri},
            ),
            scripted_tool_call(
                call_id="3",
                name="Stop",
                arguments={"reason": "enough", "sufficient": True},
            ),
            scripted_final_answer(
                '{"status":"answered","answer":"Standard plan customers may cancel within 14 days.",'
                f'"citations":[{{"evidence_id":"e1","quote":"{quote}"}}],"abstain_reason":null}}'
            ),
        ]
    )
    ask_client = _client(database, tmp_path, settings, ask_llm)

    answer = await ask_client.ask(
        "What is the cancellation window?",
        document_ids=[ref.id],
        mode=ExecutionMode.VIKINGRAG,
        learning_policy="record_only",
    )
    assert answer.status is not AnswerStatus.PROVIDER_ERROR
    assert answer.status is AnswerStatus.ANSWERED

    run_id = answer.metadata.get("experience_query_run_id") or str(answer.query_id)
    explanation = await ask_client.explain(run_id)
    assert explanation.query_run_id or explanation.answer_query_id

    await ask_client.delete(ref.id)


@pytest.mark.asyncio
async def test_ask_stream_yields_done(
    database: Database,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VIKINGRAG_APP_ENV", "test")
    monkeypatch.setenv("VIKINGRAG_LLM_PROVIDER", "fake")
    monkeypatch.setenv("VIKINGRAG_EMBEDDING_PROVIDER", "deterministic")
    monkeypatch.setenv("VIKINGRAG_RETRIEVAL_ALLOW_SCRIPTED_ASSESSOR", "true")
    clear_settings_cache()
    settings = Settings()
    bootstrap = _client(database, tmp_path, settings, FakeLLMProvider(script=[]))
    ref = await bootstrap.ingest(b"# Title\n\nHello world.\n", filename="hello.md")
    await bootstrap.index(ref.id)
    hits = await bootstrap.search("Hello", document_ids=[ref.id], top_k=8)
    uri = _readable_hit(hits.candidates).uri

    llm = FakeLLMProvider(
        script=[
            scripted_tool_call(
                call_id="1",
                name="Search",
                arguments={"query": "Hello"},
            ),
            scripted_tool_call(
                call_id="2",
                name="Read",
                arguments={"uri": uri},
            ),
            scripted_tool_call(
                call_id="3",
                name="Stop",
                arguments={"reason": "done", "sufficient": True},
            ),
            scripted_final_answer(
                '{"status":"answered","answer":"Hello there.",'
                '"citations":[{"evidence_id":"e1","quote":"Hello world"}],'
                '"abstain_reason":null}'
            ),
        ]
    )
    client = _client(database, tmp_path, settings, llm)
    events = [
        e
        async for e in client.ask_stream(
            "Hello?",
            document_ids=[ref.id],
            mode="vikingrag",
            learning_policy="off",
        )
    ]
    assert any(e.type is StreamEventType.DONE for e in events)


@asynccontextmanager
async def _noop_lifespan(_app: FastAPI) -> AsyncIterator[None]:
    yield


@pytest.mark.asyncio
async def test_rate_limit_429_with_redis(
    redis_client: RedisClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VIKINGRAG_APP_ENV", "test")
    monkeypatch.setenv("VIKINGRAG_AUTH_ENABLED", "true")
    monkeypatch.setenv("VIKINGRAG_AUTH_API_KEY", "lifecycle-key")
    monkeypatch.setenv("VIKINGRAG_AUTH_RATE_LIMIT_PER_MINUTE", "3")
    monkeypatch.setenv("VIKINGRAG_AUTH_RATE_LIMIT_ENABLED", "true")
    clear_settings_cache()
    settings = Settings()

    app = FastAPI(lifespan=_noop_lifespan)
    app.state.settings = settings
    app.state.redis = redis_client
    app.state.database = object()  # unused if we hit rate limit first
    app.add_middleware(CorrelationMiddleware)
    app.add_middleware(
        RateLimitMiddleware,
        settings_getter=lambda request: request.app.state.settings,
        redis_getter=lambda request: request.app.state.redis,
    )
    register_exception_handlers(app)
    app.include_router(health_router)
    app.include_router(search_router)

    key_header = {"X-API-Key": f"lifecycle-key-{uuid4()}"}
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as http:
        codes = []
        for _ in range(5):
            resp = await http.post(
                "/v1/search",
                json={"query": "hi", "document_ids": []},
                headers=key_header,
            )
            codes.append(resp.status_code)
        assert 429 in codes
        assert (await http.get("/health/live")).status_code == 200
