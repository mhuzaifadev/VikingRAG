"""HTTP endpoints for answers and query execution modes."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator
from importlib import import_module
from typing import Annotated, Any
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, Request, Response
from fastapi.responses import StreamingResponse

from vikingrag.api.auth import AuthContext, require_auth
from vikingrag.api.disconnect import watch_disconnect
from vikingrag.api.schemas.answers import (
    AnswerRequestBody,
    AnswerResponseBody,
    QueryRequestBody,
)
from vikingrag.application.answer.generate import AnswerGenerator
from vikingrag.application.answer.stream import format_sse_bytes
from vikingrag.application.grep_primitive import GrepService
from vikingrag.application.list_primitive import ListService
from vikingrag.application.read_primitive import ReadService
from vikingrag.application.search import SemanticSearchService
from vikingrag.domain.models.answer import AnswerRequest, ExecutionMode
from vikingrag.domain.models.document import DocumentId
from vikingrag.domain.models.experience import ExperienceSnapshotId, LearningPolicy
from vikingrag.observability.logging import get_logger
from vikingrag.providers.factory import (
    build_embedding_provider,
    build_llm_provider,
    build_reranker,
)

logger = get_logger(__name__)

router = APIRouter(
    prefix="/v1",
    tags=["answers"],
    dependencies=[Depends(require_auth)],
)


def _embedding_provider(request: Request) -> Any:
    owned = getattr(request.app.state, "embedding_provider", None)
    if owned is not None:
        return owned
    return build_embedding_provider(request.app.state.settings)


def _llm_provider(request: Request) -> Any:
    owned = getattr(request.app.state, "llm_provider", None)
    if owned is not None:
        return owned
    return build_llm_provider(request.app.state.settings)


def _search_service(request: Request) -> SemanticSearchService:
    settings = request.app.state.settings
    reranker = build_reranker(settings) if settings.retrieval.rerank_enabled else None
    return SemanticSearchService(
        database=request.app.state.database,
        embedding_provider=_embedding_provider(request),
        retrieval_settings=settings.retrieval,
        embedding_settings=settings.embedding,
        reranker=reranker,
    )


def _maybe_search_plus(request: Request, *, search: Any) -> Any | None:
    """Build Search+ sharing the request's search/embedder; log failures explicitly."""
    try:
        mod = import_module("vikingrag.application.search_plus")
    except ModuleNotFoundError:
        return None
    factory = getattr(mod, "build_search_plus", None)
    if factory is None or not callable(factory):
        return None
    try:
        return factory(
            request.app.state.settings,
            request.app.state.database,
            search=search,
            embedding_provider=_embedding_provider(request),
        )
    except Exception as exc:
        logger.warning("search_plus_unavailable", error=f"{type(exc).__name__}: {exc}")
        return None


def _answer_generator(request: Request) -> AnswerGenerator:
    settings = request.app.state.settings
    search = _search_service(request)
    return AnswerGenerator(
        llm=_llm_provider(request),
        search=search,
        list_service=ListService(database=request.app.state.database),
        grep_service=GrepService(database=request.app.state.database),
        read_service=ReadService(database=request.app.state.database),
        settings=settings,
        search_plus=_maybe_search_plus(request, search=search),
        database=request.app.state.database,
    )


def _to_domain(body: AnswerRequestBody) -> AnswerRequest:
    snap = ExperienceSnapshotId(UUID(str(body.snapshot_id))) if body.snapshot_id else None
    return AnswerRequest(
        question=body.question,
        document_ids=tuple(DocumentId(x) for x in body.document_ids),
        execution_mode=ExecutionMode(body.execution_mode),
        learning_policy=LearningPolicy(body.learning_policy),
        snapshot_id=snap,
        instructions=body.instructions,
        max_rounds=body.max_rounds,
        query_id=uuid4(),
    )


@router.post("/answers", response_model=AnswerResponseBody)
async def create_answer(
    request: Request,
    body: AnswerRequestBody,
    auth: Annotated[AuthContext, Depends(require_auth)],
) -> AnswerResponseBody:
    cancel = asyncio.Event()
    watcher = asyncio.create_task(watch_disconnect(request, cancel))
    try:
        result = await _answer_generator(request).generate(
            _to_domain(body),
            permitted_document_ids=auth.permitted_document_ids,
            cancel_event=cancel,
        )
        return AnswerResponseBody.from_domain(result)
    finally:
        cancel.set()
        watcher.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await watcher


@router.post(
    "/answers/stream",
    response_class=StreamingResponse,
    summary="SSE progress stream for an answer",
)
async def create_answer_stream(
    request: Request,
    body: AnswerRequestBody,
    auth: Annotated[AuthContext, Depends(require_auth)],
) -> StreamingResponse:
    cancel = asyncio.Event()
    domain = _to_domain(body)
    generator = _answer_generator(request)

    async def event_bytes() -> AsyncIterator[bytes]:
        watcher = asyncio.create_task(watch_disconnect(request, cancel))
        try:
            async for event in generator.generate_stream(
                domain,
                permitted_document_ids=auth.permitted_document_ids,
                cancel_event=cancel,
            ):
                yield format_sse_bytes(event)
        finally:
            cancel.set()
            watcher.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await watcher

    return StreamingResponse(event_bytes(), media_type="text/event-stream")


@router.post(
    "/query",
    response_model=AnswerResponseBody,
    deprecated=True,
    summary="Deprecated alias of POST /v1/answers",
)
async def query(
    request: Request,
    body: QueryRequestBody,
    auth: Annotated[AuthContext, Depends(require_auth)],
    response: Response,
) -> AnswerResponseBody:
    """Deprecated — use POST /v1/answers."""
    response.headers["Deprecation"] = "true"
    response.headers["Link"] = '</v1/answers>; rel="successor-version"'
    cancel = asyncio.Event()
    watcher = asyncio.create_task(watch_disconnect(request, cancel))
    try:
        result = await _answer_generator(request).generate(
            _to_domain(body),
            permitted_document_ids=auth.permitted_document_ids,
            cancel_event=cancel,
        )
        return AnswerResponseBody.from_domain(result)
    finally:
        cancel.set()
        watcher.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await watcher


@router.get("/answers/{query_run_id}/explain")
async def explain_answer(
    request: Request,
    query_run_id: UUID,
    auth: Annotated[AuthContext, Depends(require_auth)],
) -> dict[str, Any]:
    """Offline replay of a persisted query run (no new LLM calls)."""
    from vikingrag.application.experience.explain import explain_query_run

    result = await explain_query_run(
        request.app.state.database,
        query_id=query_run_id,
        permitted_document_ids=auth.permitted_document_ids,
    )
    return result.to_dict()
