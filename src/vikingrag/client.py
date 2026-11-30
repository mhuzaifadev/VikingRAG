"""Library facade — wire Settings → providers → retrieval/answer services without FastAPI.

Example::

    async with VikingRAGClient.from_settings() as rag:
        doc = await rag.ingest("policy.md")
        await rag.index(doc.id)
        answer = await rag.ask(
            "What is the cancellation policy?",
            document_ids=[doc.id],
            mode="vikingrag_e_plus",
            learning_policy="record_only",
        )
"""

from __future__ import annotations

import asyncio
import builtins
import mimetypes
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Self
from uuid import UUID

from vikingrag.application.answer.generate import AnswerGenerator, intersect_document_scope
from vikingrag.application.answer.stream import StreamEvent
from vikingrag.application.assessment import build_assessor_from_settings
from vikingrag.application.budget import RetrievalContext
from vikingrag.application.documents import DocumentService
from vikingrag.application.evidence import EvidenceQueryResult, EvidenceRetrievalService
from vikingrag.application.evidence_collector import EvidenceCollectionSettings, EvidenceCollector
from vikingrag.application.experience.explain import ExplainResult, explain_query_run
from vikingrag.application.experience.snapshots import SqlExperienceSnapshotStore
from vikingrag.application.grep_primitive import GrepService
from vikingrag.application.indexing import DocumentIndexingService, IndexResult
from vikingrag.application.list_primitive import ListService
from vikingrag.application.read_primitive import ReadService
from vikingrag.application.search import SemanticSearchService
from vikingrag.domain.errors import DocumentNotFound, NotImplementedCapabilityError
from vikingrag.domain.models.answer import AnswerRequest, AnswerResponse, ExecutionMode
from vikingrag.domain.models.document import DocumentId, IngestionStrategy
from vikingrag.domain.models.experience import (
    ExperienceSnapshot,
    ExperienceSnapshotId,
    LearningPolicy,
)
from vikingrag.domain.models.primitives import (
    GrepRequest,
    GrepResponse,
    ListRequest,
    ListResponse,
    ReadRequest,
    ReadResponse,
)
from vikingrag.domain.models.representation import SearchRequest, SearchResponse
from vikingrag.infrastructure.database.engine import Database, create_database
from vikingrag.infrastructure.database.repositories.experience import SqlExperienceEdgeRepository
from vikingrag.infrastructure.object_store.factory import build_object_store
from vikingrag.observability.logging import get_logger
from vikingrag.providers.embeddings.base import EmbeddingProvider
from vikingrag.providers.factory import (
    build_embedding_provider,
    build_llm_provider,
    build_reranker,
    build_summary_generator,
)
from vikingrag.providers.llm.base import LLMProvider
from vikingrag.settings.config import Settings, derive_permitted_document_ids, get_settings

logger = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class DocumentRef:
    id: DocumentId
    content_hash: str
    status: str
    skipped: bool = False


@dataclass
class VikingRAGClient:
    """Composable SDK entry point for ingest, index, ask, explain, and primitives."""

    settings: Settings
    database: Database
    embedding: EmbeddingProvider
    llm: LLMProvider | None
    object_store: Any
    search_service: SemanticSearchService
    list_service: ListService
    grep_service: GrepService
    read_service: ReadService
    search_plus: Any | None = None
    search_plus_error: str | None = None
    _owns_database: bool = False
    _closed: bool = field(default=False, init=False, repr=False)
    _document_service: DocumentService | None = field(default=None, init=False, repr=False)
    _indexing_service: DocumentIndexingService | None = field(default=None, init=False, repr=False)
    _answer_generator: AnswerGenerator | None = field(default=None, init=False, repr=False)

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> VikingRAGClient:
        cfg = settings or get_settings()
        database = create_database(cfg.database)
        embedding = build_embedding_provider(cfg)
        llm: LLMProvider | None
        try:
            llm = build_llm_provider(cfg)
        except NotImplementedCapabilityError:
            llm = None
        object_store = build_object_store(cfg.object_store)
        reranker = build_reranker(cfg) if cfg.retrieval.rerank_enabled else None
        search = SemanticSearchService(
            database=database,
            embedding_provider=embedding,
            retrieval_settings=cfg.retrieval,
            embedding_settings=cfg.embedding,
            reranker=reranker,
        )
        search_plus = None
        search_plus_error: str | None = None
        try:
            from vikingrag.application.search_plus import build_search_plus

            search_plus = build_search_plus(
                cfg,
                database,
                search=search,
                embedding_provider=embedding,
            )
        except Exception as exc:
            search_plus_error = f"{type(exc).__name__}: {exc}"
            logger.warning("search_plus_unavailable", error=search_plus_error)
            search_plus = None
        return cls(
            settings=cfg,
            database=database,
            embedding=embedding,
            llm=llm,
            object_store=object_store,
            search_service=search,
            list_service=ListService(database=database),
            grep_service=GrepService(database=database),
            read_service=ReadService(database=database),
            search_plus=search_plus,
            search_plus_error=search_plus_error,
            _owns_database=True,
        )

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    def _auth_scope(self) -> frozenset[DocumentId] | None:
        return derive_permitted_document_ids(self.settings.auth)

    def _retrieval_ctx(
        self,
        *,
        document_ids: tuple[DocumentId, ...] = (),
    ) -> RetrievalContext:
        permitted = intersect_document_scope(self._auth_scope(), document_ids)
        return RetrievalContext.create(permitted_document_ids=permitted)

    def require_search_plus(self, mode: ExecutionMode | str) -> Any:
        """Return Search+ or raise — never silently degrade E/E+ to ordinary Search."""
        mode_value = mode.value if isinstance(mode, ExecutionMode) else str(mode)
        if mode_value not in {
            ExecutionMode.VIKINGRAG_E.value,
            ExecutionMode.VIKINGRAG_E_PLUS.value,
        }:
            return self.search_plus
        if self.search_plus is not None:
            return self.search_plus
        detail = self.search_plus_error or "Search+ was not constructed"
        raise NotImplementedCapabilityError(
            f"search_plus (required for execution_mode={mode_value}): {detail}"
        )

    def answer_generator(self) -> AnswerGenerator:
        if self._answer_generator is not None:
            return self._answer_generator
        if self.llm is None:
            raise NotImplementedCapabilityError("llm_provider")
        # Fail closed at construction when scripted assessor is disallowed.
        assessor = build_assessor_from_settings(self.settings, self.llm)
        self._answer_generator = AnswerGenerator(
            llm=self.llm,
            search=self.search_service,
            list_service=self.list_service,
            grep_service=self.grep_service,
            read_service=self.read_service,
            settings=self.settings,
            search_plus=self.search_plus,
            database=self.database,
            assessor=assessor,
        )
        return self._answer_generator

    def document_service(self) -> DocumentService:
        if self._document_service is None:
            self._document_service = DocumentService(
                database=self.database,
                object_store=self.object_store,
                ingestion_settings=self.settings.ingestion,
            )
        return self._document_service

    def indexing_service(self) -> DocumentIndexingService:
        if self._indexing_service is None:
            self._indexing_service = DocumentIndexingService(
                database=self.database,
                summary_generator=build_summary_generator(self.settings),
                embedding_provider=self.embedding,
                indexing_settings=self.settings.indexing,
                embedding_settings=self.settings.embedding,
            )
        return self._indexing_service

    async def ingest(
        self,
        source: str | Path | bytes,
        *,
        filename: str | None = None,
        mime_type: str | None = None,
        external_id: str | None = None,
        strategy: IngestionStrategy | str | None = None,
    ) -> DocumentRef:
        """Ingest a file path or raw bytes into the document store."""
        if isinstance(source, bytes):
            content = source
            name = filename or "upload.bin"
            mime = mime_type or "application/octet-stream"
        else:
            path = Path(source)
            content = await asyncio.to_thread(path.read_bytes)
            name = filename or path.name
            guessed, _ = mimetypes.guess_type(name)
            mime = mime_type or guessed or "application/octet-stream"
        resolved: IngestionStrategy | None = None
        if strategy is not None:
            resolved = (
                strategy
                if isinstance(strategy, IngestionStrategy)
                else IngestionStrategy(str(strategy))
            )
        result = await self.document_service().ingest(
            filename=name,
            mime_type=mime,
            content=content,
            external_id=external_id,
            strategy=resolved,
        )
        return DocumentRef(
            id=result.document_id,
            content_hash=result.content_hash,
            status=result.status,
            skipped=result.skipped,
        )

    async def index(
        self,
        document_id: DocumentId | UUID | str,
        *,
        force_summaries: bool = False,
        force_embeddings: bool = False,
    ) -> IndexResult:
        """Build summaries + embeddings for an ingested document."""
        doc_id = DocumentId(UUID(str(document_id)))
        return await self.indexing_service().index_document(
            doc_id,
            force_summaries=force_summaries,
            force_embeddings=force_embeddings,
        )

    def _answer_request(
        self,
        question: str,
        *,
        document_ids: builtins.list[DocumentId | UUID | str] | tuple[DocumentId, ...] | None,
        mode: ExecutionMode | str,
        learning_policy: LearningPolicy | str,
        snapshot_id: ExperienceSnapshotId | UUID | str | None,
        instructions: str | None,
        max_rounds: int | None,
    ) -> tuple[AnswerRequest, frozenset[DocumentId] | None]:
        exec_mode = mode if isinstance(mode, ExecutionMode) else ExecutionMode(str(mode))
        policy = (
            learning_policy
            if isinstance(learning_policy, LearningPolicy)
            else LearningPolicy(str(learning_policy))
        )
        self.require_search_plus(exec_mode)
        docs: tuple[DocumentId, ...] = ()
        if document_ids:
            docs = tuple(DocumentId(UUID(str(d))) for d in document_ids)
        snap: ExperienceSnapshotId | None = None
        if snapshot_id is not None:
            snap = ExperienceSnapshotId(UUID(str(snapshot_id)))
        permitted = intersect_document_scope(self._auth_scope(), docs)
        return (
            AnswerRequest(
                question=question,
                document_ids=docs,
                execution_mode=exec_mode,
                learning_policy=policy,
                snapshot_id=snap,
                instructions=instructions,
                max_rounds=max_rounds,
            ),
            permitted,
        )

    async def ask(
        self,
        question: str,
        *,
        document_ids: builtins.list[DocumentId | UUID | str] | tuple[DocumentId, ...] | None = None,
        mode: ExecutionMode | str = ExecutionMode.VIKINGRAG,
        learning_policy: LearningPolicy | str = LearningPolicy.LEARN,
        snapshot_id: ExperienceSnapshotId | UUID | str | None = None,
        instructions: str | None = None,
        max_rounds: int | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> AnswerResponse:
        """Answer a question with explicit mode and learning policy."""
        request, permitted = self._answer_request(
            question,
            document_ids=document_ids,
            mode=mode,
            learning_policy=learning_policy,
            snapshot_id=snapshot_id,
            instructions=instructions,
            max_rounds=max_rounds,
        )
        return await self.answer_generator().generate(
            request,
            permitted_document_ids=permitted,
            cancel_event=cancel_event,
        )

    async def ask_stream(
        self,
        question: str,
        *,
        document_ids: builtins.list[DocumentId | UUID | str] | tuple[DocumentId, ...] | None = None,
        mode: ExecutionMode | str = ExecutionMode.VIKINGRAG,
        learning_policy: LearningPolicy | str = LearningPolicy.LEARN,
        snapshot_id: ExperienceSnapshotId | UUID | str | None = None,
        instructions: str | None = None,
        max_rounds: int | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncIterator[StreamEvent]:
        """Yield coarse SSE-compatible progress events for an answer."""
        request, permitted = self._answer_request(
            question,
            document_ids=document_ids,
            mode=mode,
            learning_policy=learning_policy,
            snapshot_id=snapshot_id,
            instructions=instructions,
            max_rounds=max_rounds,
        )
        async for event in self.answer_generator().generate_stream(
            request,
            permitted_document_ids=permitted,
            cancel_event=cancel_event,
        ):
            yield event

    async def explain(self, query_id: UUID | str) -> ExplainResult:
        """Load a stored answer/run explanation (server-derived ACL only)."""
        return await explain_query_run(
            self.database,
            query_id=UUID(str(query_id)),
            permitted_document_ids=self._auth_scope(),
        )

    async def search(
        self,
        query: str,
        *,
        document_ids: builtins.list[DocumentId | UUID | str] | tuple[DocumentId, ...] | None = None,
        top_k: int | None = None,
        scope_uri: str | None = None,
    ) -> SearchResponse:
        docs: tuple[DocumentId, ...] = ()
        if document_ids:
            docs = tuple(DocumentId(UUID(str(d))) for d in document_ids)
        ctx = self._retrieval_ctx(document_ids=docs)
        req = SearchRequest(
            query=query,
            document_ids=docs,
            scope_uri=scope_uri,
        )
        if top_k is not None:
            req = SearchRequest(
                query=query,
                document_ids=docs,
                top_k=top_k,
                scope_uri=scope_uri,
            )
        return await self.search_service.search(req, ctx=ctx)

    async def list(
        self,
        uri: str,
        *,
        limit: int = 50,
        cursor: str | None = None,
    ) -> ListResponse:
        ctx = self._retrieval_ctx()
        return await self.list_service.list(
            ListRequest(uri=uri, limit=limit, cursor=cursor),
            ctx=ctx,
        )

    async def grep(
        self,
        uri: str,
        pattern: str,
        *,
        max_matches: int = 20,
        cursor: str | None = None,
        case_sensitive: bool = True,
    ) -> GrepResponse:
        ctx = self._retrieval_ctx()
        return await self.grep_service.grep(
            GrepRequest(
                uri=uri,
                pattern=pattern,
                max_matches=max_matches,
                cursor=cursor,
                case_sensitive=case_sensitive,
            ),
            ctx=ctx,
        )

    async def read(
        self,
        uri: str,
        *,
        start_offset: int = 0,
        max_tokens: int | None = None,
        expected_content_hash: str | None = None,
    ) -> ReadResponse:
        ctx = self._retrieval_ctx()
        return await self.read_service.read(
            ReadRequest(
                uri=uri,
                start_offset=start_offset,
                max_tokens=max_tokens if max_tokens is not None else 512,
                expected_content_hash=expected_content_hash,
            ),
            ctx=ctx,
        )

    async def evidence(
        self,
        query: str,
        *,
        document_ids: builtins.list[DocumentId | UUID | str] | tuple[DocumentId, ...] | None = None,
    ) -> EvidenceQueryResult:
        docs: tuple[DocumentId, ...] = ()
        if document_ids:
            docs = tuple(DocumentId(UUID(str(d))) for d in document_ids)
        permitted = intersect_document_scope(self._auth_scope(), docs)
        collector = EvidenceCollector(
            search=self.search_service,
            list_service=self.list_service,
            read_service=self.read_service,
            grep_service=self.grep_service,
        )
        assessor = build_assessor_from_settings(self.settings, self.llm)
        service = EvidenceRetrievalService(
            collector=collector,
            assessor=assessor,
            default_settings=EvidenceCollectionSettings(),
        )
        return await service.retrieve_evidence(
            query,
            document_ids=docs,
            permitted_document_ids=permitted,
        )

    async def delete(self, document_id: DocumentId | UUID | str) -> None:
        doc_id = DocumentId(UUID(str(document_id)))
        await self.document_service().delete_document(doc_id)

    async def create_snapshot(
        self,
        name: str,
        *,
        corpus_id: UUID | None = None,
    ) -> ExperienceSnapshot:
        async with self.database.session() as session:
            edges_repo = SqlExperienceEdgeRepository(session)
            snaps = SqlExperienceSnapshotStore(session)
            active = await edges_repo.list_active_edges()
            return await snaps.create(name=name, edges=active, corpus_id=corpus_id)

    async def get_snapshot(
        self, snapshot_id: ExperienceSnapshotId | UUID | str
    ) -> ExperienceSnapshot:
        sid = ExperienceSnapshotId(UUID(str(snapshot_id)))
        async with self.database.session() as session:
            snaps = SqlExperienceSnapshotStore(session)
            snap = await snaps.get(sid)
            if snap is None:
                raise DocumentNotFound(f"Snapshot not found: {sid}")
            return snap

    async def list_snapshots(self) -> builtins.list[ExperienceSnapshot]:
        async with self.database.session() as session:
            snaps = SqlExperienceSnapshotStore(session)
            return await snaps.list()

    async def freeze_snapshot(
        self, snapshot_id: ExperienceSnapshotId | UUID | str
    ) -> ExperienceSnapshot:
        sid = ExperienceSnapshotId(UUID(str(snapshot_id)))
        async with self.database.session() as session:
            snaps = SqlExperienceSnapshotStore(session)
            return await snaps.freeze(sid)

    async def rollback_snapshot(
        self, snapshot_id: ExperienceSnapshotId | UUID | str
    ) -> ExperienceSnapshot:
        sid = ExperienceSnapshotId(UUID(str(snapshot_id)))
        async with self.database.session() as session:
            edges_repo = SqlExperienceEdgeRepository(session)
            snaps = SqlExperienceSnapshotStore(session)
            return await snaps.rollback(sid, edges=edges_repo)

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._document_service = None
        self._indexing_service = None
        self._answer_generator = None
        close = getattr(self.llm, "aclose", None)
        if close is not None:
            await close()
        close_e = getattr(self.embedding, "aclose", None)
        if close_e is not None:
            await close_e()
        close_o = getattr(self.object_store, "aclose", None)
        if close_o is not None:
            await close_o()
        if self._owns_database:
            await self.database.dispose()
