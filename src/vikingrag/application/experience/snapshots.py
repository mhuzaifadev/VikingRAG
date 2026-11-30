"""Experience snapshot create / freeze / rollback (in-memory + SQL-backed)."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Protocol
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from vikingrag.domain.errors import DocumentNotFound
from vikingrag.domain.models.experience import (
    ExperienceEdge,
    ExperienceEdgeId,
    ExperienceEdgeStatus,
    ExperiencePayloadId,
    ExperienceSnapshot,
    ExperienceSnapshotId,
    SnapshotStatus,
    new_experience_snapshot_id,
)
from vikingrag.infrastructure.database.models import ExperienceSnapshotRow
from vikingrag.observability.logging import get_logger

logger = get_logger(__name__)


class SnapshotEdgeSource(Protocol):
    async def list_active_edges(self) -> list[ExperienceEdge]: ...

    async def get_edge(self, edge_id: ExperienceEdgeId) -> ExperienceEdge | None: ...

    async def set_edge_status(
        self, edge_id: ExperienceEdgeId, status: ExperienceEdgeStatus
    ) -> None: ...


async def rollback_snapshot_membership(
    snap: ExperienceSnapshot,
    *,
    edges: SnapshotEdgeSource,
) -> tuple[int, int]:
    """Restore active set to snapshot membership without re-embedding.

    Explicitly INVALIDATED edges are never reactivated — only SUPERSEDED (or
    other non-invalidated) snapshot members may return to ACTIVE.

    Returns ``(reactivated, skipped_invalidated)``.
    """
    keep = set(snap.edge_ids)
    active = await edges.list_active_edges()
    for edge in active:
        if edge.id not in keep:
            await edges.set_edge_status(edge.id, ExperienceEdgeStatus.SUPERSEDED)
    reactivated = 0
    skipped_invalidated = 0
    for edge_id in snap.edge_ids:
        member = await edges.get_edge(edge_id)
        if member is None:
            continue
        if member.status is ExperienceEdgeStatus.INVALIDATED:
            skipped_invalidated += 1
            continue
        if member.status is not ExperienceEdgeStatus.ACTIVE:
            await edges.set_edge_status(edge_id, ExperienceEdgeStatus.ACTIVE)
            reactivated += 1
    return reactivated, skipped_invalidated


def _row_to_snapshot(row: ExperienceSnapshotRow) -> ExperienceSnapshot:
    return ExperienceSnapshot(
        id=ExperienceSnapshotId(row.id if isinstance(row.id, UUID) else UUID(str(row.id))),
        name=row.name,
        status=SnapshotStatus(row.status),
        corpus_id=row.corpus_id
        if row.corpus_id is None or isinstance(row.corpus_id, UUID)
        else UUID(str(row.corpus_id)),
        edge_ids=tuple(
            ExperienceEdgeId(e if isinstance(e, UUID) else UUID(str(e)))
            for e in (row.edge_ids or [])
        ),
        payload_ids=tuple(
            ExperiencePayloadId(p if isinstance(p, UUID) else UUID(str(p)))
            for p in (row.payload_ids or [])
        ),
        metadata=dict(row.metadata_ or {}),
        created_at=row.created_at,
        updated_at=row.updated_at,
    )


class InMemorySnapshotStore:
    """Unit-test snapshot registry."""

    def __init__(self) -> None:
        self.snapshots: dict[ExperienceSnapshotId, ExperienceSnapshot] = {}
        self.by_name: dict[str, ExperienceSnapshotId] = {}

    async def create(
        self,
        *,
        name: str,
        edges: list[ExperienceEdge],
        corpus_id: UUID | None = None,
    ) -> ExperienceSnapshot:
        snap = ExperienceSnapshot(
            id=new_experience_snapshot_id(),
            name=name,
            status=SnapshotStatus.ACTIVE,
            corpus_id=corpus_id,
            edge_ids=tuple(e.id for e in edges),
            payload_ids=tuple(sorted({e.payload_id for e in edges}, key=str)),
            metadata={"edge_count": len(edges)},
        )
        self.snapshots[snap.id] = snap
        self.by_name[name] = snap.id
        return snap

    async def get(self, snapshot_id: ExperienceSnapshotId) -> ExperienceSnapshot | None:
        return self.snapshots.get(snapshot_id)

    async def get_by_name(self, name: str) -> ExperienceSnapshot | None:
        sid = self.by_name.get(name)
        return self.snapshots.get(sid) if sid else None

    async def list(self) -> list[ExperienceSnapshot]:
        return list(self.snapshots.values())

    async def freeze(self, snapshot_id: ExperienceSnapshotId) -> ExperienceSnapshot:
        snap = self.snapshots[snapshot_id]
        snap.status = SnapshotStatus.FROZEN
        logger.info("experience_snapshot_frozen", snapshot_id=str(snapshot_id), name=snap.name)
        return snap

    async def rollback(
        self,
        snapshot_id: ExperienceSnapshotId,
        *,
        edges: SnapshotEdgeSource,
    ) -> ExperienceSnapshot:
        snap = self.snapshots[snapshot_id]
        reactivated, skipped_invalidated = await rollback_snapshot_membership(snap, edges=edges)
        snap.status = SnapshotStatus.ACTIVE
        logger.info(
            "experience_snapshot_rollback",
            snapshot_id=str(snapshot_id),
            reactivated=reactivated,
            skipped_invalidated=skipped_invalidated,
        )
        return snap


class SqlExperienceSnapshotStore:
    """Postgres-backed experience snapshots (``experience_snapshots`` table)."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create(
        self,
        *,
        name: str,
        edges: list[ExperienceEdge],
        corpus_id: UUID | None = None,
    ) -> ExperienceSnapshot:
        snap_id = new_experience_snapshot_id()
        edge_ids = [e.id for e in edges]
        payload_ids = sorted({e.payload_id for e in edges}, key=str)
        now = datetime.now(UTC)
        row = ExperienceSnapshotRow(
            id=snap_id,
            name=name,
            status=SnapshotStatus.ACTIVE.value,
            corpus_id=corpus_id,
            edge_ids=list(edge_ids),
            payload_ids=list(payload_ids),
            metadata_={"edge_count": len(edges)},
            created_at=now,
            updated_at=now,
        )
        self._session.add(row)
        await self._session.flush()
        await self._session.refresh(row)
        logger.info(
            "experience_snapshot_created",
            snapshot_id=str(snap_id),
            name=name,
            edge_count=len(edges),
        )
        return _row_to_snapshot(row)

    async def get(self, snapshot_id: ExperienceSnapshotId) -> ExperienceSnapshot | None:
        stmt = select(ExperienceSnapshotRow).where(ExperienceSnapshotRow.id == snapshot_id)
        result = await self._session.execute(stmt)
        row = result.scalar_one_or_none()
        return _row_to_snapshot(row) if row else None

    async def get_by_name(self, name: str) -> ExperienceSnapshot | None:
        stmt = select(ExperienceSnapshotRow).where(ExperienceSnapshotRow.name == name)
        result = await self._session.execute(stmt)
        row = result.scalar_one_or_none()
        return _row_to_snapshot(row) if row else None

    async def list(self) -> list[ExperienceSnapshot]:
        stmt = select(ExperienceSnapshotRow).order_by(ExperienceSnapshotRow.created_at.asc())
        result = await self._session.execute(stmt)
        return [_row_to_snapshot(row) for row in result.scalars().all()]

    async def freeze(self, snapshot_id: ExperienceSnapshotId) -> ExperienceSnapshot:
        snap = await self.get(snapshot_id)
        if snap is None:
            raise DocumentNotFound(f"Snapshot not found: {snapshot_id}")
        stmt = select(ExperienceSnapshotRow).where(ExperienceSnapshotRow.id == snapshot_id)
        result = await self._session.execute(stmt)
        row = result.scalar_one()
        row.status = SnapshotStatus.FROZEN.value
        row.updated_at = datetime.now(UTC)
        await self._session.flush()
        await self._session.refresh(row)
        logger.info("experience_snapshot_frozen", snapshot_id=str(snapshot_id), name=row.name)
        return _row_to_snapshot(row)

    async def rollback(
        self,
        snapshot_id: ExperienceSnapshotId,
        *,
        edges: SnapshotEdgeSource,
    ) -> ExperienceSnapshot:
        snap = await self.get(snapshot_id)
        if snap is None:
            raise DocumentNotFound(f"Snapshot not found: {snapshot_id}")
        reactivated, skipped_invalidated = await rollback_snapshot_membership(snap, edges=edges)
        stmt = select(ExperienceSnapshotRow).where(ExperienceSnapshotRow.id == snapshot_id)
        result = await self._session.execute(stmt)
        row = result.scalar_one()
        row.status = SnapshotStatus.ACTIVE.value
        row.updated_at = datetime.now(UTC)
        await self._session.flush()
        await self._session.refresh(row)
        logger.info(
            "experience_snapshot_rollback",
            snapshot_id=str(snapshot_id),
            reactivated=reactivated,
            skipped_invalidated=skipped_invalidated,
        )
        return _row_to_snapshot(row)
