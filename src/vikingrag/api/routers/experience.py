"""HTTP endpoints for experience snapshot lifecycle."""

from __future__ import annotations

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Request, status

from vikingrag.api.auth import AuthContext, require_auth
from vikingrag.api.schemas.experience import (
    CreateSnapshotRequest,
    SnapshotListResponse,
    SnapshotResponse,
)
from vikingrag.application.experience.snapshots import SqlExperienceSnapshotStore
from vikingrag.domain.errors import DocumentNotFound
from vikingrag.domain.models.experience import ExperienceSnapshotId
from vikingrag.infrastructure.database.repositories.experience import SqlExperienceEdgeRepository

router = APIRouter(
    prefix="/v1/experience",
    tags=["experience"],
    dependencies=[Depends(require_auth)],
)


@router.post(
    "/snapshots",
    response_model=SnapshotResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_snapshot(
    request: Request,
    body: CreateSnapshotRequest,
    _auth: Annotated[AuthContext, Depends(require_auth)],
) -> SnapshotResponse:
    async with request.app.state.database.session() as session:
        edges = SqlExperienceEdgeRepository(session)
        snaps = SqlExperienceSnapshotStore(session)
        active = await edges.list_active_edges()
        snap = await snaps.create(
            name=body.name,
            edges=active,
            corpus_id=body.corpus_id,
        )
        return SnapshotResponse.from_domain(snap)


@router.get("/snapshots", response_model=SnapshotListResponse)
async def list_snapshots(
    request: Request,
    _auth: Annotated[AuthContext, Depends(require_auth)],
) -> SnapshotListResponse:
    async with request.app.state.database.session() as session:
        snaps = SqlExperienceSnapshotStore(session)
        items = await snaps.list()
        return SnapshotListResponse(snapshots=[SnapshotResponse.from_domain(s) for s in items])


@router.get("/snapshots/{snapshot_id}", response_model=SnapshotResponse)
async def get_snapshot(
    request: Request,
    snapshot_id: UUID,
    _auth: Annotated[AuthContext, Depends(require_auth)],
) -> SnapshotResponse:
    async with request.app.state.database.session() as session:
        snaps = SqlExperienceSnapshotStore(session)
        snap = await snaps.get(ExperienceSnapshotId(snapshot_id))
        if snap is None:
            raise DocumentNotFound(f"Snapshot not found: {snapshot_id}")
        return SnapshotResponse.from_domain(snap)


@router.post("/snapshots/{snapshot_id}/freeze", response_model=SnapshotResponse)
async def freeze_snapshot(
    request: Request,
    snapshot_id: UUID,
    _auth: Annotated[AuthContext, Depends(require_auth)],
) -> SnapshotResponse:
    async with request.app.state.database.session() as session:
        snaps = SqlExperienceSnapshotStore(session)
        snap = await snaps.freeze(ExperienceSnapshotId(snapshot_id))
        return SnapshotResponse.from_domain(snap)


@router.post("/snapshots/{snapshot_id}/rollback", response_model=SnapshotResponse)
async def rollback_snapshot(
    request: Request,
    snapshot_id: UUID,
    _auth: Annotated[AuthContext, Depends(require_auth)],
) -> SnapshotResponse:
    async with request.app.state.database.session() as session:
        edges = SqlExperienceEdgeRepository(session)
        snaps = SqlExperienceSnapshotStore(session)
        snap = await snaps.rollback(ExperienceSnapshotId(snapshot_id), edges=edges)
        return SnapshotResponse.from_domain(snap)
