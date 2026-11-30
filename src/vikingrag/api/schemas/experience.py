"""Pydantic schemas for experience snapshot HTTP APIs."""

from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import BaseModel, Field

from vikingrag.domain.models.experience import ExperienceSnapshot


class CreateSnapshotRequest(BaseModel):
    name: str = Field(min_length=1, max_length=256)
    corpus_id: UUID | None = None


class SnapshotResponse(BaseModel):
    id: UUID
    name: str
    status: str
    corpus_id: UUID | None = None
    edge_ids: list[UUID] = Field(default_factory=list)
    payload_ids: list[UUID] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime | None = None
    updated_at: datetime | None = None

    @classmethod
    def from_domain(cls, snap: ExperienceSnapshot) -> SnapshotResponse:
        return cls(
            id=UUID(str(snap.id)),
            name=snap.name,
            status=snap.status.value,
            corpus_id=snap.corpus_id,
            edge_ids=[UUID(str(e)) for e in snap.edge_ids],
            payload_ids=[UUID(str(p)) for p in snap.payload_ids],
            metadata=dict(snap.metadata),
            created_at=snap.created_at,
            updated_at=snap.updated_at,
        )


class SnapshotListResponse(BaseModel):
    snapshots: list[SnapshotResponse]
