"""SqlExperienceSnapshotStore row mapping + shared rollback helper."""

from __future__ import annotations

from uuid import uuid4

import pytest

from vikingrag.application.experience.snapshots import (
    InMemorySnapshotStore,
    rollback_snapshot_membership,
)
from vikingrag.domain.models.document import NodeId
from vikingrag.domain.models.experience import (
    ExperienceEdge,
    ExperienceEdgeId,
    ExperienceEdgeStatus,
    SnapshotStatus,
    new_experience_edge_id,
    new_experience_payload_id,
)


class _EdgeBag:
    def __init__(self, edges: list[ExperienceEdge]) -> None:
        self._by_id = {e.id: e for e in edges}

    async def list_active_edges(self) -> list[ExperienceEdge]:
        return [e for e in self._by_id.values() if e.status is ExperienceEdgeStatus.ACTIVE]

    async def get_edge(self, edge_id: ExperienceEdgeId) -> ExperienceEdge | None:
        return self._by_id.get(edge_id)

    async def set_edge_status(
        self, edge_id: ExperienceEdgeId, status: ExperienceEdgeStatus
    ) -> None:
        edge = self._by_id[edge_id]
        edge.status = status


def _edge(*, status: ExperienceEdgeStatus = ExperienceEdgeStatus.ACTIVE) -> ExperienceEdge:
    return ExperienceEdge(
        id=new_experience_edge_id(),
        payload_id=new_experience_payload_id(),
        source_uri=f"viking://objects/{uuid4()}/a",
        target_uri=f"viking://objects/{uuid4()}/b",
        status=status,
        source_node_id=NodeId(uuid4()),
        target_node_id=NodeId(uuid4()),
    )


@pytest.mark.asyncio
async def test_inmemory_list_and_rollback_helper() -> None:
    keep = _edge()
    drop = _edge()
    invalidated = _edge(status=ExperienceEdgeStatus.INVALIDATED)
    store = _EdgeBag([keep, drop, invalidated])
    snaps = InMemorySnapshotStore()
    snap = await snaps.create(name="warm", edges=[keep, invalidated])
    listed = await snaps.list()
    assert len(listed) == 1
    assert listed[0].id == snap.id

    reactivated, skipped = await rollback_snapshot_membership(snap, edges=store)
    assert skipped == 1
    assert drop.status is ExperienceEdgeStatus.SUPERSEDED
    assert invalidated.status is ExperienceEdgeStatus.INVALIDATED
    assert reactivated == 0


@pytest.mark.asyncio
async def test_freeze_sets_status() -> None:
    snaps = InMemorySnapshotStore()
    edge = _edge()
    snap = await snaps.create(name="s1", edges=[edge])
    frozen = await snaps.freeze(snap.id)
    assert frozen.status is SnapshotStatus.FROZEN
    assert snap.id is not None
    assert frozen.name == "s1"
