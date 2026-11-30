# Changelog

## v0.6.0

Production SDK hardening on top of the 0.5.2 CI-verified line.

### Added

- Fail-closed scripted assessor unless `VIKINGRAG_RETRIEVAL_ALLOW_SCRIPTED_ASSESSOR=true`
- Expanded public exports (ADR 0006); typed `ExplainResult` / `IndexResult` / `StreamEvent`
- Client parity: `search` / `list` / `grep` / `read` / `evidence` / `delete` / snapshots; ingest `strategy`; ask `max_rounds` / `cancel_event`; `ask_stream`
- HTTP: `DELETE /v1/documents/{id}`; `/v1/experience/snapshots*`; `POST /v1/answers/stream` (SSE)
- SQL `SqlExperienceSnapshotStore`
- Cooperative cancellation via `RetrievalContext.cancel_event` (HTTP disconnect poll + SDK)
- Redis fixed-window rate limit on `/v1/*` (`VIKINGRAG_AUTH_RATE_LIMIT_*`)
- Production API requires `VIKINGRAG_AUTH_ENABLED=true` + API key
- ADR 0007; [`docs/API.md`](docs/API.md)

### Changed

- SDK `ask` / `explain` derive ACL from `Settings.auth` (removed client-supplied allowlist on `explain`)
- `POST /v1/query` deprecated in favor of `POST /v1/answers`

## v0.5.2

CI-verified follow-up to v0.5.1. Same product behavior; integration fixtures corrected so Postgres regression checks pass (1536-d embeddings, no self-edges, failed-REPLACE rollback assertion).

PyPI `0.5.1` remains the earlier build; install `vikingrag==0.5.2` for this verified line.

## v0.5.1

Correctness release for experience-edge handling when documents change. Does not claim this behavior was complete in v0.5.0.

### Fixed

- REPLACE invalidates incident experience edges on **every** resolve path (external_id and content hash), including direct `IngestionPipeline` use — not only `DocumentService` + external_id
- Invalidation and hierarchy replace/soft-delete run in the **same DB transaction** (rollback restores edges + nodes + status together)
- Source object keys are revision-specific (`documents/{id}/source/{content_hash}/{filename}`) so a failed REPLACE cannot leave the previous document pointing at overwritten bytes
- PENDING edge-build jobs that touch a replaced/deleted document are skipped (`document_replaced_or_deleted`)
- Edge builder stamps `source_revision` / `target_revision` from live node `content_hash` and skips pairs whose endpoints are missing
- Snapshot rollback never reactivates `INVALIDATED` edges (only non-invalidated snapshot members)

### Semantics (unchanged by design)

- `SKIP_IDENTICAL` leaves experience intact
- `CREATE_VERSION` does not transfer edges to the new document
- No automatic structural migration or semantic revalidation of edges across moved sections

## v0.5.0

Independent Postgres/pgvector production release: controllable experience learning, SDK lifecycle, replayable traces, and honest eval exports. Paper charts remain paper results — score claims require Milestone D exports only. Official AGPL runner is never vendored (`official_baseline.status=not_run` unless you pin a separate checkout).

### Added

- `LearningPolicy`: `off` | `record_only` | `learn` | `frozen` on answers, enqueue, and edge-builder worker
- `experience_snapshots` migration + create/activate/freeze/rollback helpers
- Scoped experience expansion (`uri_in_scope` + permitted document filter)
- SDK: `async with VikingRAGClient.from_settings()`, `ingest` / `index` / `ask` / `explain`
- API: `learning_policy` / `snapshot_id` on answer bodies; `GET /v1/answers/{query_run_id}/explain`
- Eval: held-out default `frozen`; `flat_rag` method; latency/token export metrics + CSV; `vikingrag-eval explain`
- Warm-up: single asyncio loop; deduped questions; `learn` during materialize; fail if materialize incomplete
- Example: `examples/voca_faq/`; fixture corpus + held-out manifest under `tests/fixtures/voca_faq/`

### Changed

- README positioning: independent implementation; official repo + paper linked; measured section from exports only
- PAPER_PARITY / EVALUATION / OPERATIONS updated for 0.5.0 gates
