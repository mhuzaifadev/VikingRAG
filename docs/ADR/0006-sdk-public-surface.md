# ADR 0006: SDK public surface

- Status: Accepted
- Date: 2026-11-06

## Context

Through v0.5.x the package exported only `VikingRAGClient`. Callers deep-imported domain types, errors, and settings. The HTTP API exposed Search / List / Grep / Read / evidence / answers while the library facade covered only ingest / index / ask / explain. Snapshot helpers existed in-memory without a SQL store or HTTP routes. Document soft-delete lived in the application layer without an API.

## Decision

1. **Stable `__all__`** on `vikingrag`: `VikingRAGClient`, `DocumentRef`, answer/mode/policy types, common domain errors, `Settings` / `get_settings`, `ExplainResult`, `IndexResult`, `__version__`.
2. **Deep imports remain importable** but are unsupported for semver — prefer the public export list.
3. **SDK ACL is server-derived** from `Settings.auth` via `derive_permitted_document_ids`; `explain` does not accept a client-supplied allowlist.
4. **Assessor fail-closed**: scripted/fake assessors require `VIKINGRAG_RETRIEVAL_ALLOW_SCRIPTED_ASSESSOR=true`.
5. **Client parity** with core HTTP: search / list / grep / read / evidence / delete / experience snapshots (create, get, list, freeze, rollback).
6. **`POST /v1/query`** is a deprecated alias of `POST /v1/answers` (Deprecation + Link headers).
7. **Streaming, cancellation, rate limits, production-auth enforcement** are specified in ADR 0007 (shipped in v0.6.0) — not part of this surface decision.

## Consequences

- Callers can `from vikingrag import ExecutionMode, LearningPolicy, …` without deep imports.
- Removing `explain(..., permitted_document_ids=)` is a deliberate breaking change for anyone who passed a caller ACL.
- SQL `SqlExperienceSnapshotStore` is required for production snapshot ops.
- Multi-tenant URI migration remains deferred (ADR 0002 / 0.7+).
