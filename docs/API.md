# VikingRAG HTTP API (shipped)

Authority for the **currently shipped** HTTP surface. Sketches in ARCHITECTURE that are not listed here are **not shipped** (0.7+).

Auth: when `VIKINGRAG_AUTH_ENABLED=true`, send `X-Api-Key` or `Authorization: Bearer <key>`. ACL is server-derived from `VIKINGRAG_AUTH_ALLOWED_DOCUMENT_IDS` (`None` / `*` = unrestricted; empty = deny-all). Clients may only narrow via `document_ids` on answer/search bodies.

Production (`VIKINGRAG_APP_ENV=production`, `process_role=api`) **requires** auth enabled and a non-empty API key.

Rate limit (Redis fixed 60s window): default 60 req/min per API key (or client IP). Configure `VIKINGRAG_AUTH_RATE_LIMIT_PER_MINUTE` / `VIKINGRAG_AUTH_RATE_LIMIT_ENABLED`. Over limit → **429** + `Retry-After`. Redis failure → **503** in production; fail-open otherwise. Health/docs are excluded.

## Health (no auth)

| Method | Path |
|---|---|
| GET | `/health/live`, `/v1/health/live` |
| GET | `/health/ready`, `/v1/health/ready` |

## Documents

| Method | Path | Notes |
|---|---|---|
| POST | `/v1/documents` | multipart ingest (`file`, `strategy`, `external_id`) |
| GET | `/v1/documents/{document_id}` | |
| DELETE | `/v1/documents/{document_id}` | soft-delete + experience edge invalidation; **204** |
| GET | `/v1/documents/{document_id}/tree` | |
| GET | `/v1/nodes/{node_id}` | |
| GET | `/v1/uris/resolve` | |

## Index / Search

| Method | Path |
|---|---|
| POST | `/v1/documents/{document_id}/index` |
| GET | `/v1/documents/{document_id}/index-status` |
| POST | `/v1/search` |

## Retrieval primitives

| Method | Path |
|---|---|
| POST | `/v1/retrieval/list` |
| POST | `/v1/retrieval/grep` |
| POST | `/v1/retrieval/read` |
| POST | `/v1/retrieval/evidence` |

## Answers

| Method | Path | Notes |
|---|---|---|
| POST | `/v1/answers` | cancel on disconnect |
| POST | `/v1/answers/stream` | SSE: `trace` / `evidence` / `answer` / `error` / `done` |
| POST | `/v1/query` | **Deprecated** alias of `/v1/answers` |
| GET | `/v1/answers/{query_run_id}/explain` | offline replay |

Assessor: scripted/fake providers require `VIKINGRAG_RETRIEVAL_ALLOW_SCRIPTED_ASSESSOR=true` or construction raises. Cancellation → **409** `cancelled`.

## Experience snapshots

| Method | Path |
|---|---|
| POST | `/v1/experience/snapshots` | body `{ "name": "..." }` |
| GET | `/v1/experience/snapshots` | |
| GET | `/v1/experience/snapshots/{id}` | |
| POST | `/v1/experience/snapshots/{id}/freeze` | |
| POST | `/v1/experience/snapshots/{id}/rollback` | never reactivates `INVALIDATED` |

## Not shipped (0.7+)

- Multi-tenant / corpus-prefixed URIs
- Job polling (`GET /v1/jobs/...`)
- Token-level LLM streaming
- OIDC / multi-key auth

## Library SDK

Public package exports (ADR 0006 / 0007): `VikingRAGClient` with ingest/index/ask/`ask_stream`/explain/search/list/grep/read/evidence/delete/snapshots. ACL from `Settings.auth` only. `StreamEvent` / `StreamEventType` exported.
