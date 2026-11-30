# VikingRAG v0.6.0 release gate

Production SDK hardening release.

## Scope delivered

- Phase 0+1: assessor fail-closed, SDK ACL, public exports, client/HTTP parity, SQL snapshots
- Phase 2: SSE `/v1/answers/stream` + `ask_stream`, cooperative cancel, prod auth required, Redis rate limits (ADR 0007)
- Phase 3: lifecycle integration coverage, version bump, docs

## Gates

| Gate | Status |
|---|---|
| `make lint` | pass |
| `make typecheck` | pass (147 source files) |
| `make test` | pass (207 unit + evaluation) |
| `vikingrag-eval smoke --offline` | pass (`status: ok`, `measured_scores: null`) |
| `make test-integration` | Redis path green (`test_redis`, lifecycle rate-limit 429); Postgres-backed cases skip until Compose/`vikingrag` DB is up |

Integration suite includes `tests/integration/test_sdk_lifecycle.py` (ingest→index→ask→explain→delete, `ask_stream` done event, Redis 429 smoke). Re-run with `make docker-up && make migrate && make test-integration` when Docker is available.

## Publish

Tag `v0.6.0` / GitHub release / PyPI when the maintainer requests. Prior PyPI lines (`0.5.2`, `0.5.1`) remain immutable.
