# ADR 0007: Stream, cancel, rate-limit, production auth

- Status: Accepted
- Date: 2026-11-07

## Context

Phase 0+1 delivered a usable SDK/HTTP surface. Production hardening still needed cooperative cancellation, progress streaming for long agentic runs, abuse controls, and stricter production auth defaults. Token-level LLM streaming and multi-tenant identity are out of scope for 0.6.0.

## Decision

1. **SSE progress events** (`POST /v1/answers/stream`, `VikingRAGClient.ask_stream`): event types `trace`, `evidence`, `answer`, `error`, `done`. Payloads are coarse orchestrator/agent trace records — not provider token deltas.
2. **Live mid-round emit** via an optional `asyncio.Queue` sink on `RetrievalContext`; tool/agent appends also push to the sink when present. Post-hoc replay of final `trace_events` is acceptable only as a fallback.
3. **Cancellation** is cooperative: `RetrievalContext.cancel_event` + `CancellationError`. HTTP polls `Request.is_disconnected`; SDK accepts `cancel_event`. Mapped to HTTP **409** with code `cancelled`.
4. **Production API auth**: when `VIKINGRAG_APP_ENV=production` and `process_role=api`, require `VIKINGRAG_AUTH_ENABLED=true` and a non-empty API key. Migrate/worker roles are unchanged.
5. **Redis fixed-window rate limit** on `/v1/*` (exclude health/docs): key by API-key hash or client IP; default 60/min. Over limit → **429** + `Retry-After`. Redis failure → **503** in production, fail-open with warning otherwise. Library `VikingRAGClient` is not rate-limited.

## Consequences

- Clients can cancel and observe progress without holding opaque long polls.
- Misconfigured production deploys without auth fail at settings load.
- Redis becomes required for rate limiting in production API; health already depended on it for readiness.
- Multi-tenant / OIDC / job polling remain 0.7+.
