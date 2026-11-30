# Operations

Deploy, configure, and verify a VikingRAG stack.

## Install from PyPI

```bash
python -m venv .venv && source .venv/bin/activate
pip install -U vikingrag
# optional: pip install "vikingrag[docx]"
```

Copy env from the [repo `.env.example`](https://github.com/mhuzaifadev/VikingRAG/blob/main/.env.example), then:

```bash
export VIKINGRAG_DATABASE_URL=postgresql+asyncpg://vikingrag:vikingrag@localhost:5432/vikingrag
export VIKINGRAG_REDIS_URL=redis://localhost:6379/0
export VIKINGRAG_LLM_PROVIDER=fake          # development only
export VIKINGRAG_EMBEDDING_PROVIDER=deterministic

vikingrag-migrate upgrade head
vikingrag-api
# http://localhost:8000/docs
```

You still need **Postgres + pgvector** and **Redis** running (Compose below is the easiest path).

## Local development (clone)

```bash
cp .env.example .env
make docker-up
make migrate   # vikingrag-migrate upgrade head
make dev
```

- `make docker-down` — stop containers, **keep volumes**
- `make docker-reset` — destroy volumes (`docker compose down -v`)

## Learning policy (ops)

| Policy | Persist run | Build edges | Typical use |
|---|---|---|---|
| `off` | no | no | Debug without learning |
| `record_only` | yes | skip | Audit traces without mutating edges |
| `learn` | yes | pending → worker | Warm-up / production learning |
| `frozen` | yes | refuse | Held-out scoring (eval default) |

After warm-up, freeze a snapshot (or keep scoring on `frozen`) so edge counts stay stable.

### Experience edges when documents change (v0.5.1)

| Event | Experience behavior |
|---|---|
| `REPLACE` (external_id or content-hash resolve; service or pipeline) | Invalidate active edges whose source **or** target URI belongs to the document; skip PENDING learning jobs for that document; same DB transaction as hierarchy replace |
| Soft-delete | Same invalidation + job skip in the same transaction as status → `DELETED` |
| `SKIP_IDENTICAL` | No change to experience |
| `CREATE_VERSION` | New document id; previous document’s edges are **not** transferred |
| Snapshot rollback | Never reactivates `INVALIDATED` edges (document retirement wins) |

Source blobs use revision-specific object keys (`…/source/{content_hash}/{filename}`). A failed REPLACE rolls back DB state and leaves the document pointing at the previous key.

Structural migration and LLM/semantic revalidation of edges across moved sections are **not** implemented — fresh successful queries under `learn` can build new edges.

Explain a past answer (offline, no new LLM calls):

```bash
vikingrag-eval explain --query-id <experience_query_run_id>
# or GET /v1/answers/{query_run_id}/explain
```

## Auth and rate limits (v0.6.0)

| Env | Meaning |
|---|---|
| `VIKINGRAG_AUTH_ENABLED` | Require API key on `/v1/*` (except health) |
| `VIKINGRAG_AUTH_API_KEY` | Shared secret |
| `VIKINGRAG_AUTH_ALLOWED_DOCUMENT_IDS` | Allowlist (`*` unrestricted; empty deny-all) |
| `VIKINGRAG_AUTH_RATE_LIMIT_ENABLED` | Redis fixed-window limiter (default on) |
| `VIKINGRAG_AUTH_RATE_LIMIT_PER_MINUTE` | Default `60` |
| `VIKINGRAG_RETRIEVAL_ALLOW_SCRIPTED_ASSESSOR` | Required for scripted/fake assessors |

When `VIKINGRAG_APP_ENV=production` and `VIKINGRAG_APP_PROCESS_ROLE=api`, auth **must** be enabled with a non-empty API key. Redis limiter failures return **503** in production (fail-open in development/test).

SSE progress: `POST /v1/answers/stream` (events `trace` / `evidence` / `answer` / `error` / `done`). Client disconnect cancels in-flight retrieval.

## Deploy checklist

### 1. Offline quality (no paid APIs)

```bash
make install
make lint
make typecheck
make test
uv run vikingrag-eval smoke --offline
```

Expect: lint/typecheck clean; unit + evaluation tests green (includes learning-policy + explain unit coverage); smoke `status: "ok"` with `"measured_scores": null`.

### 2. Integration (Postgres + Redis)

```bash
make docker-up
make migrate   # includes 20261008_0005 learning_policy + experience_snapshots
make test-integration
```

Production Compose: `docker compose -f docker-compose.prod.yml up -d --build` — migrate + API + edge-builder worker roles.

### 3. Local API smoke (fake providers OK for wiring)

```bash
VIKINGRAG_APP_ENV=development
VIKINGRAG_LLM_PROVIDER=fake
VIKINGRAG_EMBEDDING_PROVIDER=deterministic
VIKINGRAG_AUTH_ENABLED=false
```

```bash
make dev
curl -s http://localhost:8000/health/live
curl -s http://localhost:8000/health/ready
# ingest → index → search → answers (README Quick start)
```

### 4. Production-shaped stack (real providers)

```bash
export VIKINGRAG_APP_ENV=production
export VIKINGRAG_LLM_PROVIDER=openai   # or deepseek | gemini | anthropic
export VIKINGRAG_EMBEDDING_PROVIDER=openai
export VIKINGRAG_AUTH_ENABLED=true
export VIKINGRAG_AUTH_API_KEY=...      # never commit
export VIKINGRAG_WORKERS_EDGE_BUILDER_ENABLED=false  # use Compose sidecar
docker compose -f docker-compose.prod.yml up -d --build
```

Confirm:

- App refuses `fake` / `deterministic` / `scripted` providers in production
- `/health/ready` healthy after migrate
- `edge-builder` sidecar running (or in-process worker — not both)
- Authenticated `POST /v1/answers` with `execution_mode=vikingrag_e_plus` returns a cited answer or a clear abstention

### 5. SDK embed check

```python
import asyncio
from vikingrag import VikingRAGClient

async def main() -> None:
    client = VikingRAGClient.from_settings()
    try:
        # await client.search.search(...)
        # await client.answer_generator().generate(...)
        pass
    finally:
        await client.aclose()

asyncio.run(main())
```

### 6. Evaluation honesty

| Command | Produces |
|---|---|
| `vikingrag-eval smoke --offline` | Fixture integrity JSON — **not** paper scores |
| `vikingrag-eval list` | Adapter catalog |
| `vikingrag-eval prepare` / `warmup` / `run` | Require corpora + credentials; otherwise report as unmeasured |
| Warm-up corpus layout | `data/eval/<dataset>/{corpus,documents}/**/*.{md,txt}` only — never gold `qa.*` / JSONL |

Do not invent paper table numbers. See [EVALUATION.md](EVALUATION.md).

## Production profile

`docker-compose.prod.yml`:

- No source mounts / reload
- No example secrets in committed env
- Non-root process
- Migrations as an explicit job, then readiness
- `edge-builder` sidecar; API sets `VIKINGRAG_WORKERS_EDGE_BUILDER_ENABLED=false`

## Auth (single-tenant)

- Shared API key: `VIKINGRAG_AUTH_API_KEY`
- Document allowlist: `VIKINGRAG_AUTH_ALLOWED_DOCUMENT_IDS`
  - unset or `*` / `all` → unrestricted
  - empty string → allow-nothing (deny-all)
  - comma-separated UUIDs → allowlist
- Prod Compose defaults the allowlist to `*` when the host env omits it (avoids accidental deny-all)

## Object store

`VIKINGRAG_OBJECT_STORE_BACKEND=local|s3`. Unsupported backends fail at startup.

## Vector dimensions

Storage is fixed at **1536**. Changing dimensions requires an explicit storage migration.

## LLM / embedding providers

| `VIKINGRAG_LLM_PROVIDER` | Notes |
|---|---|
| `openai` / `openai_compatible` / `vllm` | Chat Completions + tools |
| `deepseek` / `gemini` | OpenAI-compatible presets |
| `anthropic` | Native Messages API + `tool_use` |
| `fake` | Dev/tests only — rejected in `production` |

## Backup / restore

1. Stop writers
2. `pg_dump` database; archive object-store root or S3 bucket
3. Restore DB then objects; run migrations forward only
4. Schema rollback needs a DB snapshot taken before the migration

## Health

- `GET /health/live` — liveness
- `GET /health/ready` — DB + Redis readiness
