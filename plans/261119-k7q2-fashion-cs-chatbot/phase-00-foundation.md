---
phase_id: phase-00-foundation
status: done
effort: small
---

# Phase 0: Foundation, tooling, LLM port

## Goal

A runnable, empty skeleton with the conventions every later phase follows, and an `LLMClient` port with a fake so nothing downstream needs a key to test.

## Steps

- [ ] `pyproject.toml` (uv-managed, Python 3.12), pinned dependencies, `ruff` (lint + format, line length 88), `mypy --strict` on `src/`, `pytest` with `pytest-asyncio`.
- [ ] Module layout under `src/fashioncs/`: `config`, `domain`, `db`, `data`, `tools`, `knowledge`, `llm`, `engine`, `guards`, `channels`, `ingress`, `api`, `obs`; `tests/{unit,integration,e2e}`; `eval/`; `knowledge/`; `web/`.
- [ ] `docker-compose.yml`: Postgres 16 with pgvector image (extensions `vector`, `pg_trgm`; accent stripping is done in Python, see `phase-03-rag.md` 3.3), Redis; healthchecks; named volumes.
- [ ] `config.py` with pydantic-settings; `.env.example` lists key names only; `.env` stays gitignored.
- [ ] Alembic initialised, async SQLAlchemy engine, one smoke migration.
- [ ] `llm/port.py`: `LLMClient` protocol with `structured(prompt, schema, model_tier, effort, timeout)` and `text(...)`, returning content plus `Usage` (input, output, cache read, cache write tokens, model, latency).
- [ ] `llm/anthropic_client.py`: Anthropic SDK client, typed error mapping (rate limit, overloaded, timeout, refusal stop reason, invalid structured output), per-call timeout, SDK retries capped, prompt caching on the stable prefix (system prompt and tool definitions).
- [ ] Provider fallback in the port: an ordered candidate list (primary model, then an optional second provider) with a per-candidate cooldown after repeated failures, so a failing provider is not retried on every turn (idea from GoClaw `internal/providers/model_fallback.go`).
- [ ] `llm/fake.py`: `FakeLLM` driven by scripted responses and a replay store keyed by prompt hash, for Tier 1 tests.
- [ ] `llm/pricing.py`: price table in config (from the claude-api skill table cached 2026-11-03) with separate rates for input, output, cache reads and cache writes, and cost computation from `Usage` (idea from GoClaw `internal/tracing/cost.go`, which prices cache reads and writes separately).
- [ ] Structured logging (structlog JSON) with `trace_id`, `conversation_id`, `turn_id`; a PII redaction processor stub (filled in Phase 5).
- [ ] One cross-platform entry point, the `fashioncs` CLI run through `uv run fashioncs <command>` (`up`, `down`, `migrate`, `seed`, `index`, `embed-cache refresh`, `test`, `lint`, `typecheck`, `eval ci`, `eval local`), so the same commands work in PowerShell on Windows and in CI; no Makefile dependency.
- [ ] Measure CPU, RAM and startup time of the compose stack plus the local embedding model on the dev machine and record them in `docs/`.
- [ ] `.github/workflows/ci.yml` (keyless: lint, typecheck, Tier 1 tests with Postgres and Redis service containers); the file exists locally only, no remote is created.
- [ ] Verify `[speculation:prior]` library behavior that later phases rely on: arq unique job ids and deferral (debounce), LangGraph state persistence API, Anthropic structured output and effort parameters for Haiku 5.5 per the claude-api skill, and the **minimum cacheable prompt length for Haiku 5.5** (if the understand prefix is below it, the latency and cost budgets are re-done). Record outcomes in `docs/code-standards.md` via `/docs-update`.

## Success criteria

- `uv run fashioncs up`, `migrate` and `test` pass on a clean checkout in PowerShell on Windows with no `.env` key set.
- `ruff`, `mypy --strict` clean.
- A unit test proves `FakeLLM` replays a recorded structured response and that cost is computed from `Usage` with the config price table.
- `git grep` finds no key values; `.env.example` holds names only.

## Tests

- Unit: config loading, pricing math, error mapping in the Anthropic client (with a stubbed transport), `FakeLLM` replay.

## Risks

- Library behavior differs from prior knowledge: the verification step above runs before Phase 6 depends on it; arq falls back to Redis Streams with consumer groups.

## Implementation record (2026-11-19)

Deviations are logged in `.claude/artifacts/phase0-foundation/implementation-notes.md` (local, gitignored); the ones that matter downstream:

- `LLMRequest.timeout_s` is a total deadline (SDK retries included), `Usage.model` is the requested model id (the price-table key), and `LLMClient` has `aclose()`.
- Runtime dependencies cover Phase 0 imports only; arq, LangGraph and the embedding stack are pinned in the phase that first imports them.
- The embedding-model footprint is measured in Phase 3, not here (`docs/dev-environment.md` holds the compose stack numbers).
- No server-side refusal `fallbacks` on the strong tier: it only retries `cyber`/`frontier_llm` declines and needs the beta namespace; Haiku 5.5 has none.

Library findings for later phases (details in `docs/code-standards.md`):

- Phase 6: arq ignores a duplicate `_job_id` (first deferral wins, it is never extended) and keeps the id taken while the result is kept, so the sliding 800 ms to 3 s debounce needs its own mechanism; `Worker.close()` fails on Windows.
- Phase 4: the LangGraph Postgres checkpointer uses psycopg 3, and `AsyncPostgresSaver` fails on the default Windows `ProactorEventLoop` (works on `SelectorEventLoop`).

## Review findings deferred (LOW, one review pass, owner policy)

- CI: pin `actions/checkout` and `astral-sh/setup-uv` to commit SHAs and enable Dependabot before the first push.
- `fashioncs migrate <revision>` and `fashioncs test <args>` pass arguments through unvalidated (developer-only surface).
- Redis has no password; it is loopback-bound, add `--requirepass` before any shared host.
- `Settings.prices_path` and `configure_logging` are not wired to a caller yet (Phase 4 app startup); until then the PII mask covers only code that configures logging.
- The compose Postgres user and database names are fixed while `Settings` allows overriding them.
- 401/403 map to non-retryable `LLMBadRequest`; a distinct auth error that skips the provider and alerts may be worth adding with the second provider.
- The phone mask is a stub: dict keys are not masked and stdlib loggers bypass it (full redaction in Phase 5).
- `FakeLLM.Recording.content` is typed `Any` (JSON content).
- `fashioncs migrate` runs in a subprocess that inherits `FASHIONCS_*`, while tests strip those variables: a developer with a custom `FASHIONCS_POSTGRES_PORT` migrates one database and tests another.
- The phone mask still masks a `dd-mm-yyyy hh` run without minutes; `/` dates and `hh:mm` times are excluded.
