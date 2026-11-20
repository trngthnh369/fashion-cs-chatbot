**Last Updated:** 2026-11-19

# Development environment

## Quick start (PowerShell or any shell)

```
uv sync
uv run fashioncs up        # Postgres 16 + pgvector on 127.0.0.1:45432, Redis 7 on 127.0.0.1:46379
uv run fashioncs migrate   # alembic upgrade head
uv run fashioncs test      # unit + integration; no API key needed
uv run fashioncs lint
uv run fashioncs typecheck
uv run fashioncs down      # add -v to drop the data volumes
```

No `.env` is needed.
To use a real model locally, copy `.env.example` to `.env` and set `FASHIONCS_ANTHROPIC_API_KEY`.

## Measured footprint (Phase 0, 2026-11-19)

Machine: Windows 11, Docker 28.5.1, Python 3.12.11 via uv.

| Measure | Value |
|---|---|
| `fashioncs up`, first run (includes image pull) | 66.5 s |
| `docker compose up -d --wait`, warm (images present, after `down`) | 4.2 s |
| Postgres container at idle | ~5% CPU, 63 MiB RAM |
| Redis container at idle | ~4% CPU, 10 MiB RAM |
| Images on disk | `pgvector/pgvector:pg16` 647 MB, `redis:7-alpine` 58 MB |

The local embedding model is not measured yet: it is chosen in the Phase 3 bake-off, and its CPU, RAM and load time are recorded there.
