"""The committed embedding cache of a generation (Phase 3, section 3.10).

``refresh`` re-embeds, with the live encoder, every chunk, every golden query
variant, every style name and the extra test queries, and rewrites
``eval/fixtures/embeddings/g<N>/``. CI only ever reads it (``CachedEncoder``).
"""

from __future__ import annotations

from pathlib import Path

import yaml

from fashioncs.eval.context import EvalContext
from fashioncs.knowledge.normalize import prepare_query
from fashioncs.retrieval.encoder import Encoder, Kind, write_cache
from fashioncs.retrieval.generations import Generation

CACHE_ROOT = Path("eval/fixtures/embeddings")
EXTRA_QUERIES = CACHE_ROOT / "extra_queries.yaml"


def cache_dir(generation: Generation, root: Path = Path(".")) -> Path:
    return root / CACHE_ROOT / f"g{generation.generation_id}"


def query_texts(ctx: EvalContext, root: Path = Path(".")) -> list[str]:
    raw: list[str] = []
    for item in ctx.golden.items:
        raw.extend(item.variants.values())
    raw.extend(
        str(q) for q in yaml.safe_load((root / EXTRA_QUERIES).read_text("utf-8"))
    )
    raw.extend(s["name"] for s in ctx.dataset.tables["styles"])
    return [
        prepare_query(q, ctx.teencode, ctx.known_codes).embedding_input for q in raw
    ]


def cache_inputs(ctx: EvalContext, root: Path = Path(".")) -> list[tuple[str, Kind]]:
    chunks = (*ctx.kb_chunks, *ctx.product_chunks)
    docs: list[tuple[str, Kind]] = [(c.text, "doc") for c in chunks]
    docs += [(c.unaccented_text, "doc") for c in chunks]
    queries: list[tuple[str, Kind]] = [(q, "query") for q in query_texts(ctx, root)]
    return docs + queries


def refresh(
    ctx: EvalContext, generation: Generation, encoder: Encoder, root: Path = Path(".")
) -> int:
    return write_cache(
        generation.spec, cache_dir(generation, root), cache_inputs(ctx, root), encoder
    )
