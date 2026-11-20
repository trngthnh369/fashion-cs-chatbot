"""Incremental, idempotent index builds (Phase 3, section 3.8).

A build is identified by its content: the hash of every knowledge chunk, every
product doc, the pipeline version and the embedding generation. Building:

1. nothing changed (the pointer already names that build) -> write nothing;
2. otherwise insert only chunk rows and vectors that do not exist yet (keyed by
   content hash), record the build and its members, and, when ``publish`` is set,
   retire the old build and move the pointer, all in one transaction, so readers
   see the old build or the new one, never a mix. A crash before the commit
   leaves the old build live.
"""

from __future__ import annotations

import asyncio
import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from sqlalchemy import select, text, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from fashioncs.data.validate.knowledge import knowledge_issues
from fashioncs.db.models import (
    Category,
    EmbeddingGeneration,
    IndexBuild,
    IndexBuildMember,
    IndexPointer,
    KbChunk,
    Style,
    Variant,
)
from fashioncs.knowledge.chunks import (
    Chunk,
    StyleFacts,
    knowledge_chunks,
    pipeline_version,
    product_chunk,
)
from fashioncs.knowledge.sources import KnowledgeBase
from fashioncs.retrieval.catalog_docs import style_facts
from fashioncs.retrieval.encoder import Encoder, Vectors
from fashioncs.retrieval.generations import Generation
from fashioncs.retrieval.search import vector_literal

BUILDING, PUBLISHED, RETIRED = "building", "published", "retired"
POINTER_ID = 1


# Rows per INSERT: asyncpg binds at most 32767 parameters per statement and a chunk
# row has about 22 columns.
INSERT_BATCH = 500


class IndexTooLarge(ValueError):
    """More rows than the generation's exact-scan budget (an HNSW decision)."""


class KnowledgeRejected(ValueError):
    """The knowledge breaks a rule (a missing or cyclic ``depends_on``, ...)."""


class GenerationMismatch(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class BuildOutcome:
    build_id: str
    created: bool
    new_chunks: int
    new_vectors: int
    published: bool


def digest(hashes: Sequence[str]) -> str:
    return hashlib.sha256("\n".join(sorted(hashes)).encode()).hexdigest()


async def load_style_facts(session: AsyncSession) -> list[StyleFacts]:
    def rows(objs: Sequence[Any], cols: Sequence[str]) -> list[dict[str, Any]]:
        return [{c: getattr(o, c) for c in cols} for o in objs]

    styles = (await session.scalars(select(Style))).all()
    categories = (await session.scalars(select(Category))).all()
    variants = (await session.scalars(select(Variant))).all()
    return style_facts(
        rows(
            styles,
            [
                "style_code",
                "name",
                "category_code",
                "gender",
                "material",
                "fit",
                "occasion_tags",
                "description",
            ],
        ),
        rows(categories, ["category_code", "name_vi"]),
        rows(variants, ["sku", "style_code", "color_name"]),
    )


@dataclass(frozen=True, slots=True)
class Plan:
    build_id: str
    knowledge_hash: str
    catalog_hash: str
    pipeline: str
    chunks: tuple[Chunk, ...]


def plan_build(
    knowledge: KnowledgeBase,
    facts: Sequence[StyleFacts],
    generation: Generation,
    teencode_path: Path,
) -> Plan:
    issues = list(knowledge_issues(knowledge))
    if issues:
        listed = "; ".join(str(i) for i in issues[:5])
        raise KnowledgeRejected(f"{len(issues)} knowledge issue(s): {listed}")
    pipeline = pipeline_version(teencode_path)
    kb = knowledge_chunks(knowledge, pipeline)
    products = [product_chunk(f, pipeline) for f in facts]
    rows = 2 * (
        len(kb) + len(products)
    )  # a vector for the text and its unaccented form
    if rows > generation.exact_scan_max_rows:
        raise IndexTooLarge(
            f"{rows} vectors exceed the exact-scan budget of "
            f"{generation.exact_scan_max_rows}; an ANN index is a new decision"
        )
    knowledge_hash = digest([c.content_hash for c in kb])
    catalog_hash = digest([c.content_hash for c in products])
    raw = f"{knowledge_hash}|{catalog_hash}|{pipeline}|{generation.generation_id}"
    build_id = "b-" + hashlib.sha256(raw.encode()).hexdigest()[:20]
    return Plan(build_id, knowledge_hash, catalog_hash, pipeline, (*kb, *products))


async def check_generation(session: AsyncSession, generation: Generation) -> None:
    row = await session.get(EmbeddingGeneration, generation.generation_id)
    spec = generation.spec
    if row is None or row.fingerprint_hash != spec.fingerprint_hash():
        raise GenerationMismatch(
            f"generation {generation.generation_id} in the database does not match "
            f"{spec.name}; its migration must insert the same fingerprint"
        )


async def build_index(
    sessions: async_sessionmaker[AsyncSession],
    knowledge: KnowledgeBase,
    generation: Generation,
    encoder: Encoder,
    teencode_path: Path,
    now: datetime,
    *,
    publish: bool = True,
) -> BuildOutcome:
    async with sessions() as session:
        await check_generation(session, generation)
        facts = await load_style_facts(session)
        plan = plan_build(knowledge, facts, generation, teencode_path)
        pointer = await session.get(IndexPointer, POINTER_ID)
        if pointer is not None and pointer.build_id == plan.build_id:
            return BuildOutcome(plan.build_id, False, 0, 0, True)
        hashes = [c.content_hash for c in plan.chunks]
        have_chunks = set(
            await session.scalars(
                select(KbChunk.content_hash).where(KbChunk.content_hash.in_(hashes))
            )
        )
        have_vectors = set(
            await session.scalars(
                text(
                    f"SELECT text_hash FROM {generation.vector_table} "  # noqa: S608
                    "WHERE text_hash = ANY(:hashes)"
                ),
                {"hashes": [h for c in plan.chunks for h, _ in vector_inputs(c)]},
            )
        )
    to_embed = sorted(
        {
            key: doc
            for c in plan.chunks
            for key, doc in vector_inputs(c)
            if key not in have_vectors
        }.items()
    )
    vectors: Vectors = np.zeros((0, generation.spec.dim), dtype=np.float32)
    if to_embed:
        vectors = await asyncio.to_thread(
            encoder.encode, [doc for _, doc in to_embed], "doc"
        )
    new_chunks = [c for c in plan.chunks if c.content_hash not in have_chunks]
    async with sessions.begin() as session:
        for start in range(0, len(new_chunks), INSERT_BATCH):
            batch = new_chunks[start : start + INSERT_BATCH]
            await session.execute(
                insert(KbChunk)
                .values([_chunk_row(c, now) for c in batch])
                .on_conflict_do_nothing()
            )
        if to_embed:
            await session.execute(
                text(
                    f"INSERT INTO {generation.vector_table} (text_hash, embedding) "  # noqa: S608
                    "VALUES (:h, CAST(:v AS vector)) ON CONFLICT DO NOTHING"
                ),
                [
                    {"h": key, "v": vector_literal(v)}
                    for (key, _), v in zip(to_embed, vectors, strict=True)
                ],
            )
        await _record_build(session, plan, generation, now)
        if publish:
            await publish_build(session, plan.build_id, generation.generation_id, now)
    return BuildOutcome(plan.build_id, True, len(new_chunks), len(to_embed), publish)


def vector_inputs(chunk: Chunk) -> list[tuple[str, str]]:
    """``(vector key, doc text)``: the text, and its unaccented form."""
    return [
        (chunk.text_hash, chunk.text),
        (chunk.unaccented_hash, chunk.unaccented_text),
    ]


def _chunk_row(chunk: Chunk, now: datetime) -> dict[str, Any]:
    return {
        "content_hash": chunk.content_hash,
        "chunk_id": chunk.chunk_id,
        "clause_id": chunk.clause_id,
        "doc_id": chunk.doc_id,
        "revision": chunk.revision,
        "doc_type": chunk.doc_type.value,
        "effective_from": chunk.effective_from,
        "effective_to": chunk.effective_to,
        "lang": chunk.lang,
        "section_path": chunk.section_path,
        "title": chunk.title,
        "text": chunk.text,
        "title_folded": chunk.title_folded,
        "text_folded": chunk.text_folded,
        "lexical_text": chunk.lexical_text,
        "text_hash": chunk.text_hash,
        "unaccented_hash": chunk.unaccented_hash,
        "depends_on": list(chunk.depends_on),
        "part": chunk.part,
        "token_count": chunk.token_count,
        "pipeline_version": chunk.pipeline_version,
        "created_at": now,
    }


async def _record_build(
    session: AsyncSession, plan: Plan, generation: Generation, now: datetime
) -> None:
    existing = await session.get(IndexBuild, plan.build_id)
    if existing is not None and existing.status == RETIRED:
        # Content went back to an earlier build (a revert): gate it again.
        existing.status = BUILDING
        await session.flush()
    if existing is None:
        session.add(
            IndexBuild(
                build_id=plan.build_id,
                source_hash=plan.knowledge_hash,
                catalog_hash=plan.catalog_hash,
                pipeline_version=plan.pipeline,
                generation_id=generation.generation_id,
                chunk_count=len(plan.chunks),
                status=BUILDING,
                eval_report=None,
                created_at=now,
                published_at=None,
            )
        )
        await session.flush()
    await session.execute(
        insert(IndexBuildMember)
        .values(
            [
                {"build_id": plan.build_id, "content_hash": c.content_hash}
                for c in plan.chunks
            ]
        )
        .on_conflict_do_nothing()
    )


async def publish_build(
    session: AsyncSession,
    build_id: str,
    generation_id: int,
    now: datetime,
    eval_report: dict[str, Any] | None = None,
) -> None:
    """Retire the published build and point readers at ``build_id`` (one commit)."""
    await session.execute(
        update(IndexBuild)
        .where(IndexBuild.status == PUBLISHED, IndexBuild.build_id != build_id)
        .values(status=RETIRED)
    )
    values: dict[str, Any] = {"status": PUBLISHED, "published_at": now}
    if eval_report is not None:
        values["eval_report"] = eval_report
    await session.execute(
        update(IndexBuild).where(IndexBuild.build_id == build_id).values(**values)
    )
    await session.execute(
        insert(IndexPointer)
        .values(
            pointer_id=POINTER_ID,
            build_id=build_id,
            generation_id=generation_id,
            switched_at=now,
        )
        .on_conflict_do_update(
            index_elements=[IndexPointer.pointer_id],
            set_={
                "build_id": build_id,
                "generation_id": generation_id,
                "switched_at": now,
            },
        )
    )
