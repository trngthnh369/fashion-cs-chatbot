"""phase 3 knowledge index: chunks by content, builds, members, pointer, generations

Vector tables are not here: each embedding generation creates its own table, with
the dimension as a literal, in its own migration.

Revision ID: 0004
Revises: 0003
Create Date: 2026-11-20
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0004"
down_revision: str | None = "0003"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "embedding_generations",
        sa.Column("generation_id", sa.SmallInteger(), nullable=False),
        sa.Column("name", sa.String(length=64), nullable=False),
        sa.Column("fingerprint_hash", sa.String(length=16), nullable=False),
        sa.Column(
            "fingerprint", postgresql.JSONB(astext_type=sa.Text()), nullable=False
        ),
        sa.Column("dim", sa.SmallInteger(), nullable=False),
        sa.Column("vector_table", sa.String(length=32), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("generation_id", name=op.f("pk_embedding_generations")),
        sa.UniqueConstraint(
            "fingerprint_hash", name=op.f("uq_embedding_generations_fingerprint_hash")
        ),
    )
    op.create_table(
        "kb_chunks",
        sa.Column("content_hash", sa.String(length=64), nullable=False),
        sa.Column("chunk_id", sa.String(length=48), nullable=False),
        sa.Column("clause_id", sa.String(length=32), nullable=False),
        sa.Column("doc_id", sa.String(length=32), nullable=False),
        sa.Column("revision", sa.SmallInteger(), nullable=True),
        sa.Column("doc_type", sa.String(length=16), nullable=False),
        sa.Column("effective_from", sa.Date(), nullable=True),
        sa.Column("effective_to", sa.Date(), nullable=True),
        sa.Column("lang", sa.String(length=8), nullable=False),
        sa.Column("section_path", sa.Text(), nullable=False),
        sa.Column("title", sa.Text(), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("title_folded", sa.Text(), nullable=False),
        sa.Column("text_folded", sa.Text(), nullable=False),
        sa.Column("lexical_text", sa.Text(), nullable=False),
        sa.Column("text_hash", sa.String(length=64), nullable=False),
        sa.Column("unaccented_hash", sa.String(length=64), nullable=False),
        sa.Column(
            "tsv",
            postgresql.TSVECTOR(),
            sa.Computed("to_tsvector('simple', lexical_text)", persisted=True),
            nullable=False,
        ),
        sa.Column("depends_on", postgresql.ARRAY(sa.String(length=32)), nullable=False),
        sa.Column("part", sa.SmallInteger(), nullable=False),
        sa.Column("token_count", sa.Integer(), nullable=False),
        sa.Column("pipeline_version", sa.String(length=16), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "doc_type IN ('policy', 'faq', 'size_guide', 'care_guide', 'product')",
            name=op.f("ck_kb_chunks_doc_type"),
        ),
        sa.PrimaryKeyConstraint("content_hash", name=op.f("pk_kb_chunks")),
    )
    op.create_index(
        op.f("ix_kb_chunks_doc_type_clause_id"),
        "kb_chunks",
        ["doc_type", "clause_id"],
        unique=False,
    )
    op.create_index(
        "ix_kb_chunks_title_folded_trgm",
        "kb_chunks",
        ["title_folded"],
        unique=False,
        postgresql_using="gin",
        postgresql_ops={"title_folded": "gin_trgm_ops"},
    )
    op.create_index(op.f("ix_kb_chunks_text_hash"), "kb_chunks", ["text_hash"])
    op.create_index(
        op.f("ix_kb_chunks_unaccented_hash"), "kb_chunks", ["unaccented_hash"]
    )
    op.create_index(
        op.f("ix_kb_chunks_tsv"),
        "kb_chunks",
        ["tsv"],
        unique=False,
        postgresql_using="gin",
    )
    op.create_table(
        "index_builds",
        sa.Column("build_id", sa.String(length=24), nullable=False),
        sa.Column("source_hash", sa.String(length=64), nullable=False),
        sa.Column("catalog_hash", sa.String(length=64), nullable=False),
        sa.Column("pipeline_version", sa.String(length=16), nullable=False),
        sa.Column("generation_id", sa.SmallInteger(), nullable=False),
        sa.Column("chunk_count", sa.Integer(), nullable=False),
        sa.Column("status", sa.String(length=12), nullable=False),
        sa.Column(
            "eval_report", postgresql.JSONB(astext_type=sa.Text()), nullable=True
        ),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("published_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint(
            "status IN ('building', 'published', 'retired')",
            name=op.f("ck_index_builds_status"),
        ),
        sa.ForeignKeyConstraint(
            ["generation_id"],
            ["embedding_generations.generation_id"],
            name=op.f("fk_index_builds_generation_id_embedding_generations"),
        ),
        sa.PrimaryKeyConstraint("build_id", name=op.f("pk_index_builds")),
    )
    op.create_table(
        "index_build_members",
        sa.Column("build_id", sa.String(length=24), nullable=False),
        sa.Column("content_hash", sa.String(length=64), nullable=False),
        sa.ForeignKeyConstraint(
            ["build_id"],
            ["index_builds.build_id"],
            name=op.f("fk_index_build_members_build_id_index_builds"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["content_hash"],
            ["kb_chunks.content_hash"],
            name=op.f("fk_index_build_members_content_hash_kb_chunks"),
        ),
        sa.PrimaryKeyConstraint(
            "build_id", "content_hash", name=op.f("pk_index_build_members")
        ),
    )
    op.create_table(
        "index_pointer",
        sa.Column("pointer_id", sa.SmallInteger(), nullable=False),
        sa.Column("build_id", sa.String(length=24), nullable=False),
        sa.Column("generation_id", sa.SmallInteger(), nullable=False),
        sa.Column("switched_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("pointer_id = 1", name=op.f("ck_index_pointer_singleton")),
        sa.ForeignKeyConstraint(
            ["build_id"],
            ["index_builds.build_id"],
            name=op.f("fk_index_pointer_build_id_index_builds"),
        ),
        sa.ForeignKeyConstraint(
            ["generation_id"],
            ["embedding_generations.generation_id"],
            name=op.f("fk_index_pointer_generation_id_embedding_generations"),
        ),
        sa.PrimaryKeyConstraint("pointer_id", name=op.f("pk_index_pointer")),
    )


def downgrade() -> None:
    op.drop_table("index_pointer")
    op.drop_table("index_build_members")
    op.drop_table("index_builds")
    op.drop_index(op.f("ix_kb_chunks_unaccented_hash"), table_name="kb_chunks")
    op.drop_index(op.f("ix_kb_chunks_text_hash"), table_name="kb_chunks")
    op.drop_index(
        op.f("ix_kb_chunks_tsv"), table_name="kb_chunks", postgresql_using="gin"
    )
    op.drop_index(
        "ix_kb_chunks_title_folded_trgm",
        table_name="kb_chunks",
        postgresql_using="gin",
        postgresql_ops={"title_folded": "gin_trgm_ops"},
    )
    op.drop_index(op.f("ix_kb_chunks_doc_type_clause_id"), table_name="kb_chunks")
    op.drop_table("kb_chunks")
    op.drop_table("embedding_generations")
