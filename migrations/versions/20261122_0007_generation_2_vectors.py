"""embedding generation 2: bge-m3 int8, one text per encoder call, vector(1024)

The same weights as generation 1. The int8 graph quantizes activations per batch, so
a text embedded inside a batch gets a different vector than the same text embedded
alone (cosine 0.983 on dev). Generation 2 embeds every doc and query alone, so a
vector depends only on its text (plans/261119-k7q2-fashion-cs-chatbot/phase-03-rag.md,
"Generation 2"). Never edited from here on; the fingerprint is a literal on purpose.

Revision ID: 0007
Revises: 0006
Create Date: 2026-11-22
"""

import json
from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0007"
down_revision: str | None = "0006"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

FINGERPRINT = {
    "dim": 1024,
    "doc_prefix": "",
    "dtype": "int8",
    "max_batch": 1,
    "max_length": 1024,
    "model_id": "Xenova/bge-m3",
    "name": "bge-m3-int8-alone",
    "normalize": True,
    "normalizer_version": "vi-norm-1",
    "onnx_file": "onnx/model_quantized.onnx",
    "pooling": "cls",
    "query_prefix": "",
    "revision": "4de13258303883538bd53b696b452bf8099f0858",
}
FINGERPRINT_HASH = "4d045f99d5be60a4"


def upgrade() -> None:
    op.execute(
        "CREATE TABLE kb_vectors_g2 ("
        " text_hash varchar(64) NOT NULL,"
        " embedding vector(1024) NOT NULL,"
        " CONSTRAINT pk_kb_vectors_g2 PRIMARY KEY (text_hash))"
    )
    op.execute(
        sa.text(
            "INSERT INTO embedding_generations (generation_id, name, fingerprint_hash,"
            " fingerprint, dim, vector_table, created_at)"
            " VALUES (2, :name, :hash, CAST(:fp AS jsonb), 1024, 'kb_vectors_g2',"
            " now())"
        ).bindparams(
            name=FINGERPRINT["name"],
            hash=FINGERPRINT_HASH,
            fp=json.dumps(FINGERPRINT, sort_keys=True),
        )
    )


def downgrade() -> None:
    op.execute("DELETE FROM index_pointer WHERE generation_id = 2")
    # index_build_members goes with its builds (ON DELETE CASCADE).
    op.execute("DELETE FROM index_builds WHERE generation_id = 2")
    op.execute("DELETE FROM embedding_generations WHERE generation_id = 2")
    op.execute("DROP TABLE kb_vectors_g2")
