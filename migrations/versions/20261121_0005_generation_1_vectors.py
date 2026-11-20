"""embedding generation 1: bge-m3 int8, vector(1024)

Written after the bake-off (eval/reports/bakeoff-2026-11-21.md). The rule chose no
model (bge-m3 had the best recall, 0.876 accented, but a query p95 of 109 ms against
the 100 ms budget); generation 1 = bge-m3 by the coordinator's decision of
2026-11-21, with the latency measurement or a dated waiver recorded in
plans/261119-k7q2-fashion-cs-chatbot/phase-03-rag.md. Never edited from here on: a
model change is a new generation with its own migration and table. The dimension and
the fingerprint are literals on purpose.

Revision ID: 0005
Revises: 0004
Create Date: 2026-11-21
"""

import json
from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0005"
down_revision: str | None = "0004"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

FINGERPRINT = {
    "dim": 1024,
    "doc_prefix": "",
    "dtype": "int8",
    "max_length": 1024,
    "model_id": "Xenova/bge-m3",
    "name": "bge-m3-int8",
    "normalize": True,
    "normalizer_version": "vi-norm-1",
    "onnx_file": "onnx/model_quantized.onnx",
    "pooling": "cls",
    "query_prefix": "",
    "revision": "4de13258303883538bd53b696b452bf8099f0858",
}
FINGERPRINT_HASH = "d3999a00b1f9806d"


def upgrade() -> None:
    op.execute(
        "CREATE TABLE kb_vectors_g1 ("
        " text_hash varchar(64) NOT NULL,"
        " embedding vector(1024) NOT NULL,"
        " CONSTRAINT pk_kb_vectors_g1 PRIMARY KEY (text_hash))"
    )
    op.execute(
        sa.text(
            "INSERT INTO embedding_generations (generation_id, name, fingerprint_hash,"
            " fingerprint, dim, vector_table, created_at)"
            " VALUES (1, :name, :hash, CAST(:fp AS jsonb), 1024, 'kb_vectors_g1',"
            " now())"
        ).bindparams(
            name=FINGERPRINT["name"],
            hash=FINGERPRINT_HASH,
            fp=json.dumps(FINGERPRINT, sort_keys=True),
        )
    )


def downgrade() -> None:
    op.execute("DELETE FROM index_pointer WHERE generation_id = 1")
    op.execute("DELETE FROM index_builds WHERE generation_id = 1")
    op.execute("DELETE FROM embedding_generations WHERE generation_id = 1")
    op.execute("DROP TABLE kb_vectors_g1")
