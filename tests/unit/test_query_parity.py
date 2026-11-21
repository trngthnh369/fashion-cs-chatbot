"""Vectors that must not depend on batching (needs the local int8 model).

Skipped, never downloaded, when the model files are not in the local Hugging Face
cache (CI is keyless and has no model).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from fashioncs.eval.cache import query_texts
from fashioncs.eval.context import load_context
from fashioncs.retrieval.encoder import OnnxEncoder
from fashioncs.retrieval.generations import generation_1, generation_2
from fashioncs.retrieval.models import TOKENIZER_FILE, _cached, model_dir
from fashioncs.retrieval.ops import make_encoder
from fashioncs.retrieval.search import Retriever

ROOT = Path(__file__).resolve().parents[2]
GENERATION = generation_1()
MODEL_CACHED = all(
    _cached(GENERATION.spec, f) is not None
    for f in (TOKENIZER_FILE, GENERATION.spec.onnx_file)
)

pytestmark = [
    pytest.mark.live_model,
    pytest.mark.skipif(
        not MODEL_CACHED, reason="int8 model not in the local Hugging Face cache"
    ),
]


def test_the_cached_query_vector_is_the_served_one() -> None:
    ctx = load_context(ROOT)
    # Spread over the cache: golden variants, the extra queries and style names.
    queries = query_texts(ctx, ROOT)[::400]
    cached = make_encoder(GENERATION, "cache", ROOT)
    served = Retriever(
        GENERATION,
        OnnxEncoder(GENERATION.spec, model_dir(GENERATION.spec)),
        ctx.teencode,
        ctx.known_codes,
    )

    for query in queries:
        a = cached.encode([query], "query")[0].astype(np.float64)
        b = np.asarray(served._encode_query(query), dtype=np.float64)
        cosine = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
        # float16 storage is the only difference left.
        assert cosine > 0.99999
        assert float(np.abs(a - b).max()) < 1e-3


def test_generation_2_embeds_a_doc_the_same_alone_or_in_a_list() -> None:
    spec = generation_2().spec
    ctx = load_context(ROOT)
    docs = [c.text for c in ctx.kb_chunks][:6]
    encoder = OnnxEncoder(spec, model_dir(spec))

    listed = encoder.encode(docs, "doc")
    alone = np.vstack([encoder.encode([d], "doc") for d in docs])

    assert np.array_equal(listed, alone)
