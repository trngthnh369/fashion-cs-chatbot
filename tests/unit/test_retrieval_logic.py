"""Pure Phase 3 logic: chunking, scoring, the answer decision, fusion, the cache."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from fashioncs.eval.cache import cache_dir
from fashioncs.eval.golden import (
    canonical_ids,
    overlap,
    teencode_variant,
    typo_variant,
)
from fashioncs.eval.metrics import (
    cluster_bootstrap,
    ndcg_at,
    p95,
    recall_at,
    reciprocal_rank,
)
from fashioncs.knowledge.chunks import (
    MAX_CHUNK_SYLLABLES,
    knowledge_chunks,
    pipeline_version,
    render_params,
    split_sentences,
)
from fashioncs.knowledge.normalize import Teencode, prepare_query
from fashioncs.knowledge.sources import KnowledgeBase
from fashioncs.retrieval.encoder import (
    CACHE_MANIFEST,
    CachedEncoder,
    EmbeddingCacheMiss,
    EncoderSpec,
    Kind,
    write_cache,
)
from fashioncs.retrieval.generations import (
    Fusion,
    Thresholds,
    generation_1,
    generation_2,
)
from fashioncs.retrieval.indexer import KnowledgeRejected, plan_build
from fashioncs.retrieval.search import (
    MAX_QUERY_CHARS,
    QueryTooLong,
    RankLists,
    Retriever,
    Row,
    Signals,
    decide,
    fused_order,
    query_mode,
    rrf,
    tsquery,
)
from fashioncs.tools.ports import Decision

ROOT = Path(__file__).resolve().parents[2]
TEENCODE = ROOT / "knowledge" / "teencode.yaml"
THRESHOLDS = Thresholds(
    dense_answer=0.6,
    dense_clarify=0.4,
    dense_floor=0.3,
    lexical_answer=0.75,
    lexical_clarify=0.5,
)

# --- chunking -----------------------------------------------------------------


def test_render_params_fills_slots_from_the_revision() -> None:
    assert render_params("Trong {{param:days}} ngày.", {"days": 7}) == "Trong 7 ngày."


def test_split_sentences_cuts_only_between_sentences() -> None:
    sentence = " ".join(["chữ"] * 40) + "."
    parts = split_sentences(" ".join([sentence] * 3), limit=100)
    assert len(parts) == 2
    assert all(p.endswith(".") for p in parts)


def test_every_shipped_chunk_is_within_the_size_limit(
    knowledge: KnowledgeBase,
) -> None:
    chunks = knowledge_chunks(knowledge, pipeline_version(TEENCODE))
    assert chunks
    assert all(c.token_count <= MAX_CHUNK_SYLLABLES + 20 for c in chunks)


def test_chunk_ids_carry_the_revision_and_are_unique(
    knowledge: KnowledgeBase,
) -> None:
    chunks = knowledge_chunks(knowledge, pipeline_version(TEENCODE))
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids))
    policies = [c for c in chunks if c.revision is not None]
    assert all(f"@r{c.revision}" in c.chunk_id for c in policies)


def test_text_hash_ignores_the_validity_dates_but_content_hash_does_not(
    knowledge: KnowledgeBase,
) -> None:
    chunk = knowledge_chunks(knowledge, pipeline_version(TEENCODE))[0]
    closed = type(chunk)(**{**_fields(chunk), "effective_to": chunk.effective_from})
    assert closed.text_hash == chunk.text_hash  # the vector is reused
    assert closed.content_hash != chunk.content_hash  # the row is new


def _with_depends_on(kb: KnowledgeBase, clause_id: str, target: str) -> Any:
    revision = next(
        r for r in kb.policies if any(c.clause_id == clause_id for c in r.clauses)
    )
    clauses = tuple(
        c.model_copy(update={"depends_on": (*c.depends_on, target)})
        if c.clause_id == clause_id
        else c
        for c in revision.clauses
    )
    changed = revision.model_copy(update={"clauses": clauses})
    policies = tuple(changed if r is revision else r for r in kb.policies)
    return kb.model_copy(update={"policies": policies})


@pytest.mark.parametrize(
    ("clause_id", "target", "code"),
    [
        ("EXC-1.2", "EXC-1.1", "DEPENDS_CYCLE"),
        ("EXC-1.2", "EXC-9.9", "DEPENDS_MISSING"),
    ],
)
def test_the_index_refuses_broken_dependencies(
    knowledge: KnowledgeBase, clause_id: str, target: str, code: str
) -> None:
    broken = _with_depends_on(knowledge, clause_id, target)
    with pytest.raises(KnowledgeRejected, match=code):
        plan_build(broken, [], generation_1(), TEENCODE)


def test_the_pipeline_version_changes_with_the_teencode_file(tmp_path: Path) -> None:
    edited = tmp_path / "teencode.yaml"
    edited.write_text(TEENCODE.read_text(encoding="utf-8") + "zz: thêm\n", "utf-8")
    assert pipeline_version(edited) != pipeline_version(TEENCODE)


def _fields(chunk: Any) -> dict[str, Any]:
    return {name: getattr(chunk, name) for name in chunk.__dataclass_fields__}


# --- golden set ---------------------------------------------------------------


def test_equivalent_sources_score_as_one() -> None:
    assert canonical_ids(["SHP-1.4", "FAQ-002", "RET-1.1"]) == ["FAQ-002", "RET-1.1"]


def test_overlap_counts_content_tokens_only() -> None:
    assert overlap("mình trả hàng được không", "Trả hàng trong 7 ngày") == 1.0
    assert overlap("đổi size", "Trả hàng") == 0.0


def test_variants_are_deterministic() -> None:
    assert typo_variant("chính sách đổi hàng", "q1") == typo_variant(
        "chính sách đổi hàng", "q1"
    )
    assert typo_variant("chính sách đổi hàng", "q1") != "chính sách đổi hàng"
    assert teencode_variant("không được") != "không được"


# --- metrics ------------------------------------------------------------------


def test_recall_divides_by_what_fits_in_the_top_k() -> None:
    assert recall_at(["a", "x", "b"], ["a", "b"], 5) == 1.0
    assert recall_at(["a", "x"], ["a", "b", "c"], 1) == 1.0
    assert recall_at(["x"], [], 5) == 0.0


def test_reciprocal_rank_and_ndcg() -> None:
    assert reciprocal_rank(["x", "a"], ["a"]) == 0.5
    assert reciprocal_rank(["x"], ["a"]) == 0.0
    assert ndcg_at(["a"], ["a"], 10) == 1.0
    assert 0 < ndcg_at(["x", "a"], ["a"], 10) < 1


def test_cluster_bootstrap_is_reproducible_and_brackets_the_mean() -> None:
    values = {f"q{i}": float(i % 2) for i in range(40)}
    clusters = {f"q{i}": f"g{i // 4}" for i in range(40)}
    first = cluster_bootstrap(values, clusters)
    assert first == cluster_bootstrap(values, clusters)
    assert first.low <= first.mean <= first.high
    assert first.n == 40


def test_p95_interpolates() -> None:
    assert p95([float(i) for i in range(101)]) == pytest.approx(95.0)


# --- answer decision ----------------------------------------------------------


def _row(words: str, cosine: float) -> Row:
    return Row(
        content_hash="h",
        chunk_id="C@r1",
        clause_id="C",
        doc_id="d",
        revision=1,
        doc_type="policy",
        title="t",
        text=words,
        depends_on=(),
        part=1,
        lexical=0.0,
        lexical_match=False,
        lexical_norm=0.0,
        lexical_norm_match=False,
        fuzzy=0.0,
        cosine=cosine,
        folded_tokens=frozenset(words.split()),
    )


def _signals(query: str, rows: list[Row]) -> Signals:
    """Signals built the way the retriever builds them."""
    return Retriever.signals(rows, prepare_query(query, Teencode({})))


CORPUS_WORDS = "tra hang trong bay ngay doi size"


@pytest.mark.parametrize(
    ("query", "cosine", "expected"),
    [
        ("trả hàng", 0.65, Decision.ANSWER),  # strong dense match
        ("trả hàng", 0.35, Decision.ANSWER),  # every word shared, above the floor
        ("trả hàng", 0.25, Decision.CLARIFY),  # shared words, below the floor
        ("đổi áo khoác", 0.45, Decision.CLARIFY),  # one shared word, dense clarify
        ("đổi áo khoác", 0.2, Decision.ABSTAIN),
    ],
)
def test_decide_on_signals_from_rows(
    query: str, cosine: float, expected: Decision
) -> None:
    signals = _signals(query, [_row(CORPUS_WORDS, cosine)])
    assert decide(signals, THRESHOLDS) is expected


def test_no_shared_word_and_no_strong_match_abstains() -> None:
    gibberish = _signals("qwxz plmokn zzzyx", [_row(CORPUS_WORDS, 0.45)])
    assert gibberish.coverage == 0
    assert decide(gibberish, THRESHOLDS) is Decision.ABSTAIN


def test_no_shared_word_with_a_strong_match_still_answers() -> None:
    english = _signals("return window", [_row(CORPUS_WORDS, 0.7)])
    assert decide(english, THRESHOLDS) is Decision.ANSWER


def test_a_query_of_function_words_only_is_not_treated_as_unknown() -> None:
    vague = _signals("còn không shop", [_row(CORPUS_WORDS, 0.45)])
    assert vague.coverage == 1.0
    assert decide(vague, THRESHOLDS) is Decision.CLARIFY


def test_query_mode_follows_the_accents() -> None:
    assert query_mode("trả hàng") == "accented"
    assert query_mode("tra hang") == "unaccented"


def test_tsquery_ors_content_syllables_and_bigrams() -> None:
    assert (
        tsquery(["tra", "hang", "duoc", "khong"]) == "tra | hang | trahang | hangduoc"
    )
    assert tsquery(["co", "khong"]) is None


# --- fusion -------------------------------------------------------------------


def test_rrf_rewards_agreement_and_skips_zero_weights() -> None:
    scores = rrf([["a", "b"], ["b"]])
    assert scores["b"] > scores["a"]
    assert rrf([["a"], ["b"]], [1.0, 0.0]) == {"a": pytest.approx(1 / 61)}


def test_fused_order_is_deterministic_on_ties() -> None:
    lists = RankLists(
        dense=(("d", "B"), ("d", "A")),
        lexical=(("d", "A"), ("d", "B")),
        lexical_norm=(),
        fuzzy=(),
    )
    # Equal fused scores: the clause id breaks the tie.
    assert fused_order(lists, Fusion(1, 1, 1), 2) == [("d", "A"), ("d", "B")]
    assert fused_order(lists, Fusion(1, 0, 0), 2) == [("d", "B"), ("d", "A")]


# --- embedding cache ----------------------------------------------------------

SPEC = EncoderSpec(
    name="toy",
    model_id="toy/toy",
    revision="0" * 40,
    onnx_file="model.onnx",
    dim=4,
    query_prefix="q: ",
    doc_prefix="d: ",
    pooling="mean",
    dtype="fp32",
)


class CountingEncoder:
    spec = SPEC

    def __init__(self) -> None:
        self.seen: list[str] = []
        self.calls: list[tuple[str, int]] = []  # (kind, texts in the call)

    def encode(self, texts: Any, kind: Any) -> Any:
        self.seen += list(texts)
        self.calls.append((kind, len(texts)))
        return np.array([[len(t), 1.0, 0.0, 0.0] for t in texts], dtype=np.float32)


def test_the_cache_round_trips_and_reuses_rows(tmp_path: Path) -> None:
    first = CountingEncoder()
    write_cache(SPEC, tmp_path, [("áo", "doc"), ("quần", "query")], first)
    second = CountingEncoder()
    write_cache(SPEC, tmp_path, [("áo", "doc"), ("đầm", "doc")], second)

    assert second.seen == ["đầm"]  # only the new text is embedded
    cached = CachedEncoder(SPEC, tmp_path)
    assert cached.encode(["áo"], "doc")[0][0] == 2.0
    with pytest.raises(EmbeddingCacheMiss):
        cached.encode(["quần"], "query")  # dropped: no longer listed


def test_queries_are_cached_one_per_call_as_serving_embeds_them(
    tmp_path: Path,
) -> None:
    encoder = CountingEncoder()
    items: list[tuple[str, Kind]] = [
        ("áo", "doc"),
        ("quần", "doc"),
        ("đổi size", "query"),
        ("trả hàng", "query"),
    ]

    write_cache(SPEC, tmp_path, items, encoder)

    assert [n for kind, n in encoder.calls if kind == "query"] == [1, 1]
    assert [n for kind, n in encoder.calls if kind == "doc"] == [2]
    manifest = json.loads((tmp_path / CACHE_MANIFEST).read_text(encoding="utf-8"))
    assert manifest["query_batch"] == 1


def _as_batched_cache(cache: Path) -> None:
    """Rewrite a manifest as a cache written before queries were embedded alone."""
    manifest = json.loads((cache / CACHE_MANIFEST).read_text(encoding="utf-8"))
    del manifest["query_batch"]
    (cache / CACHE_MANIFEST).write_text(json.dumps(manifest), encoding="utf-8")


def test_a_batched_query_cache_is_refused_for_queries_only(tmp_path: Path) -> None:
    write_cache(
        SPEC, tmp_path, [("áo", "doc"), ("đổi size", "query")], CountingEncoder()
    )
    _as_batched_cache(tmp_path)
    cached = CachedEncoder(SPEC, tmp_path)

    assert cached.encode(["áo"], "doc")[0][0] == 2.0
    with pytest.raises(EmbeddingCacheMiss, match="batches"):
        cached.encode(["đổi size"], "query")


@pytest.mark.parametrize("bad", [True, 1.0, "1"])
def test_a_malformed_query_batch_is_refused(tmp_path: Path, bad: object) -> None:
    write_cache(SPEC, tmp_path, [("áo", "doc")], CountingEncoder())
    manifest = json.loads((tmp_path / CACHE_MANIFEST).read_text(encoding="utf-8"))
    manifest["query_batch"] = bad
    (tmp_path / CACHE_MANIFEST).write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(EmbeddingCacheMiss, match="bad query_batch"):
        CachedEncoder(SPEC, tmp_path)


def test_a_refresh_reembeds_batched_queries_and_keeps_doc_rows(tmp_path: Path) -> None:
    items: list[tuple[str, Kind]] = [("áo", "doc"), ("đổi size", "query")]
    write_cache(SPEC, tmp_path, items, CountingEncoder())
    _as_batched_cache(tmp_path)
    again = CountingEncoder()

    write_cache(SPEC, tmp_path, items, again)

    assert again.seen == ["đổi size"]  # the doc row is reused as it is
    assert CachedEncoder(SPEC, tmp_path).encode(["đổi size"], "query").shape == (1, 4)


def test_a_cache_from_another_model_is_refused(tmp_path: Path) -> None:
    write_cache(SPEC, tmp_path, [("áo", "doc")], CountingEncoder())
    other = EncoderSpec(**{**_fields(SPEC), "revision": "1" * 40})
    with pytest.raises(EmbeddingCacheMiss, match="fingerprint"):
        CachedEncoder(other, tmp_path)
    assert (tmp_path / CACHE_MANIFEST).exists()


def _migration(number: str) -> Any:
    path = next((ROOT / "migrations" / "versions").glob(f"*_{number}_*.py"))
    spec = importlib.util.spec_from_file_location(f"migration_{number}", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_generation_1_agrees_with_its_migration() -> None:
    module = _migration("0005")
    generation = generation_1()
    assert generation.spec.fingerprint() == module.FINGERPRINT
    assert generation.spec.fingerprint_hash() == module.FINGERPRINT_HASH


def test_generation_2_agrees_with_its_migration() -> None:
    module = _migration("0007")
    generation = generation_2()
    assert generation.spec.fingerprint() == module.FINGERPRINT
    assert generation.spec.fingerprint_hash() == module.FINGERPRINT_HASH
    assert generation.vector_table == "kb_vectors_g2"


def test_generation_2_is_generation_1_embedded_one_text_per_call() -> None:
    one, two = generation_1().spec.fingerprint(), generation_2().spec.fingerprint()
    assert "max_batch" not in one  # the field postdates migration 0005
    assert two.pop("max_batch") == 1
    assert {k: v for k, v in two.items() if k != "name"} == {
        k: v for k, v in one.items() if k != "name"
    }


def test_the_encoder_never_batches_past_the_spec(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fashioncs.retrieval.encoder import OnnxEncoder

    sizes: list[int] = []
    encoder = object.__new__(OnnxEncoder)
    encoder.spec = generation_2().spec

    def fake_batch(texts: list[str]) -> Any:
        sizes.append(len(texts))
        return np.zeros((len(texts), encoder.spec.dim), dtype=np.float32)

    monkeypatch.setattr(encoder, "_encode_batch", fake_batch)

    vectors = encoder.encode(["a", "b", "c"], "doc")

    assert sizes == [1, 1, 1]
    assert vectors.shape == (3, 1024)

    sizes.clear()
    encoder.spec = generation_1().spec  # no policy: the caller's batch stands
    encoder.encode(["a", "b", "c"], "doc", batch=2)
    assert sizes == [2, 1]


@pytest.mark.parametrize("bad", [0, -1, True, 1.5])
def test_a_bad_batch_policy_is_refused(bad: object) -> None:
    with pytest.raises(ValueError, match="max_batch"):
        EncoderSpec(**{**_fields(SPEC), "max_batch": bad})


def test_a_cache_miss_names_a_digest_not_the_customer_text(tmp_path: Path) -> None:
    write_cache(SPEC, tmp_path, [("áo", "doc")], CountingEncoder())
    with pytest.raises(EmbeddingCacheMiss) as raised:
        CachedEncoder(SPEC, tmp_path).encode(["số 0100123456 của tôi"], "query")
    assert "0100123456" not in str(raised.value)
    assert "sha256:" in str(raised.value)


def test_the_retriever_refuses_a_query_past_the_cap() -> None:
    generation = generation_1()
    encoder = CachedEncoder(generation.spec, cache_dir(generation, ROOT))
    retriever = Retriever(generation, encoder, Teencode({}))
    retriever.prepare("a" * MAX_QUERY_CHARS)
    with pytest.raises(QueryTooLong):
        retriever.prepare("a" * (MAX_QUERY_CHARS + 1))


def test_english_has_its_own_mode() -> None:
    assert query_mode("Can I still return the jacket?") == "english"
    assert query_mode("tra hang duoc khong shop") == "unaccented"
    assert query_mode("ao polo size M con khong") == "unaccented"  # loanwords
    assert query_mode("trả hàng được không") == "accented"


def test_the_golden_variants_land_in_their_own_modes() -> None:
    # Guard against tuning unaccented Vietnamese and English as one mode again
    # (English kb recall once fell from 0.78 to 0.20 that way).
    from fashioncs.eval.context import load_context

    items = load_context(ROOT).golden.items
    english = [query_mode(i.variants["english"]) for i in items]
    plain = [query_mode(i.variants["no_accent"]) for i in items]
    assert english.count("english") / len(items) >= 0.95
    assert plain.count("english") / len(items) <= 0.02


def test_fusion_is_tuned_per_mode() -> None:
    from fashioncs.eval.retrieval_eval import Record, tune_fusion

    def record(i: int, mode: str, variant: str) -> Record:
        hit, miss = ("d", "EV", 1), ("d", "X", 1)
        lists = (
            RankLists((hit,), (miss,), (), ())
            if mode == "english"
            else RankLists((miss,), (hit,), (), ())
        )
        return Record(
            query_id=f"q{i}",
            group="g",
            kind="answerable",
            subtype=None,
            variant=variant,
            route="policy_faq",
            mode=mode,
            evidence=("EV",),
            lists=lists,
            signals=Signals(0.5, 0.0, 0.0),
        )

    records = [record(i, "unaccented", "no_accent") for i in range(5)]
    records += [record(10 + i, "english", "english") for i in range(5)]
    chosen, _ = tune_fusion(records)

    assert chosen["policy_faq:english"].dense > 0  # English keeps dense
    assert chosen["policy_faq:unaccented"].lexical > 0
    assert chosen["policy:english"] == chosen["policy_faq:english"]
