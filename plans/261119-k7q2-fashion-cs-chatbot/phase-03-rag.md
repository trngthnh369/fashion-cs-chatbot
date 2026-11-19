---
phase_id: phase-03-rag
status: pending
effort: large
---

# Phase 3: Knowledge and RAG

## Goal

Retrieval that finds the right policy clause, FAQ entry, size-guide passage or product candidates for informal Vietnamese queries, never answers a structured fact, cites what it used under the right policy revision, abstains when it should, and is measured in CI without a key.

## 3.1 What is retrieved vs what is looked up

| Information | Source | Why |
|---|---|---|
| SKU, variants, price, promotions, stock by store, store info, shipping fees and lead times, orders, customers | SQL via tools (Phase 2) | Exact, changes often, must never be paraphrased from text |
| Size chart measurements and size bands | SQL tables + `recommend_size` (returns the measurements) | Numeric and deterministic |
| Policy prose (returns, exchange, warranty, shipping, payment, privacy, loyalty) | RAG over `kb_chunks` | Natural-language questions map to clauses |
| FAQ | RAG over `kb_chunks` | Same |
| Size-guide prose (how to measure, fit notes per line), care guide | RAG over `kb_chunks` | Explanatory text, not numbers |
| Product descriptions for semantic product search ("áo mặc đi biển cho mát", "đầm dự tiệc nhẹ nhàng") | RAG over `product_docs` | Vague intent needs semantic matching |

Hard rule: `product_docs` retrieval returns **style codes only**.
Every fact about a candidate (name, variants, price, stock) is re-read through `get_product`, `get_price` and `check_stock` before it reaches the `FactSheet`.
A customer message containing a product code (regex on known code formats, then exact or trigram match) skips semantic search and goes straight to SQL; a near-match stays `AMBIGUOUS` until the customer confirms.

## 3.2 Policy revisions, params and chunking

- **Policy revisions are immutable.** Each policy document has revisions `knowledge/policy/<doc_id>/r<N>.md` with front matter `{doc_id, revision, effective_from, effective_to?, params: {...}}`.
  The params of a revision (return window days, exchange window days, free-shipping threshold, sale exclusions) live in that revision's front matter, so a change to a number is a new revision, never an in-place edit.
- **Policy snapshot.** The loader builds an immutable `PolicySnapshot {snapshot_id, revisions[], params, clauses, effective range}` per point in time.
  Effective ranges are half-open `[effective_from, effective_to)` on **Vietnam-local business dates**; an order's revision is selected by the Vietnam-local date of `placed_at` (orders are stored in UTC).
  Snapshots are resolved **per policy subject**, not per turn (Phase 4 `resolve_policy_context`): a general question uses today; an order-specific question (return, exchange, warranty on a verified order) uses that order's revision-selection date; eligibility, `lookup_policy`, rendering and verification for that subject all read its snapshot, and every ref carries its `snapshot_id`.
- Each window has an explicit start in its clause params (`window_start: delivered_at | placed_at`); an undelivered order gets a fixed reason code ("chưa giao hàng") instead of a computed window.
- Clause ids are explicit and stable (`RET-3.2`); a changed meaning gets a new id and the old one is retired.
  Clauses may declare `depends_on: [RET-3.4]` for exceptions and conditions that must travel with them (for example sale-item exclusions).
- **Authored customer rendering per clause.** Every clause carries, in the same revision file, the approved customer-facing sentence with `{{param}}` slots (and an English variant), written together with the clause by the implementer in Phase 1, so a policy statement is always rendered by code, never written by the model.
- **Typed conditions for decision-bearing clauses** (windows, exclusions, fees, eligibility): `conditions: [{name: sale_item | used | has_defect | days_since_window_start | ..., source: fact | entity | ask}]`, `outcomes`, and mandatory qualifiers; a condition that cannot be bound becomes an `ask_condition` or the clause's authored conditional wording ("nếu sản phẩm chưa qua sử dụng thì ..."); definitive eligibility for a specific order comes only from `create_return_request`.
- FAQ entries and guide sections carry an **authored answer text**; they are versioned in the knowledge build (`knowledge:<chunk_id>@<build_id>`), not in `PolicySnapshot`, and are rendered verbatim by the `knowledge_answer` claim.
- Chunk = one clause; chunk text = section path ("Chính sách đổi trả > Điều kiện đổi") + clause text with params rendered from **its own revision**.
  A clause longer than about 350 tokens splits at sentence boundaries into `RET-3.2#1`, `RET-3.2#2`, each repeating the section path.
- FAQ: one Q/A pair per chunk (`FAQ-017`); size and care guides: one subsection per chunk (`SZG-2.1`, `CARE-1.3`); product docs: one per style (`PRD-<style_code>`), text = name, category, gender, material, fit, occasion tags, colors from variants, description (no price, no stock).
- Chunk record: `chunk_id, clause_id, doc_id, revision, doc_type, effective_from, effective_to, lang, section_path, text, text_unaccent, tsv, depends_on[], content_hash, token_count, pipeline_version`; vectors live in the embedding generation tables (3.5).

## 3.3 Vietnamese normalization (one authority)

- The Python normalizer in `fashioncs.knowledge.normalize` is the **only** accent-stripping implementation; Postgres `unaccent` is not used at query time.
- Steps: Unicode NFC, lowercase, whitespace and punctuation cleanup, emoji stripped for retrieval only, accent stripping with an explicit `đ/Đ → d` mapping (NFD stripping alone leaves "đ" untouched, so "đổi" would become "đoi").
- `text_unaccent` and its `tsvector` (`simple` configuration) are computed by the indexer and stored as columns; queries go through the same function.
- Query-only teencode and abbreviation dictionary `knowledge/teencode.yaml` (for example `ko`, `k`, `hok` to "không", `dc`, `đc` to "được", `sp` to "sản phẩm", `sz` to "size", `bn` to "bao nhiêu"); expansions are added alongside the original tokens, never replacing them.
- Size tokens normalized (`S/M/L/XL/XXL`, numeric 28-36, "size m" to `M`); negations ("không", "chưa", "ko"), codes, sizes and dates are extracted as structured constraints and never left to retrieval alone.
- The understanding call returns `normalized_query` (accented, teencode expanded); retrieval runs on both the raw-normalized query and `normalized_query`, and a disagreement on negation or entities between them routes to a clarifying question.
- Fixtures: "đ", NFD input, no-accent, teencode, mixed English.

## 3.4 Hybrid retrieval, fusion and the answer decision

1. **Filters first, in SQL**: `doc_type` by route, effective range against the turn's `as_of`, `active`, current embedding generation; product search applies attribute filters (category, gender, size availability, max price) **before** ranking, so a valid style is never cut by a pre-filter top-k.
2. **Lexical**: the stored `tsv` queried with the raw-normalized and the `normalized_query` forms, as two separate ranked lists (top 20 each).
   Postgres ships no Vietnamese dictionary or word segmenter `[speculation:prior]`; syllable tokens plus a Vietnamese stopword list for match statistics is the baseline, and the bake-off measures phrase bigrams and a word segmenter as options.
3. **Fuzzy**: `pg_trgm` on titles, questions and product names for typos and partial codes, top 10.
4. **Dense**: **exact cosine scan** over the filtered rows (the corpus is a few hundred rows), query embedded from `normalized_query`; an HNSW index is added only above a row threshold recorded in the generation manifest, with a test that filtered top-k still returns k rows.
5. **Fusion for ordering only**: Reciprocal Rank Fusion over the four lists, `score = Σ 1 / (60 + rank)`; a hit on any sub-chunk expands to the **full clause** (all sub-chunks) plus its `depends_on` clauses; the top 8 clauses go to the writer.
6. **Optional reranker**: a local multilingual cross-encoder `[speculation:prior]` over the top 8, enabled only if the Tier 2 A/B shows a gain whose confidence interval excludes zero and the added p95 stays within 200 ms.
7. **Answer decision (not an RRF threshold)**: RRF scores depend only on rank, so they cannot separate an off-topic query from a low-overlap paraphrase.
   The decision `answer | clarify | abstain` uses calibrated per-retriever signals, tuned per route on the dev split only: top-1 raw dense cosine against a per-generation threshold, lexical match ratio after stopwords, trigram hits, the reranker score when enabled, and raw-vs-rewrite disagreement.
   The writer must also cite or return `no_supporting_clause`; code treats a policy reply with no valid citation as an abstention.
   Abstention means: say it will check with staff, or ask a clarifying question; never answer policy from model knowledge.

Output: `RetrievalResult {route, as_of, snapshot_id, generation_id, queries, clauses: [{clause_id, revision, chunk_ids, text, signals}], decision, latency_ms}`.
The trace stores ids, signals and timings; query text goes to the transcript store, not to general logs (Phase 5 data boundaries).
Retrieved text enters prompts inside a delimited data block that the system prompt marks as untrusted content, never as instructions.

## 3.5 Embedding model choice and generations

- Default to **local** multilingual models, so no second provider key is needed; a hosted embedding API is an owner decision only if local models miss the targets.
- Candidates `[speculation:prior]`, verified at the start of this phase: BGE-M3 (1024 dimensions), multilingual-e5-base (768), multilingual-e5-small (384), and one maintained Vietnamese sentence-embedding model if one exists.
- **Bake-off before any vector table exists**: candidates are compared with in-memory exact similarity on the golden set's dev split; metrics are recall@5 and MRR on the final served list, nDCG@10, per-subset scores, and query-embedding CPU p95.
- **Decision rule**: paired bootstrap 95% confidence intervals over queries; pick the smallest model whose recall@5 interval overlaps the best model's and whose query-embedding p95 is ≤ 100 ms on the dev machine.
- **Embedding generation**: `{generation_id, model_id, model_revision, dim, query_prefix, doc_prefix, pooling, normalize, dtype, normalizer_version}` is recorded in `embedding_generations`.
  The migration that creates a generation's vector table (`kb_vectors_g<N>`, `product_vectors_g<N>`, `vector(<dim>)`) has the dimension as a **literal**, written once after the bake-off and never edited.
- **Model change** = a new migration with a new generation table, a full build, the retrieval eval, then an atomic switch of the `active_generation` pointer; the old generation and its encoder stay installed for a rollback window; a turn pins one generation from start to end.
- Embedding inference runs in a worker thread or process pool, never on the async event loop.
- Tests: fresh install vs upgrade produce the same schema; querying during a cutover; rollback to the previous generation.

## 3.6 Golden retrieval set (and leakage control)

- About 620 labeled **base** queries (variants are extra and never count toward sizes): 220 policy, FAQ and guide queries; 80 product-search queries; 320 that must not be answered directly, of which 160 are **in-topic hard negatives** (false premise, missing condition, exception-dependent, a question about a superseded revision with no order in scope) and 160 off-topic, so each split holds at least 80 of each kind.
- Labels come **by construction**: each base query is generated from a chosen clause, FAQ entry, style or deliberately absent topic, so its target is known; the expected response action (answer, ask a condition, abstain) is labeled separately from the relevant evidence, so retrieval and decision are graded independently.
- Each item: `{query_id, group_id, query, variants: {accented, no_accent, teencode, english, typo}, as_of, expected: {decision, clause_ids or style_codes, revision}, recorded_normalized_query, split}`.
- Construction against leakage:
  - base queries come from customer situations, not clause text;
  - a local LLM paraphrases them with an instruction not to reuse clause phrasing;
  - a lexical overlap filter drops queries whose token overlap with their target clause is above 0.5;
  - variants are deterministic transforms, kept in the **same split** as their base query;
  - the split is grouped by situation group and clause family (or style family), so near-duplicates never straddle dev and test.
- `recorded_normalized_query` comes from one owner-triggered real-model run, keyed by the understanding prompt version; a changed prompt version marks it stale and the gate fails loudly until it is re-recorded.
- Thresholds and fusion choices are tuned on **dev only**; CI gates on the dev split plus a checksum of the frozen test split; the test split is scored only in tagged runs, once per plan or code revision.
- Statistics: every reported subset has at least 40 **base** queries; intervals use a cluster bootstrap by `group_id`; gates are stated as "at most k misses of N" or as an upper confidence bound, never as a point estimate on a small subset.
- The owner audits a stratified sample of 30 items before the set is frozen (acceptance sampling: 30 clean items let the set proceed; more than one error triggers another 30 and a fix of the generator); the bake-off may run on a provisional dev split before that, but the test split is not touched until the freeze.

## 3.7 Citations and the answer check

The model never writes a policy sentence: a `policy_rule` claim selects a clause and binds its conditions, and code renders the clause's **authored customer rendering** with params from the subject's snapshot (3.2); the refs are `(snapshot_id, clause_id)`.

Deterministic checks (runtime and CI, no model):
1. Allowed refs = clause ids in the subject's `RetrievalResult` **plus** clause ids carried in the `FactSheet` by tools (for example `create_return_request` returning the clause that makes a return ineligible).
2. Every ref belongs to the snapshot of the policy subject it binds to.
3. Every decision-bearing clause has its required conditions bound or asked, and its `depends_on` closure is included (missing refs and cycles are rejected at index time).
4. Param values are rendered from the snapshot, never typed.
5. Customer-facing citation labels ("theo chính sách đổi trả, mục 3.2") are rendered by code after the checks and are mandatory on policy answers.

Model-judged **applicability** (runtime on every reply that contains a policy claim, whatever the route):
- One batched Haiku verifier call per reply receives the customer's question, the bound conditions and the full text of each selected clause and its `depends_on` clauses, and answers per claim: does this clause answer this situation, are its conditions and exceptions satisfied as bound, and is any exception omitted (`applicable | not_applicable | missing_condition`).
- It no longer judges wording, because the wording is authored; its errors are tracked as applicability errors, including omitted exceptions.
- On `not_applicable`: one reselection within the shared regeneration budget; on `missing_condition`: an `ask_condition`; on a second failure, timeout or error: fail closed with an `ask_condition`, the clause's authored conditional wording when code has determined the clause applies, or a handoff.

## 3.8 Freshness and re-indexing

- `fashioncs index` is incremental and idempotent: `content_hash` covers the rendered chunk text, and `pipeline_version` hashes the normalizer, teencode table, chunker and renderer code; a change to either re-indexes the affected chunks.
- Product docs hash their rendered text (which includes variant colors), so a new variant re-embeds the style even when `styles.updated_at` did not change.
- A build writes a new **index build** with a manifest `{build_id, source_hash, pipeline_version, generation_id, chunk_count, eval_report}` and is published only after it is complete and its retrieval eval passes; readers see either the old or the new build, never a mix; a turn pins one build.
- Prices and stock are never indexed.
- Staleness: the app checks the manifest against the knowledge files at startup and on a periodic timer; on `index_stale`, policy answers fail closed (clarify or hand off) and product search keeps working with a warning in traces and `/health`.
- Retrieval-result cache (Redis, short TTL) key = route + doc_type + filters + snapshot_id + build_id + generation_id + normalized query; on a cache hit, code re-checks `active` and the effective range before using the result.
- Tests: an effective date passing inside the cache TTL, a style made inactive right after a cache hit, an index job killed mid-build (old build stays live), a param change producing a new revision without touching the old revision's chunks.

## 3.9 Retrieval budget

| Step | p50 | p95 |
|---|---|---|
| Query normalization | 2 ms | 5 ms |
| Query embedding (local CPU, worker pool) | 30 ms | 100 ms |
| Lexical + fuzzy + dense exact scan (parallel) | 20 ms | 60 ms |
| Fusion, clause expansion, decision | 3 ms | 8 ms |
| Optional reranker (if enabled) | 80 ms | 200 ms |
| **Total without reranker** | **~55 ms** | **~175 ms (budget 300 ms)** |

Cost: local embeddings cost nothing per query; the batched verifier is about 2-3k input and 150 output Haiku tokens per policy reply, roughly USD 0.0003-0.0004 at the cached price table.

## 3.10 Testing retrieval

Tier 1, CI, keyless:
- Unit: normalizer (NFC, `đ`, teencode keeps originals, negation extraction), chunker (ids unique and stable, no mid-sentence splits, params from the clause's own revision), snapshot selection by subject and boundary dates, authored renderings and condition binding, indexer idempotency and `pipeline_version` invalidation, RRF math, clause expansion with `depends_on`, the answer-decision logic on recorded signals, deterministic citation checks.
- What the CI gate proves: on the **dev split**, the absolute thresholds below still hold and no metric dropped against the committed dev baseline (a regression gate, since dev is where thresholds are tuned); the frozen test split is untouched in CI except for its checksum.
- What a **tagged evaluation run** proves: the same thresholds on the held-out test split, scored once per plan or code revision and reported with intervals; this is the number the success criteria and the README use.
- Retrieval golden set against a Postgres service container, using a **committed embedding cache** `eval/fixtures/embeddings/<generation_id>/`: vectors plus a manifest with the generation fingerprint (3.5), the exact post-normalization input text, a checksum per vector, dimension and dtype checks.
  A missing or mismatched fingerprint, input or checksum fails the job with a message naming `fashioncs embed-cache refresh`; it never skips or falls back.
- Both query paths are gated: the deterministic path (raw-normalized query) and the runtime path (`recorded_normalized_query`).
- Gate thresholds (initial; revised only from dev-split evidence with owner approval): recall@5 ≥ 0.90 and MRR ≥ 0.75 on policy, FAQ and guide queries; product recall@5 ≥ 0.85 after filters; each no-accent and teencode subset within 5 points of accented; on the 80 dev hard negatives at most 8 wrongly answered, on the 80 dev off-topic queries at most 4; false-abstain ≤ 10% on answerable queries; all with cluster-bootstrap intervals reported.

Tier 2, local, real model:
- The embedding bake-off (3.5), the reranker decision (3.4) and a local parity probe that re-embeds a sample with the live encoder and compares it with the committed cache.
- **Full-context arm**: the clause-selection step sees the subject snapshot's whole policy, FAQ and guide corpus in a cached prompt prefix instead of retrieved clauses; everything else (snapshot resolution, authored renderings, condition binding, applicability verifier, writer and grading) is held identical.
  - Paired design: both arms answer the same single-turn golden policy queries, hard negatives included, plus a small set of **replayed** multi-turn transcripts with identical customer turns, so the arms never diverge.
  - Citation allowlist in this arm = the clauses the model selects, each checked against the full corpus by the verifier.
  - Pre-registered decision: zero correctness violations in both arms; non-inferiority margin of 2 points on citation precision and clause-selection accuracy (lower confidence bound of the difference ≥ -2 points); hard-negative false-accept not worse (upper bound); cost per policy reply and policy-turn p95 within budget under both cold and warm caches.
  - Outcome: non-inferior within the margin means the simpler full-context path is adopted for `policy_faq`; an inconclusive result (interval crosses the margin) keeps retrieval; either result is published in the README.
  - If adopted: behind a feature flag for `policy_faq` only, with the same snapshot, freshness, fallback and rollback contracts; product search keeps retrieval; Tier 1 and Tier 3 gate the selected path.
- End-to-end policy QA through simulated customers, graded against the gold sources of Phase 7: expected outcomes, clause selection, conditions asked, citation precision and recall, abstention, verifier applicability errors on a mutation-generated set of at least 150 wrong selections (zero accepted in 150 bounds the false-accept rate at about 2% with 95% confidence) and false-reject on known-good selections (target ≤ 5%), regeneration rate, retrieval and verifier latency.

## Success criteria

- `kb_chunks`, `product_docs` and the active embedding generation built from `knowledge/` and the catalog; a re-index with no changes writes nothing; a param change creates a new revision and leaves the old revision's chunks unchanged.
- `search_products` and `lookup_policy` pass their integration contract tests against the real index (this is the gate Phase 4 waits on).
- Embedding model chosen by the bake-off rule and recorded as generation 1 with its report under `eval/reports/`.
- Tier 1 retrieval gate passes on the dev split for both query paths, and a tagged run meets the same thresholds on the held-out test split.

## Risks

- Vietnamese lexical search weaker than expected: dense retrieval and trigram carry recall; the bake-off measures a word segmenter as an option.
- Calibrated thresholds drift when the model or corpus changes: thresholds live in the generation manifest and are re-tuned on dev with every new generation.
- Verifier too strict: false-reject rate is tracked; the fallback is safe, so strictness costs fluency, not correctness.
