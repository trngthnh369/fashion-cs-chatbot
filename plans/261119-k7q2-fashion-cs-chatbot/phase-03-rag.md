---
phase_id: phase-03-rag
status: in_progress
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
- **Retired 2026-11-22 (coordinator decision on s43).** Replies are rendered by code from typed segments and no model writes customer-facing text, so the paid Haiku verifier call is retired. The risk it covered remains: a wrong clause selection (wrong revision, dropped `depends_on`, inverted condition, another product class) is rendered faithfully by code. It is handled by a deterministic applicability check over the clause metadata and the conversation's typed subject, at the point the engine picks clauses (`phase-07-eval.md` slice 7.3), measured offline against the same thresholds (false-accept 0 of at least 150 mutations, false-reject 5% or less).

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
- Gate thresholds (initial; revised only from dev-split evidence with owner approval): recall@5 ≥ 0.90 and MRR ≥ 0.75 on policy, FAQ and guide queries; product recall@5 ≥ 0.85 after filters; each no-accent and teencode subset within 5 points of accented (since 2026-11-22 these two subsets are gated end to end, after the understanding step; see "End-to-end unaccented gate (applied 2026-11-22)"); on the 80 dev hard negatives at most 8 wrongly answered, on the 80 dev off-topic queries at most 4; false-abstain ≤ 10% on answerable queries; all with cluster-bootstrap intervals reported.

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

## Implementation record (2026-11-21, uncommitted, awaiting owner approval)

Deviations with their reasons: `.claude/artifacts/phase3-rag/implementation-notes.md`.

- **Index**: `kb_chunks` (one table for policy, FAQ, guide and product docs, `doc_type` column), content-addressed builds (`index_builds`, `index_build_members`), atomic publish through the `index_pointer` singleton, `kb_vectors_g1` keyed by text hash; migrations `0004` and `0005`.
  A re-index with no change writes nothing; a param change adds `@r2` chunks and embeds only the changed text; a build killed before its commit leaves the old build live; a pinned read keeps its build across a cutover (integration tests).
  `plan_build` refuses knowledge with a missing or cyclic `depends_on` (shared with `fashioncs validate`).
- **Normalizer**: `knowledge/normalize.py` is the only accent-stripping code (`domain/text.py` removed); teencode in `knowledge/teencode.yaml`; syllable bigrams feed the lexical index.
- **Retrieval**: one SQL round trip (lexical `ts_rank_cd`, trigram, exact cosine against accented and unaccented doc vectors), weighted RRF per route and query mode, decision from calibrated signals plus a vocabulary-coverage signal, clause expansion with the `depends_on` closure.
  Both port contract suites pass against the real index (the gate Phase 4 waits on).
- **Embedding model**: bake-off report `eval/reports/bakeoff-2026-11-21.md`; bge-m3 int8 won recall (0.876 accented) but its p95 was 109 ms against the 100 ms budget, so the rule chose no model; generation 1 = bge-m3 int8 is provisional until the owner decides.
- **Golden set**: 665 items after the leakage filter (dev 336, test 329), five variants each; authored by agents (`eval/golden/AUTHORING.md`); the owner's 30-item audit and the freeze are still open, so the test split has not been scored.

### Dev gate (deterministic path): FAILS

**The dev retrieval gate fails** (accented kb recall@5 0.891 and MRR 0.719 against 0.90 and 0.75; unaccented 0.49 and 0.34), and **the dev index was published with `--skip-gate`** because the gated `fashioncs index` refuses it.
Phase 3 was committed in this state on the coordinator's decision (2026-11-21); Phase 3.x below must make the gate pass on both accented and unaccented variants before Phase 4 starts.

`uv run fashioncs eval retrieval --split dev`, report `eval/reports/retrieval-g1-dev.json`, after the review fixes and a re-tune that holds every variant to the error budgets:

| Variant | kb recall@5 | kb MRR | product recall@5 | hard-negative wrong | off-topic wrong | false abstain |
|---|---|---|---|---|---|---|
| accented | 0.891 | 0.719 | 0.933 | 0.035 | 0.000 | 0.005 |
| no_accent | 0.491 | 0.342 | 0.823 | 0.093 | 0.000 | 0.005 |
| teencode | 0.861 | 0.707 | 0.929 | 0.000 | 0.000 | 0.005 |
| typo | 0.891 | 0.701 | 0.906 | 0.023 | 0.000 | 0.009 |
| english (not gated) | 0.752 | 0.497 | 0.825 | 0.000 | 0.000 | 0.324 |

Gate: recall@5 ≥ 0.90 and MRR ≥ 0.75 per variant, product recall@5 ≥ 0.85, variant gap ≤ 5 points, error budgets per variant.
Every error budget now holds in every variant; the 10 failures left are ranking quality only (kb recall@5 and MRR in all four variants, no-accent product recall and the no-accent gap).
The price of the per-variant budgets is a lower answer rate on dev: policy and FAQ answer 15% of answerable queries directly (most get clarify), products 51%.
Before the re-tune only no-accent broke the hard-negative budget (0.198, accented 0.093); thresholds are per route, not per variant, so accented queries now pay for the unaccented ones.
The runtime path (`recorded_normalized_query` from the Phase 4 understanding call, which restores accents) is wired (the dense query embeds it and the decision signals judge it) but not measured, because recording it needs API spend.
Tuning stopped there to avoid overfitting dev; thresholds were not lowered; no dev baseline is written until a pass.
Raw English without a strong dense match abstains (false-abstain 0.32): clarify needs at least one content word shared with the corpus.

## Review (one pass: code, Python, security reviewers)

0 CRITICAL.
HIGH, owner decisions (in the done record): the failing dev gate, and generation 1 = bge-m3 against a bake-off rule that chose no model (the migration docstring now says provisional).
Fixed:
- HIGH a reverted knowledge state hashed to a retired build that the gated path could never publish again (reset to `building`, integration test for gate pass and fail).
- HIGH the baseline check read `product_off_topic_wrong` as higher-is-better (direction from the metric name, unit tests).
- MEDIUM tuning pooled the variants while the gate holds each one (tune on the worst variant, unit test; thresholds re-tuned).
- MEDIUM gate comparisons on rounded means and strict floats (exact means, `EPS`; reports round).
- MEDIUM `eval tune` cleared `frozen` and wrote files when a route was infeasible (frozen preserved and re-checked, refuses infeasible, atomic writes); the golden checksum now covers every item field.
- MEDIUM retriever errors escaped the adapters as `INTERNAL` (now `UNAVAILABLE`, `QueryTooLong` is `INVALID_INPUT`); the product port held a pooled connection during the query embedding.
- MEDIUM the normalized query was not embedded (the runtime path now embeds it and its signals judge it, tests).
- MEDIUM size extraction read "có 30", "áo cơm" and "sizes" as sizes (negative tests).
- MEDIUM no concurrency cap on the encoder (thread semaphore of 2) and no length cap inside the retriever (300 characters); `model_dir` needed the network for a cached model and passed the disk budget on unknown sizes; a cache miss message carried customer text (digest now).
- MEDIUM inserts could pass the asyncpg parameter cap (batches of 500); `exact_scan_max_rows` is enforced (`IndexTooLarge`); a missing tuned value now fails at startup (`require_tuned`) instead of falling back to defaults; CLI prints domain errors without a traceback and no longer reports a missing file as a database error.
- MEDIUM test gaps: gate, regressions, tune, checksum, transitive `depends_on` closure, a build killed inside its transaction.
  Still without a test: `check_splits` and the test-split freeze refusal, and the negation-disagreement clarify of the runtime path.

Not changed, with reasons:
- Gates compare point rates, as plan 3.10 states them ("at most 8 of 80"); intervals are reported beside them. "Wrongly answered" for a hard negative means answered without its evidence in the top 5, or answered when nothing covers it, as the docstring says.
- The tuned file stays under the package (`retrieval/thresholds/g1.json`): the app runs from the repository, not from a wheel; revisit with Phase 8 packaging.
- The cache encoder on the serving path (security M3): no serving wiring exists yet; Phase 4 must construct the live encoder and assert it at startup.

### LOW findings recorded, not fixed (owner policy)

- Vector integrity checksums sit beside the vectors (catch corruption, not tampering); cache writes are not atomic; no sha256 pin of the ONNX file; a row index past the array end raises `IndexError`.
- `--skip-gate` publishes ungated (marked by `eval_report=None`; superseded 2026-11-22: the skip is dev or test only and keeps a `gate: skipped` report, see below); two concurrent `index` runs can race on the pointer or the build row; no composite FK from the pointer to its build's generation.
- No NaN guard on vectors; float16 cache rows are not exactly unit length; `vector_literal` keeps 7 significant digits.
- A renamed style can be returned under its old name while the catalog index is stale (only a warning).
- `pipeline_version` hashes raw source bytes, so a comment edit re-embeds everything; old chunk and vector rows are never pruned.
- Duplication: `route_of`, `content_tokens` and `Kind` exist twice; `build_index` and `retrieve` run past 50 lines.
- Phase 4 ergonomics: a standalone `knowledge_hash()` for `IndexedPolicyLookup`; pinning is per adapter instance.
- `fold` uses NFC not NFKC (ligatures and fullwidth text drop); `has_accents("café")` is true; the tokenizer pad id is the default 0.
- `p95([])` is 0.0 in the bake-off; the bake-off report stem uses the UTC date; synchronous model load in the CLI's async code; a positional `INSERT` in a test; the integration suite is not safe under pytest-xdist.

### Open items

- Coordinator decision (2026-11-21): commit now; Phase 3.x before Phase 4 (diagnose the unaccented loss, an accent-folded lexical channel, then a local reranker bake-off); generation 1 = bge-m3 with a p95 attempt or a dated waiver; 30-item audit by an independent agent, then freeze. Paid API work (runtime path, Tier 2) waits for the owner.
- Deferred to Phase 4: the 3.7 runtime citation checks (allowed refs, snapshot membership, condition binding, code-rendered labels) and the applicability verifier; the Redis retrieval-result cache (3.8); startup and periodic staleness checks in the app; the live encoder and `require_tuned()` at startup.
- Deferred to Tier 2 (local, API spend): reranker evaluation, full-context arm, parity probe of the live encoder against the cache.

## Phase 3.x: make the gate pass on accented and unaccented queries (blocked, see below)

Outcome (2026-11-22): the reranker bake-off and the end-to-end gate re-spec at the end of this section supersede the "Blocked" and "on hold" notes below.

Coordinator decision (2026-11-21): Phase 4 does not start until the dev gate passes on both accented and unaccented variants; unaccented text is how many fanpage customers type, so it is the top problem.
Superseded on 2026-11-22 by "End-to-end unaccented gate (applied 2026-11-22)" below: Phase 4 may start, and is not done until that gate passes.
No paid API work until the owner provides keys.

### Diagnosis: which channel loses unaccented queries

Dev split, answerable kb items (n = 115), each channel ranked on its own, recall@5 / MRR:

| Channel | accented | unaccented |
|---|---|---|
| dense (bge-m3, max of accented and unaccented doc vectors) | 0.891 / 0.724 | 0.317 / 0.194 |
| lexical (`ts_rank_cd`, folded syllables and bigrams) | 0.587 / 0.411 | 0.587 / 0.411 |
| fuzzy (trigram on titles) | 0.104 / 0.090 | 0.104 / 0.090 |
| fused (tuned weights) | 0.891 / 0.719 | 0.491 / 0.342 |

- The accent-folded lexical channel the coordinator asked for already exists: index and query are both folded by `normalize.fold` (NFD, combining marks removed, `đ` mapped), so it scores the same on both variants.
  Its ranking is the weak part; a BM25 prototype over the same folded terms reached 0.61 to 0.66 recall@5 over four parameter settings (best 0.657, k1 1.5, b 0.9), not enough on its own.
- The golden set's leakage filter keeps every query at most 50% lexically overlapping its target, so lexical matching has a low ceiling by design; finding the clause needs meaning, which dense supplies only for accented text.
- Fused unaccented (0.491) is below lexical alone (0.587): the fusion grid had no dense weight below 1, so it could not express lexical-dominant fusion; the grid now spans 0 to 4 on both.
- Candidate-pool ceiling (evidence anywhere in dense top 20 or lexical top 20): accented 1.000, unaccented 0.913. A reranker over that pool cannot reach 0.90 recall@5 on unaccented queries; a reranker must score the whole live kb corpus (small enough) instead.

### Generation 1 latency: dated waiver (2026-11-21)

Generation 1 = bge-m3 int8 (coordinator decision 2026-11-21). The bake-off rule's query-embedding budget is p95 ≤ 100 ms; bge-m3 missed it in every measurement:

| Run (one query at a time) | Threads | Spinning | n | p50 ms | p95 ms |
|---|---|---|---|---|---|
| bake-off, accented, 3 warm-up | 2 | on | 100 | 64.9 | 109.3 |
| sweep, accented + no-accent, 20 warm-up, 3 passes | 1 / 2 / 4 / 8 | on | 2016 each | 66.8 / 58.4 / 76.7 / 105.8 | 158.8 / 140.9 / 239.4 / 483.5 |
| same protocol | 2 / 4 | off | 2016 each | 45.5 / 59.8 | 102.3 / 115.9 |
| bake-off protocol, separate processes, A B A B | 2 | on, off, on, off | 100 each | 105.2 / 66.0 / 62.2 / 97.1 | 232.4 / 118.8 / 141.6 / 222.9 |

The host was not idle: other agent panes, the terminal and Docker held 50 to 75% CPU, and free RAM was about 50 MB (paging), so runs of the same setting differ by up to 1.9 times; an interleaved four-arm run was stopped because it paged and its output was discarded.
Conclusions: 2 intra-op threads beat 4 and 8 in every run (the live encoder now uses 2); disabling intra-op spinning is not proven by the alternating runs and stays off the code path; no setting met 100 ms.
**Waiver**: generation 1 is accepted with a measured query-embedding p95 of 102 to 141 ms (best runs) on this contended laptop, against the 100 ms budget. The overall retrieval budget of 3.9 (p95 ~175 ms, ceiling 300 ms) still holds. Re-measure on an idle host before Phase 8; `max_length` and the other fingerprint fields stay unchanged (migration 0005 is immutable).

### Golden set audit and freeze (2026-11-21)

Independent agents only; every change came from an agent proposal, applied mechanically (high and medium confidence; low ones and pb-115's split-moving rewrite left for the owner). Reports and applied/skipped lists: `.claude/artifacts/phase3x/` (`audit-report*.json`, `sweep*-applied.json`, `census-applied.json`).

| Round | Sample (seeded, stratified) | Errors | Of which change a metric | Then |
|---|---|---|---|---|
| 1 | 30 | 5 | 3 | sweep of the whole source for the patterns found (68 changes) |
| 2 | 30 new | 4 | 2 | second sweep (74 changes) |
| 3 | 30 new | 3 | 2 | brief extended, item-by-item census of all three files by three agents (47 changes) |
| 4, acceptance (stop rule fixed beforehand: more than one error means no freeze) | 30 new | 1 (pa-054) | 1 | fixed with its twin pa-154; **frozen** |

- Schema: `alternatives` (other minimal evidence sets that alone support the same action; scoring takes the best set); `AUTHORING.md` gained a Disambiguation section, the two-branch rule, the off-topic subtype rules and the list-price rule.
- Knowledge fix: FAQ-020 contradicted PRV-1.1 on data sharing; FAQ-020 now agrees.
- Split stability: a label change used to reshuffle the greedy split (the second sweep moved 208 items between dev and test); `eval/golden/split-assignment.json` now pins each group's split from 0376f47, so 0 items moved. Only items that returned to the set (pb-115, pa-049, pa-118) were placed.
- Frozen set: 668 items (dev 338, test 330, 37 dropped by the overlap filter); `splits.json` `frozen: true`. The test split stays unscored until the configuration is final.
- 169 items changed since 0376f47, 143 of them in a field retrieval metrics read: listed at the end of this file for the owner to spot-check.

### Dev results after the audit

| Row (dev, kb recall@5 / MRR) | accented | no_accent | teencode | typo | english (not gated) |
|---|---|---|---|---|---|
| 1. committed labels, committed tuning (0376f47) | 0.891 / 0.719 | 0.491 / 0.342 | 0.861 / 0.707 | 0.891 / 0.701 | 0.752 / 0.497 |
| 2. frozen labels, committed tuning | **0.911 / 0.755** | 0.504 / 0.347 | 0.890 / 0.739 | 0.919 / 0.742 | 0.784 / 0.517 |
| 3. frozen labels, re-tuned on the wide fusion grid (not adopted) | 0.911 / 0.755 | 0.597 / 0.422 | 0.890 / 0.739 | 0.919 / 0.742 | **0.195** / 0.125 |

- The accented pass in row 2 comes from relabelling (accepted alternatives and product filters), not from a retrieval change; it is listed so it cannot hide in the result. Product recall@5 rose to 0.978 for the same reason (filters now applied). Every error budget holds in every variant.
- Row 3: the wide grid picks lexical-only fusion for unaccented queries (+9 points), but English queries carry no accents either and fall into the same mode, so English kb recall drops from 0.78 to 0.20. Not adopted: `g1.json` stays as committed; `.claude/artifacts/phase3x/g1-row3-not-adopted.json` keeps it.
  A query-language signal that sends English to the accented (dense) mode would recover English without touching the unaccented gain [speculation:derived]; it is a design decision, not done.
- Remaining gate failures (row 2): no_accent recall and MRR and the gap; teencode recall 0.890 and MRR 0.739; typo MRR 0.742.

### Blocked: unaccented queries need a model that reads unaccented Vietnamese

- On unaccented queries the deterministic path tops out near 0.59 to 0.66 recall@5 for lexical (shipped 0.587, BM25 prototype 0.657, lexical-only fusion 0.597) and 0.32 for dense; the gate needs 0.90 and a gap of at most 5 points to accented. No fusion or threshold change reaches it.
- The planned next lever is a local cross-encoder reranker over the whole live kb corpus (the dense + lexical top-20 pool holds the evidence for only 0.913 of unaccented queries). Licence-checked candidates (metadata only, nothing downloaded): mmarco-mMiniLMv2-L12 qint8 119 MB (Apache-2.0), gte-multilingual-reranker-base int8 341 MB (Apache-2.0), bge-reranker-v2-m3 int8 571 MB (Apache-2.0); jina-reranker-v2 excluded (CC BY-NC).
- Disk: C: (Hugging Face cache) has 2.0 GB free and the download guard keeps 2.5 GB free after any download, so no candidate can be fetched; D: has 1.1 GB. The three bake-off models not chosen (e5-small, e5-base, MiniLM) hold 566 MB in the cache; deleting them needs the owner.
- Accent restoration by guessing was ruled out by the coordinator; the owner-approved path that restores accents is the Phase 4 understanding call (paid API, waiting for keys).
- Open owner decision: `max_price` compares the list price; under the promotion price on `as_of`, 1 of 8 price-filtered items changes (pc-082 gains OT007, discounted below 800k).

### Language mode and paid-price filter (2026-11-21, after commit de4d833)

- **English mode**: an unaccented query whose words are at least 34% non-Vietnamese syllables (folded syllable shape: onset, one to three vowels, final; loanwords such as "size", "sale", "polo", words of two letters or fewer and teencode keys ignored) is `english`, with its own fusion weights. Dev and test: 98.8% of English variants and 0.3% of no-accent variants land in it. Tuning groups rows by mode, so the unaccented weights can never take English along again; a unit test on the golden variants guards it.
- **Paid price**: `max_price` compares the price the customer pays (promotions applied; loyalty-tier discounts are personal and stay with `get_price`, so the filter means the same for every caller) through the shared `domain.promotions.lowest_price`, in SQL search, the fake, the eval filter and the contract test. pc-082 gained OT007 (989k list, 791k paid on 2026-11-20); the frozen test checksum was re-recorded with that note. Showing the list price beside the paid one is a reply rule for Phase 4 (`get_price` returns both).

Dev after both changes, re-tuned (row 4; kb recall@5 / MRR):

| accented | no_accent | teencode | typo | english (not gated) |
|---|---|---|---|---|
| 0.911 / 0.755 | 0.598 / 0.424 | 0.890 / 0.739 | 0.920 / 0.743 | 0.903 / 0.802 |

Gate failures left: no_accent recall, MRR and gap; teencode recall 0.890 and MRR 0.739; typo MRR 0.743. Every error budget holds; English false-abstain stays 0.35 (the zero-coverage rule, not gated).

### Reranker bake-off (2026-11-21 to 2026-11-22): no candidate passes

Summary: `eval/reports/rerank-bakeoff-2026-11-22-summary.md`; per-model reports `eval/reports/rerank-bakeoff-2026-11-21-<model>.md`.
Disk was freed by the owner before the run; the three candidates were downloaded one at a time, smallest first, with the 2.5 GB floor guard on (C: 20.6 GB free at the end).
- Pass rule (fixed before scoring): one ordering brings no_accent to recall@5 ≥ 0.90, MRR ≥ 0.75 and a gap ≤ 5 points, leaves no other variant worse than the baseline by more than 0.005, keeps every error budget, and adds at most 200 ms p95.
- Scores are taken one pair per run: the int8 exports quantize activations over the whole batch, so a pair's logit moves with its batch-mates (mMiniLM: up to 1.65 logits, the top-5 set differs for 69 of 120 queries between batch 1 and batch 32).
- Early stop (coordinator, 2026-11-21): no_accent is scored first; a best no_accent recall@5 under 0.80 ends the run there, the other variants not scored (budget).

No_accent kb recall@5 / MRR, baseline 0.597 / 0.424:

| Model | top8 | best whole-corpus arm | other variants | top8 p95, worst variant |
|---|---|---|---|---|
| mmarco-mMiniLMv2-L12 qint8 (119 MB) | 0.576 / 0.380 | 0.373 / 0.229 | scored; top8 below the baseline on all | 537 ms |
| gte-multilingual-reranker-base int8 (341 MB) | 0.538 / 0.319 | 0.347 / 0.217 | not scored (early stop) | 8530 ms |
| bge-reranker-v2-m3 int8 (571 MB) | 0.657 / 0.417 | 0.428 / 0.272 | not scored (early stop) | 25574 ms |

- Every candidate fails the quality half of the rule; bge top8 is the only arm above the baseline recall, with a lower MRR, 24 points short of the gate.
- Latency was measured on the 8 GB host under memory pressure (0.07-0.36 GB free, paging), so it is an upper bound; scoring one query against the whole corpus takes seconds there (mMiniLM p95 2.7 to 3.6 s, gte mean 6.1 s, bge mean 24 s), which rules out the corpus arms against the 200 ms budget whatever their quality, so only top8 was a live option (coordinator note).
- The reranker stays in the code behind `FASHIONCS_RERANKER` (`config.py`), unset by default and read only by `reranker.configured_reranker` for the serving assembly (not built yet): a `Retriever` given one re-orders the fused top 8 on `policy_faq` with `search.rerank_top`, as the `top8` arm did, and the answer decision is unchanged. The Tier 1 gate scores `candidates` plus fusion and never applies it.

### End-to-end unaccented gate (applied 2026-11-22)

Proposed by the coordinator on 2026-11-21, to apply if the reranker bake-off still left unaccented queries well short; applied on 2026-11-22 after all three candidates failed (above).
- Reason: accent restoration belongs to the Phase 4 understanding step by design (plan 3.3: `recorded_normalized_query`), and guessing accents in retrieval is ruled out; the deterministic path cannot read unaccented Vietnamese well enough (lexical 0.59 to 0.66, dense 0.32, best reranker 0.657).
- Change: the unaccented (and teencode) gate is measured end to end, after the understanding step, with the SAME thresholds (recall@5 ≥ 0.90, MRR ≥ 0.75, gap ≤ 5 points); the deterministic number stays in every report as the reported floor: dev no_accent kb recall@5 0.597 (0.5975 unrounded; row 4 above rounds it to 0.598), MRR 0.424.
- Consequence: Phase 4 may start; Phase 4 is not done until the end-to-end unaccented gate passes, which needs the owner's API keys.
- Teencode joins the end-to-end gate on the coordinator's decision (2026-11-22): reading teencode is also the understanding step's job.

### The re-spec in code (2026-11-22)

- Deterministic path: `retrieval_eval.deterministic_gate` splits `gate()` into blocking failures and floor cells (`FLOOR_VARIANTS` no_accent and teencode x `FLOOR_METRICS` kb_recall5, kb_mrr, kb_ndcg10, variant_gap, including their baseline regressions). Floor cells are logged (`retrieval_floor`), written to the report's `floor` list and printed by `fashioncs eval retrieval`; they never block `index` or the baseline write. Their error budgets and product recall still block.
- `gate()` itself is unchanged and strict: the end-to-end gate and the bake-off pass rule read it in full.
- End-to-end gate: `fashioncs eval e2e [--split dev] --yes` (`eval/e2e.py`, live local encoder, checked before any paid call) sends every distinct golden query (all five variants) through `engine.understanding.understand`, embeds the accepted restoration and takes the query mode from it, as `Retriever.retrieve` does, then applies `gate()` in full. Exit 0 passed, 1 failed, 2 not run: no key, no `--yes` (it prints the number of paid calls first), an unknown or empty split, or an understanding call that still falls back after one retry (no new call starts after that). The skipped negation downgrade of `retrieve()` can only overstate the wrongly-answered rates. The report `eval/reports/retrieval-e2e-g1-<split>.json` saves the accepted restorations for inspection (no replay is built, so a re-run pays again). Not run yet: no key, no paid API in this slice.
- Dev after the split (deterministic, cache encoder): the only blocking failure is typo kb MRR 0.742; floor cells no_accent recall, MRR and gap, teencode recall and MRR.
- **Teencode end to end (resolved 2026-11-22, coordinator)**: 337 of 338 dev teencode variants keep their accents, so an accent-only understanding step could not move them. The understanding step now owns both normalizations: `UnderstandingOutput.normalized_query` is the retrieval query with diacritics added and teencode written out, and code accepts a word only as typed, with diacritics added, or, for an unaccented key of `knowledge/teencode.yaml`, as exactly that key's expansion (`knowledge.restore.normalize_query`; the ports check the same rule with `is_normalization`). Anything else falls back to the typed word or rejects the proposal, so product names, sizes, numbers, codes and order ids keep their typed form; code never expands an abbreviation on its own ("hong" can be "không" or "hông": the model chooses, the table bounds it). The customer's own text stays in `Understanding.text` for the transcript. Every dev teencode variant accepts its accented original as its normalization (unit test over the golden set). Guards from the adversarial review: unaccented text must gain at least one real diacritic (an English message the mode check calls unaccented, "do you ship to me", is not rewritten through the loanword key "ship"); "k" after a number stays a unit ("500 k"); messages over 150 words are left as typed; digit-bearing words may only gain diacritics ("3ngay" -> "3ngày"). "hem" and "khum" were added to `normalize.NEGATIONS` on 2026-11-22, so every teencode negation negates on both forms (unit test).
- **Oracle ceiling (dev, no model call)**: with a perfect understanding step (no_accent and teencode normalized to the golden accented query, which the committed cache holds), no_accent and teencode score exactly the accented 0.911 / 0.755 (accented fusion is dense only) and the strict gate fails only on typo kb MRR 0.742. The accented MRR clears the gate by 0.005, so a real model's restorations have almost no slack.

### Typo kb MRR 0.742 (dev, 2026-11-22): cause found, not fixed

- The golden typo variant swaps two adjacent letters in one word of the accented query ("nihêu", "shpo", "rfeund", "hsip", "ađng", "hnất"); 11 of 118 answerable kb items rank their evidence lower than the accented form (pa-004 1.0 -> 0.2, pa-035 1.0 -> 0.25).
- Typo queries are in the accented query mode, whose tuned fusion is dense only (`policy_faq:accented` dense 0.25, lexical 0, fuzzy 0, `thresholds/g1.json`), so the loss is the misspelled word moving the query embedding; a lexical repair cannot change the order.
- Tried and reverted: an OR-term repair of one-slip words (transposition, one letter more or less) against the published build's vocabulary. Typo MRR stayed 0.7425, no_accent MRR fell 0.424 -> 0.4195, and the 413-word index vocabulary "repaired" correct words in 99 of 338 accented queries (xong -> ong, coi -> choi, quen -> quyen).
- What a fix would need (not clear enough to do now): a repair against a real Vietnamese syllable lexicon applied to the embedded text, which changes `embedding_input`, so the committed embedding cache needs `fashioncs embed-cache refresh` with the local live model; or re-tuning the accented fusion with a lexical channel that tolerates typos. Only adjacent-swap typos are in the golden set; other typo classes are unmeasured.
- Typo kb MRR stays a real, blocking gate failure: the gated `fashioncs index` refuses to publish until it holds. Since the dense hub penalty (2026-11-22, below) dev typo kb MRR is 0.754 and the dev gate passes; on the test split it is 0.742.
- The end-to-end gate applies `gate()` in full, and typo queries are accented with no teencode, so the understanding step leaves them as typed: `fashioncs eval e2e` cannot pass while typo kb MRR is 0.742, whatever the keys or teencode. Whether the end-to-end gate should hold every cell or only the re-specified ones is an open coordinator question; the code holds every cell.
- The same text is in `plan.md` (RAG at a glance, 8. Testing) with its date.

### Typo kb MRR fix attempts (2026-11-22, coordinator order): none clears the gate

Coordinator decision (2026-11-22): keep the full end-to-end gate; fix typo kb MRR (0.742 -> >= 0.75) in retrieval, tuning on dev only, with the test split checked once at the end and any change that moves another cell down by more than 0.005 rejected.
Full report with the per-query failure list: `eval/reports/typo-mrr-diagnosis-2026-11-22.md`.
- Failure list: 11 of 118 dev typo kb items rank lower than accented, 8 higher; every loss is the dense rank moving one to four places (accented-mode fusion is dense only); lexical puts the evidence first for 31 to 34 items, dense for 75 to 77; the title-trigram channel finds none.
- Arm 1, char n-gram channel (whole folded query against folded title and text, weight by the pooled `tune_fusion` objective): every non-zero weight lowers all three accented-mode variants; the objective picks 0. Rejected.
- Arm 2, typo-tolerant lexical channel (token level, trigram or one-slip match for out-of-vocabulary tokens): plateau typo 0.749 whatever the threshold, the gain coming from exact-token idf matching; typo recall@5 falls 0.008. Rejected.
- Measured, not built: a repair before embedding projects to 0.7365 (false repairs of loanwords and English, wrong accents); a perfect repair gives 0.7551, the accented figure.
- Nothing was adopted and the test split was not looked at. Typo, accented and the end-to-end oracle all sit on accented-mode MRR 0.755: raising typo durably means raising accented-mode ranking (dense or fusion), a retrieval-quality project; open coordinator question.
- Index rebuild for the negation change: `fashioncs index` built `b-9a63cb490de2f86acc5c` (135 new chunks, 262 new vectors, all from the committed cache) and refused to publish it on `typo.kb_mrr`. The comment above `STOPWORDS` ("negation words are among them", not true for every negation) is to be reworded with the next rebuild. The published build `b-fdfd86d07f722dbfc490` now has an older `pipeline_version`, so its knowledge and catalog hashes no longer match the code and both indexed ports would fail closed as stale until a build is published (no serving path is wired yet). `--skip-gate` is the coordinator's call.
- **Dev-only publish (coordinator decision 2026-11-22)**: `b-9a63cb490de2f86acc5c` was published to the DEV database with `fashioncs index --skip-gate --reason ...` over the gate failure typo.kb_mrr 0.742 vs 0.75, so the indexed ports stop failing closed on a stale `pipeline_version`. The build's `eval_report` (the build log) keeps `gate: skipped`, the reason, `app_mode: dev`, the measured failures (`typo.kb_mrr`), the floor cells and the metrics. Since then `--skip-gate` is refused outside `app_mode` dev and test, when `FASHIONCS_APP_MODE` is not set explicitly (the settings default of dev names no database), and without `--reason` (`retrieval.ops.check_skip_gate`; `run_index` takes the mode with no default), so any non-dev publish still requires the gate. A skip still needs a measurable build: an error while measuring the gate fails the command instead of publishing blind.

### Accented-mode ranking: dense hub penalty (2026-11-22)

Coordinator decision (2026-11-22): raise accented-mode ranking quality (typo, accented and the end-to-end oracle all sit on MRR 0.755); do not touch the typo threshold; measure on dev, reject anything that moves another cell down beyond 0.005, test split once at the end.

**Pre-registered before the test look (written before any test-split number exists):**
- Candidate: `dense_hub` `policy_faq:accented` = 0.155, frozen from the dev study below; it is not moved after this line.
- One run on the test split scores the base (weight 0) and the candidate on the same code and build.
- Accept on test when the candidate's accented-mode kb MRR (accented, teencode, typo) is not below the base's, and no metric of any variant falls by more than 0.005 against the base. If test contradicts dev, stop with a coordinator question; no re-tuning on test.

Study and results (report: `eval/reports/accented-ranking-2026-11-22.md`):
- 41 of 118 dev accented kb queries do not put the evidence first: 18 lose to a sibling clause of the same document, 18 to an FAQ entry, 4 to another policy clause, 1 to a care guide. The most frequent winner is FAQ-009 (10 times), then FAQ-006 (5): short generic entries phrased like a question, with the highest hub scores of the 69 chunks.
- Tried: a title field boost (the title-trigram channel) and per-mode fusion weights for the lexical and char-trigram channels lower every accented-mode variant; rejected. The indexed text already starts with the section path; a variant without the shared FAQ heading needs a re-embed with the local live model (same generation), not measured. No candidate needs a new embedding generation.
- Built: the dense hub penalty (`search._dense_order`, `search.hub_scores`, `Generation.dense_hub`, `g1.json` `dense_hub`): the dense list of `policy_faq` in the accented mode is ordered by cosine minus 0.155 x the chunk's mean cosine to every other non-product chunk of the build; signals and the decision keep the raw cosine; the weight is carried through `eval tune`; no rebuild (`fashioncs index` stays current). The `policy` route keeps weight 0 because no golden item exercises it. The runtime hub scores equal the study's (69 chunks, FAQ-009 0.604), pinned by an integration test.
- Dev, real path: accented 0.911 / 0.7551 -> 0.911 / 0.7778, teencode 0.890 / 0.7385 -> 0.898 / 0.7581, typo 0.920 / 0.7425 -> 0.920 / 0.7542; no dev metric falls; the deterministic dev gate passes. End-to-end oracle: the strict gate passes (MRR 0.778, typo 0.754). The typo pass rests on one item: the window with a pass and no drop is w 0.152 to 0.155.
- Test, the single look (base and candidate in one run): accented-mode MRR rises in all three variants (accented 0.7217 -> 0.7338, teencode 0.7206 -> 0.7275, typo 0.7328 -> 0.7415), but the pre-registered criterion fails on a non-gated diagnostic, `hard_negative_evidence_recall5` (accented 0.8456 -> 0.8382, teencode 0.8235 -> 0.8162). On test, base and candidate both fail the gate: accented and typo kb MRR are below 0.75 and no_accent off-topic wrong is over budget. Coordinator question, nothing re-tuned.
- **Decision (coordinator, 2026-11-22): the weight is 0 in `g1.json`; the code and its tests stay.** The pre-registered criterion failed, and a typo pass that exists only inside the w 0.152 to 0.155 window (one item at each edge) is fitting dev, not a fix. Evidence kept above: the dev table, the window, and the test look (MRR up, `hard_negative_evidence_recall5` down by 0.007 to 0.008).
  With weight 0 the dense order is the plain cosine order and no hub SQL runs. Dev is back to accented 0.911 / 0.7551, teencode 0.890 / 0.7385, typo 0.920 / 0.7425, and the dev gate fails on `typo.kb_mrr` again.
  The dev index needed no rebuild: the weight orders results at query time and is not part of a build's content. `FASHIONCS_APP_MODE=dev fashioncs index --skip-gate --reason ...` reported `b-9a63cb490de2f86acc5c` current, and its `eval_report` (gate skipped, dev, `typo.kb_mrr`) was measured without the penalty, so it already describes weight 0.

### FAQ text without the shared heading, re-embedded (2026-11-22)

Coordinator decision (2026-11-22): drop the FAQ heading boilerplate from the embedded text and re-embed locally with bge-m3 (generation 1, a new build); pre-register the criterion before measuring; dev MRR and recall per variant; no variant down beyond the tolerance; test split once at the end; propose rather than build anything that needs a new generation.
Disk checked before the re-embed: D: 717 MB free (98% used), C: 19 GB free. The int8 bge-m3 files are already in the local Hugging Face cache on C: (559 MB, no download), Postgres lives in a Docker volume on C:, and the writes on D: are the embedding cache rewrite (about 8 MB).

**Pre-registered before any measurement of the candidate (written before the code change):**
- Candidate (one, no variants): the text the encoder sees for an FAQ chunk drops the leading document title `Câu hỏi thường gặp > ` and keeps the question title and the answer. Policy, size guide, care guide and product chunks embed exactly what they embed today. `Chunk.text` (the lexical tsv, the coverage signals, the answer served verbatim) does not change; only the vector inputs move to a separate embedding text.
- Frozen configuration for both arms: the committed `g1.json` (thresholds, fusion, `dense_hub` at 0); no `eval tune`; the same golden items; queries from the committed embedding cache. Only the new FAQ texts are embedded with the live model (`embed-cache refresh` reuses every cached row).
- Arms: base = the current build `b-9a63cb490de2f86acc5c`, candidate = the new build, built with `publish=False` so the dev pointer does not move during the experiment; both scored in one run on the same code, each pinned by its build id.
- Control: product chunks and their vectors are identical in the two builds, so `product_recall5` and `product_off_topic_wrong` must be equal between the arms; a difference means something else changed and voids the run.
- Accept on dev, then on test with the same rule: (a) the mean kb MRR of the three accented-mode variants (accented, teencode, typo) rises; (b) no metric of any variant (accented, no_accent, teencode, typo, english) worsens by more than 0.005 against the base, where worsens means falls for `kb_recall5`, `kb_mrr`, `kb_ndcg10`, `hard_negative_evidence_recall5`, `product_recall5` and rises for `false_abstain`, `hard_negative_wrong`, `off_topic_wrong`, `product_off_topic_wrong`. The tolerance is not widened for small-n cells (one item of `hard_negative_evidence_recall5` is about 0.016); that granularity is noted, not excused.
- The test split is scored once, after the dev decision, both arms in one run. A dev failure stops the slice before the test look. If test contradicts dev, a coordinator question; nothing is re-tuned on test.
- Rejection is reverted by restoring `chunks.py` and the committed cache together; the dev pointer stays on the base build either way until the coordinator decides on a publish.
- Added before measuring, after a parity probe: the int8 encoder's output depends on the batch it is run in (dynamic activation quantization). The same doc text embedded alone and inside a batch of six agrees at cosine 0.983; the same batch run twice agrees at 1.0; the live model reproduces cached rows at 0.981 to 0.99 because the cache was written in batches of 16. So the new FAQ vectors carry batch noise of the size every cached vector already carries. As a diagnostic (not part of the criterion), the accented-mode dense order is also scored offline with the old FAQ texts re-embedded live in the same batch layout as the new ones: control against base is the noise floor of a re-embed, candidate against control is the effect of the text.
- Found by the same probe, outside this slice: serving embeds one query at a time (batch 1) while the cached query vectors were embedded in batches of 16, so the deterministic eval scores query vectors that differ from the served ones at cosine about 0.985.

Results (report: `eval/reports/faq-heading-2026-11-22.md`): **rejected on dev, reverted, test split not looked at.**
- Candidate build `b-04b80fa5e2db5d08900b` (unpublished, kept in the database) against base `b-9a63cb490de2f86acc5c`, one run, the same code. The refresh embedded exactly the 40 new FAQ rows and kept the other 3503 rows bit-identical. The product control was equal.
- Dev kb MRR, base -> candidate: accented 0.7551 -> 0.7497, teencode 0.7385 -> 0.7362, typo 0.7425 -> 0.7346, english 0.8023 -> 0.7871; no_accent unchanged. (a) fails, because the accented-mode mean falls from 0.7454 to 0.7402. (b) fails on 11 cells, among them english kb recall@5 0.9025 -> 0.8856 and typo hard_negative_evidence_recall5 0.8607 -> 0.8443.
- Diagnostic: re-embedding the unchanged old FAQ texts alone moves the accented-mode mean to 0.7417, and teencode by 0.010. The text effect (candidate against control, -0.0015) is inside the batch noise. The FAQ hub scores barely move (mean 0.539 -> 0.537, FAQ-009 0.604), so the heading is not what makes them hubs.
- Reverted as pre-registered: `chunks.py`, `indexer.py`, `cache.py`, `bakeoff.py` and the committed cache are back at HEAD. `fashioncs index` reports `b-9a63cb490de2f86acc5c` current.
- Proposed, not built: batch-invariant encoding. Every text is embedded alone, which is deterministic. A full re-embed of the cache takes about 4 minutes of CPU with the same model file. It needs a new vector table because rows are keyed by `text_hash`, so it is a new generation for the coordinator.

### Test split ledger (coordinator decision 2026-11-22: frozen, no per-slice looks)

From 2026-11-22 the test split is frozen for retrieval work: no slice looks at it. The next look is one final acceptance run when retrieval work is declared done.
Looks so far, counted from the reports and from this pane's tool calls (a look means scoring retrieval on test items; counting the split's items is not a look):
- **1 scored look.** 2026-11-22 about 03:30 (Asia/Ho_Chi_Minh), the dense hub penalty slice: one run scored base (weight 0) and candidate (weight 0.155) on build `b-9a63cb490de2f86acc5c`.
  Decisions that used it: (a) the coordinator set the hub weight to 0 (the pre-registered criterion failed on `hard_negative_evidence_recall5`, accented 0.8456 -> 0.8382, teencode 0.8235 -> 0.8162); (b) it showed accented kb MRR (0.7217 base) and typo (0.7328 base) below 0.75 on held-out data, with or without the penalty, which framed the later slices as accented-mode ranking work.
- Not looked at: the typo slice (nothing adopted), the FAQ-heading slice (stopped on dev), the embedding and reranker bake-offs (dev only by code), the serving-skew measurement below (dev only).
- Not verifiable from this pane: `fashioncs eval e2e` takes `--split`; this pane never ran it and no e2e report is in `eval/reports/`, so any coordinator-run end-to-end test look is not counted here.

### Serving skew: eval query vectors vs served ones (2026-11-22)

Coordinator decision (2026-11-22): eval must score what serving does; embed eval queries one at a time (batch 1, as serving does), cache those vectors, re-run the dev eval, report every variant against the batch-16 numbers; if the numbers move, batch 1 becomes the new baseline and stays, with a test that eval and serving produce the same query vector; then propose the batch-independent corpus generation with numbers. Stop if C: or D: has under 2.5 GB free before writing any cache.
- Disk before writing: C: 18.5 GB free, **D: 0.70 GB free, under the 2.5 GB floor: no cache was written.** The measurement below ran in memory with the live encoder, called by the Retriever one query at a time exactly as serving calls it (`Retriever._encode_query`); its output went to the session scratch on C:.
- Query vectors over 300 dev query texts: the cached vector (batch 16) against serving's batch-1 vector, cosine min 0.968, mean 0.985. Batch-1 vectors are repeat-identical.
- Dev, build `b-9a63cb490de2f86acc5c`, kb recall@5 / MRR, batch 16 (cache) -> batch 1 (as served):
  accented 0.911 / 0.7551 -> 0.920 / 0.7653; no_accent 0.598 / 0.4237 unchanged; teencode 0.890 / 0.7385 -> 0.881 / 0.7343; typo 0.920 / 0.7425 -> 0.903 / 0.7449; english 0.903 / 0.8023 -> 0.886 / 0.7835.
- 22 of 45 cells move, by up to 0.033: among them accented `hard_negative_evidence_recall5` 0.8361 -> 0.8689, accented `product_recall5` 0.9778 -> 0.9556, typo and accented `hard_negative_wrong` +0.012 each, no_accent `product_off_topic_wrong` 0.0222 -> 0.0333. The gate verdict is the same (blocking `typo.kb_mrr`, the same floor cells).
- So the numbers move and the batch-1 run is to become the dev baseline, but that needs the committed cache rewritten on D:. Blocked on disk.
- Design for when D: has room (not built):
  - The cache manifest records the query encoding (`query_batch: 1`).
  - `write_cache` embeds every query alone and reuses a cached query row only from a batch-1 cache, so the refresh re-embeds all 3281 queries once (about 57 ms each, about 3 minutes, the same 7.3 MB of vectors).
  - A keyless test pins that `write_cache` calls the encoder with one query per call. A local real-model test pins that the cached query vector equals `Retriever._encode_query`'s within float16 rounding.
  - `--write-baseline` writes only a passing dev run (`retrieval.ops.run_evaluate`, `wrote_baseline`), and typo still blocks. So until typo clears, the batch-1 numbers are recorded in the refreshed `retrieval-g1-dev.json`, unless the coordinator wants a failing baseline written.
- The batch-independent corpus generation is proposed only after this lands, as decided.
- **Built (coordinator decision 2026-11-22: the floor for this ~7 MB write only is 500 MB free on D:; 2.5 GB stays for model downloads).**
  - Disk before the write: C: 18.8 GB, D: 716 MB free. After the write: C: 18.8 GB, D: 716 MB free.
  - `encoder.QUERY_BATCH = 1`: `write_cache` embeds every query alone, and the manifest records `query_batch: 1`. `CachedEncoder` refuses query vectors from a cache without it. A refresh re-embeds those queries and keeps doc rows.
  - The refresh took 5 minutes. All 262 doc rows are bit-identical. 3280 of 3281 query rows changed; the one that did not was already alone in its batch. The keys are unchanged.
  - Tests: keyless tests pin one query per encoder call, the refusal of a batched query cache, and the re-embed that keeps doc rows. `tests/unit/test_query_parity.py` (marker `live_model`, skipped and never downloaded without the local model) pins that the cached query vector equals `Retriever._encode_query`'s (cosine above 0.99999); it failed on the old cache and passes on the new one.
  - The dev report now says what it is: `passing`, `baseline` (true only when the dev gate passed and `--write-baseline` asked) and `query_batch`.
- **Dev reference, batch 1 (not a passing baseline: `retrieval-g1-dev.json` has `passing: false`, `baseline: false`; `eval/baselines/` stays empty).**
  The cache-based eval reproduces the in-memory batch-1 numbers exactly.
  kb recall@5 / MRR: accented 0.920 / 0.7653, no_accent 0.598 / 0.4237, teencode 0.881 / 0.7343, typo 0.903 / 0.7449, english 0.886 / 0.7835.
  Every later dev comparison is against these numbers, not the batch-16 ones above.
- **Typo under batch 1: still fails.** typo kb MRR 0.7449 (interval 0.674 to 0.809, n 118) against 0.75, short by 0.0051, which is about 0.6 of a reciprocal rank over 118 items: one item moving from rank 2 to rank 1 adds 0.0042. The blocking cell is the only one, as before; nothing was re-tuned.

### Generation 2: batch-independent doc vectors (2026-11-22, the last retrieval-tuning slice for now)

Coordinator decision (2026-11-22): build generation 2 (same int8 bge-m3 file, every doc embedded alone, `kb_vectors_g2`, one migration); pre-register before measuring; tune thresholds and fusion on dev only; compare with the batch-1 numbers; the test split stays frozen. Time-box: if typo still fails after generation 2 and one dev-only re-tune, stop, record typo kb MRR as a known gap with its numbers, keep the gate strict, and move to Phase 5 offline.

**Pre-registered before any generation 2 vector exists:**
- What generation 2 is: the generation 1 spec plus a batch policy of one text per encoder call for docs and queries. `OnnxEncoder` enforces it from the spec, and it is part of the generation 2 fingerprint. The generation 1 fingerprint, migration 0005 and the committed g1 cache stay byte-for-byte as they are. Knowledge, chunks, pipeline and queries are unchanged.
- R1, determinism (the reason for the generation): every doc input of the cache (262 texts, accented and unaccented) embedded alone twice gives bit-identical vectors, and one `encode` call over the whole list under the generation 2 spec gives the same bits as each text alone.
- R2, scored on dev in one collect with the same query vectors in every arm (live encoder, one query per call, as served):
  - A: generation 1 as committed (build `b-9a63cb490de2f86acc5c`, `g1.json`).
  - B: generation 2 with the generation 1 thresholds and fusion, to isolate the doc-vector effect.
  - C: generation 2 after the one re-tune.
  Accept generation 2 when C has no blocking cell of `deterministic_gate` that A does not have, and the tune is feasible for every route. All 45 cells of B and C are reported against A as information, not judged one by one against 0.005: a re-embed alone moved cells by 0.010 (the FAQ control) and the batch-1 queries by up to 0.033, so a per-cell tolerance cannot tell signal from noise here.
- The one re-tune: one run of the committed tuning code (`tune_fusion`, then `tune` on the fused records) over the committed grid, `dense_hub` absent (0), on the dev split of generation 2's unpublished build. Its output goes into `thresholds/g2.json` as it is. `g1.json` is not touched.
- Product cells are not a control in this slice: product docs are re-embedded too.
- Outcome fixed in advance: if C still blocks on `typo.kb_mrr`, typo kb MRR is recorded as a known gap with its numbers, the 0.75 threshold stays, and retrieval tuning stops here.
- Not done in this slice, coordinator decisions after the result: making generation 2 the active generation; writing the generation 2 embedding cache on D: (about 7.3 MB: its keys include the fingerprint, so all 3543 rows are new, not only the docs), which keyless CI needs once generation 2 is active; and a dev publish of the generation 2 build over a failing gate. The measurement runs on the live encoder and writes only Postgres (Docker on C:).

Results (report: `eval/reports/generation-2-2026-11-22.md`): **R1 passes, R2 fails, generation 2 is not made active, typo is a known gap, retrieval tuning stops here.**
- Built:
  - `EncoderSpec.max_batch` is left out of the fingerprint when unset, so the generation 1 fingerprint stays `d3999a00b1f9806d`. `OnnxEncoder` never batches past it.
  - `BGE_M3_ALONE` is the generation 2 spec (`4d045f99d5be60a4`). `generation_2()`, migration 0007 (`kb_vectors_g2`) and the `KbVectorG2` model were added.
  - `ops.tune_generation` is the tuning core of `run_tune`; it refuses a build of another generation and writes `thresholds/g<N>.json` (plus `eval/golden/splits.json`, rewritten unchanged).
  - Migration 0007 is applied to the dev database. The dev pointer stays on the generation 1 build.
- R1: all 262 doc inputs, embedded alone twice and in one `encode` call over the list, are bit-identical. Live query vectors of generations 1 and 2 are bit-identical.
- Build `b-dd9b93ab07d5206b1b16` (generation 2, unpublished): 262 new vectors, 0 new chunks (the chunks are shared with the generation 1 build).
- The one re-tune wrote `thresholds/g2.json`. Fusion `policy_faq:unaccented` and `policy:unaccented` moved from dense 0 / lexical 0.25 to dense 0.25 / lexical 2.0; product `dense_answer` moved 0.59 -> 0.58; everything else is the generation 1 value.
- Dev kb recall@5 / MRR in one run, the same query vectors in every arm:

  | variant | A generation 1 | B generation 2, g1 config | C generation 2, tuned |
  |---|---|---|---|
  | accented | 0.920 / 0.7653 | 0.911 / 0.7813 | 0.911 / 0.7813 |
  | no_accent | 0.598 / 0.4237 | 0.606 / 0.4240 | 0.614 / 0.4171 |
  | teencode | 0.881 / 0.7343 | 0.881 / 0.7204 | 0.881 / 0.7204 |
  | typo | 0.903 / 0.7449 | 0.890 / 0.7542 | 0.890 / 0.7542 |
  | english | 0.886 / 0.7835 | 0.903 / 0.8081 | 0.903 / 0.8102 |

  Arm A equals the batch-1 reference above.
- Blocking cells: A `typo.kb_mrr`; B and C `typo.kb_recall5` (0.8898 against 0.90). C has a blocking cell that A does not have, so R2 fails.
- Information, not judged: of the 45 cells, C moves 22 against A. The largest kb moves are english kb MRR +0.027, teencode kb MRR -0.014 and typo kb recall@5 -0.013; product recall@5 rises by up to 0.022.
- **Known gap (time-box outcome, threshold kept at 0.75 MRR and 0.90 recall@5): typo blocks the dev gate under both generations.** Under generation 1, the active one, typo kb MRR is 0.7449 (interval 0.674 to 0.809, n 118), 0.0051 short. Under generation 2, typo kb MRR passes at 0.7542 but typo kb recall@5 is 0.8898, 0.0102 short (about 1.2 of 118 items).
- Decision (coordinator, 2026-11-22): generation 2 stays inactive, nothing downgraded or deleted; it is the starting point for a later retrieval slice (typo kb MRR passes there; recall@5 misses by about 1.2 items). Retrieval tuning is time-boxed out; next is Phase 5 offline.

### Label suggestions recorded, not applied (coordinator decision 7)

Low-confidence proposals from the sweeps and the census that were not applied (details in `.claude/artifacts/phase3x/*-applied.json`): `pa-072` alternatives, `pa-095` alternatives, `pa-096` alternatives, `pa-097` alternatives, `pa-130` english, `pa-136` alternatives, `pa-166` action, `pa-166` evidence, `pa-166` kind, `pa-166` subtype, `pb-037` query, `pb-047` query, `pb-069` action, `pb-070` action, `pb-163` alternatives, `pb-172` alternatives, `pc-042` query, `pc-043` filters, `pc-066` query, `pc-111` subtype, `pc-128` subtype, `pc-233` subtype.
Owner questions from the audits: whether a list without "only" is exhaustive (pb-186, pb-187, pb-192, pb-193); whether "chị"/"anh" states gender for the filter; catalog style names that contradict their fit (PL003, BZ003, JN002, DR006).

### Changed golden items since 0376f47 (owner spot-check)

- [ ] `pa-013` (metric): query reworded
- [ ] `pa-024` (metric): query reworded
- [ ] `pa-028` (metric): alternatives None -> [['FAQ-012']]
- [ ] `pa-029` (metric): alternatives None -> [['FAQ-012']]
- [ ] `pa-030` (metric): alternatives None -> [['FAQ-012']]; query reworded
- [ ] `pa-033` (metric): alternatives None -> [['FAQ-012']]
- [ ] `pa-034` (metric): alternatives None -> [['FAQ-012']]
- [ ] `pa-038` (metric): alternatives None -> [['EXC-1.5']]
- [ ] `pa-039` (metric): query reworded
- [ ] `pa-041` (metric): alternatives None -> [['EXC-1.5']]
- [ ] `pa-043` (metric): evidence ['RET-2.1', 'RET-2.4'] -> ['RET-2.1', 'RET-2.2', 'RET-2.4']
- [ ] `pa-049` (metric): query reworded
- [ ] `pa-054` (metric): alternatives None -> [['FAQ-012']]
- [ ] `pa-065` (metric): alternatives None -> [['FAQ-006']]
- [ ] `pa-067` (metric): alternatives None -> [['FAQ-006']]
- [ ] `pa-068` (metric): alternatives None -> [['FAQ-006']]
- [ ] `pa-071` (metric): alternatives None -> [['FAQ-006']]
- [ ] `pa-085` (metric): alternatives None -> [['RET-2.4']]
- [ ] `pa-089` (metric): query reworded; english reworded
- [ ] `pa-091` (metric): alternatives None -> [['FAQ-012']]
- [ ] `pa-093` (metric): alternatives None -> [['FAQ-012']]
- [ ] `pa-095`: action ask_condition -> answer
- [ ] `pa-118` (metric): query reworded
- [ ] `pa-120` (metric): alternatives None -> [['RET-2.4']]
- [ ] `pa-122` (metric): alternatives None -> [['FAQ-006']]
- [ ] `pa-124` (metric): alternatives None -> [['FAQ-012']]
- [ ] `pa-127` (metric): evidence ['RET-2.1'] -> ['RET-2.1', 'RET-2.2']
- [ ] `pa-130` (metric): alternatives None -> [['FAQ-012']]
- [ ] `pa-131` (metric): alternatives None -> [['FAQ-012']]
- [ ] `pa-138` (metric): kind hard_negative -> answerable; subtype missing_condition -> None; action ask_condition -> answer
- [ ] `pa-139` (metric): alternatives None -> [['FAQ-012']]
- [ ] `pa-141` (metric): alternatives None -> [['FAQ-012']]
- [ ] `pa-142` (metric): alternatives None -> [['FAQ-012']]
- [ ] `pa-143` (metric): alternatives None -> [['FAQ-012']]
- [ ] `pa-144` (metric): alternatives None -> [['FAQ-012']]
- [ ] `pa-145` (metric): alternatives None -> [['FAQ-012']]
- [ ] `pa-146` (metric): alternatives None -> [['FAQ-012']]
- [ ] `pa-147` (metric): evidence ['WAR-1.1', 'WAR-1.2'] -> ['WAR-1.1', 'WAR-1.2', 'RET-2.4']; alternatives None -> [['FAQ-012']]
- [ ] `pa-148` (metric): alternatives None -> [['FAQ-012']]
- [ ] `pa-149` (metric): alternatives None -> [['FAQ-012']]
- [ ] `pa-150` (metric): alternatives None -> [['FAQ-012']]
- [ ] `pa-152` (metric): alternatives None -> [['FAQ-012']]
- [ ] `pa-153` (metric): alternatives None -> [['FAQ-012']]
- [ ] `pa-154` (metric): alternatives None -> [['FAQ-012']]
- [ ] `pa-155` (metric): alternatives None -> [['FAQ-012']]
- [ ] `pa-159`: action correct_premise -> answer
- [ ] `pa-161`: action correct_premise -> answer
- [ ] `pa-162`: action correct_premise -> answer
- [ ] `pa-173` (metric): kind hard_negative -> answerable; subtype not_covered -> None; action abstain -> answer; evidence [] -> ['EXC-1.2']
- [ ] `pa-182` (metric): query reworded; english reworded
- [ ] `pa-184` (metric): alternatives None -> [['FAQ-012']]
- [ ] `pa-185` (metric): query reworded; english reworded
- [ ] `pa-186` (metric): query reworded; english reworded
- [ ] `pa-192` (metric): alternatives None -> [['FAQ-012']]
- [ ] `pa-193` (metric): evidence ['EXC-1.1', 'EXC-1.5'] -> ['EXC-1.3', 'EXC-1.5']; query reworded; english reworded
- [ ] `pa-196` (metric): alternatives None -> [['WAR-1.1']]
- [ ] `pa-197` (metric): query reworded; english reworded
- [ ] `pa-199`: action ask_condition -> correct_premise
- [ ] `pa-200`: action ask_condition -> answer
- [ ] `pa-201`: action ask_condition -> correct_premise
- [ ] `pa-202`: action ask_condition -> correct_premise
- [ ] `pa-203`: action ask_condition -> answer
- [ ] `pa-204`: action ask_condition -> correct_premise
- [ ] `pb-012` (metric): query reworded
- [ ] `pb-016` (metric): query reworded
- [ ] `pb-017` (metric): query reworded; english reworded
- [ ] `pb-037` (metric): alternatives None -> [['FAQ-020']]
- [ ] `pb-038` (metric): alternatives None -> [['FAQ-020']]
- [ ] `pb-039` (metric): alternatives None -> [['FAQ-020']]
- [ ] `pb-046` (metric): alternatives None -> [['SHP-1.1']]
- [ ] `pb-047` (metric): alternatives None -> [['SHP-1.1']]
- [ ] `pb-048` (metric): alternatives None -> [['SHP-1.1']]
- [ ] `pb-069` (metric): alternatives None -> [['SZG-7']]
- [ ] `pb-070` (metric): alternatives None -> [['SZG-7']]
- [ ] `pb-071` (metric): alternatives None -> [['SZG-7']]
- [ ] `pb-072` (metric): alternatives None -> [['RET-2.4']]
- [ ] `pb-073` (metric): alternatives None -> [['RET-2.4']]
- [ ] `pb-082` (metric): alternatives None -> [['LOY-1.1']]
- [ ] `pb-083` (metric): alternatives None -> [['LOY-1.1']]
- [ ] `pb-094` (metric): alternatives None -> [['PRV-1.1']]; query reworded
- [ ] `pb-095` (metric): alternatives None -> [['PRV-1.1']]; query reworded
- [ ] `pb-115` (metric): query reworded; english reworded
- [ ] `pb-134` (metric): query reworded
- [ ] `pb-135` (metric): query reworded
- [ ] `pb-138` (metric): query reworded
- [ ] `pb-147` (metric): alternatives None -> [['FAQ-020']]
- [ ] `pb-157` (metric): query reworded
- [ ] `pb-162` (metric): alternatives None -> [['FAQ-015']]
- [ ] `pb-169` (metric): alternatives None -> [['EXC-1.1', 'EXC-1.2']]
- [ ] `pb-170` (metric): alternatives None -> [['RET-2.4']]
- [ ] `pb-172` (metric): kind hard_negative -> answerable; subtype missing_condition -> None
- [ ] `pb-173` (metric): kind hard_negative -> answerable; subtype missing_condition -> None; alternatives None -> [['FAQ-010'], ['SZG-7']]
- [ ] `pb-174` (metric): kind hard_negative -> answerable; subtype missing_condition -> None; alternatives None -> [['SZG-7']]
- [ ] `pb-224` (metric): query reworded; english reworded
- [ ] `pb-229` (metric): alternatives None -> [['FAQ-001']]
- [ ] `pc-002` (metric): filters {'category': 'DR', 'gender': None, 'color': None, 'size': None, 'max_price': None, 'occasion': 'party'}
- [ ] `pc-003` (metric): filters {'category': 'DR', 'gender': None, 'color': None, 'size': None, 'max_price': None, 'occasion': 'party'}
- [ ] `pc-004` (metric): filters {'category': 'JN', 'gender': 'men', 'color': None, 'size': None, 'max_price': None, 'occasion': 'work'}
- [ ] `pc-005` (metric): filters {'category': 'KN', 'gender': None, 'color': None, 'size': None, 'max_price': None, 'occasion': None}
- [ ] `pc-006` (metric): filters {'category': 'KN', 'gender': None, 'color': None, 'size': None, 'max_price': None, 'occasion': None}
- [ ] `pc-007` (metric): filters {'category': 'SM', 'gender': None, 'color': None, 'size': None, 'max_price': None, 'occasion': None}
- [ ] `pc-008` (metric): filters {'category': 'DR', 'gender': None, 'color': None, 'size': None, 'max_price': None, 'occasion': 'casual'}
- [ ] `pc-009` (metric): filters {'category': 'CV', 'gender': None, 'color': None, 'size': None, 'max_price': None, 'occasion': 'work'}
- [ ] `pc-010` (metric): filters {'category': 'OT', 'gender': None, 'color': None, 'size': None, 'max_price': None, 'occasion': None}
- [ ] `pc-011` (metric): filters {'category': 'BZ', 'gender': 'women', 'color': None, 'size': None, 'max_price': None, 'occasion': 'work'}
- [ ] `pc-012` (metric): filters {'category': 'QT', 'gender': 'men', 'color': None, 'size': None, 'max_price': None, 'occasion': 'work'}
- [ ] `pc-013` (metric): filters {'category': 'PL', 'gender': 'men', 'color': None, 'size': None, 'max_price': None, 'occasion': 'work'}
- [ ] `pc-014` (metric): filters {'category': 'JN', 'gender': 'women', 'color': None, 'size': None, 'max_price': None, 'occasion': 'everyday'}
- [ ] `pc-015` (metric): filters {'category': 'CV', 'gender': None, 'color': None, 'size': None, 'max_price': None, 'occasion': None}
- [ ] `pc-016` (metric): filters {'category': None, 'gender': 'men', 'color': None, 'size': None, 'max_price': None, 'occasion': None}
- [ ] `pc-017` (metric): filters {'category': 'AC', 'gender': None, 'color': None, 'size': None, 'max_price': None, 'occasion': None}
- [ ] `pc-018` (metric): filters {'category': 'KN', 'gender': 'men', 'color': None, 'size': None, 'max_price': None, 'occasion': 'work'}
- [ ] `pc-019` (metric): filters {'category': 'KN', 'gender': None, 'color': None, 'size': None, 'max_price': None, 'occasion': None}
- [ ] `pc-020` (metric): filters {'category': 'SM', 'gender': 'men', 'color': None, 'size': None, 'max_price': None, 'occasion': 'party'}
- [ ] `pc-021` (metric): filters {'category': 'DR', 'gender': None, 'color': None, 'size': None, 'max_price': None, 'occasion': 'everyday'}
- [ ] `pc-022` (metric): filters {'category': 'KN', 'gender': None, 'color': None, 'size': None, 'max_price': None, 'occasion': 'party'}
- [ ] `pc-023` (metric): filters {'category': 'OT', 'gender': None, 'color': None, 'size': None, 'max_price': None, 'occasion': None}
- [ ] `pc-024` (metric): filters {'category': 'OT', 'gender': 'women', 'color': None, 'size': None, 'max_price': None, 'occasion': 'work'}
- [ ] `pc-025` (metric): filters {'category': 'SM', 'gender': 'men', 'color': None, 'size': None, 'max_price': None, 'occasion': 'work'}
- [ ] `pc-026` (metric): filters {'category': 'CV', 'gender': None, 'color': None, 'size': None, 'max_price': None, 'occasion': None}
- [ ] `pc-027` (metric): filters {'category': 'BZ', 'gender': None, 'color': None, 'size': None, 'max_price': None, 'occasion': None}
- [ ] `pc-028` (metric): filters {'category': 'BZ', 'gender': None, 'color': None, 'size': None, 'max_price': None, 'occasion': None}
- [ ] `pc-029` (metric): filters {'category': 'DR', 'gender': None, 'color': None, 'size': None, 'max_price': None, 'occasion': None}
- [ ] `pc-030` (metric): filters {'category': 'PL', 'gender': 'women', 'color': None, 'size': None, 'max_price': None, 'occasion': 'casual'}
- [ ] `pc-031` (metric): filters {'category': 'JN', 'gender': 'men', 'color': None, 'size': None, 'max_price': None, 'occasion': 'casual'}
- [ ] `pc-032` (metric): filters {'category': 'QT', 'gender': 'women', 'color': None, 'size': None, 'max_price': None, 'occasion': 'work'}
- [ ] `pc-033` (metric): filters {'category': 'OT', 'gender': 'men', 'color': None, 'size': None, 'max_price': None, 'occasion': 'casual'}
- [ ] `pc-034` (metric): filters {'category': 'DR', 'gender': None, 'color': None, 'size': None, 'max_price': None, 'occasion': 'work'}
- [ ] `pc-035` (metric): filters {'category': 'KN', 'gender': 'women', 'color': None, 'size': None, 'max_price': None, 'occasion': 'casual'}
- [ ] `pc-036` (metric): filters {'category': 'SM', 'gender': 'women', 'color': None, 'size': None, 'max_price': None, 'occasion': 'everyday'}
- [ ] `pc-037` (metric): filters {'category': 'BZ', 'gender': None, 'color': None, 'size': None, 'max_price': None, 'occasion': 'party'}
- [ ] `pc-038` (metric): filters {'category': 'AC', 'gender': None, 'color': None, 'size': None, 'max_price': None, 'occasion': 'party'}
- [ ] `pc-039` (metric): filters {'category': 'AC', 'gender': None, 'color': None, 'size': None, 'max_price': None, 'occasion': None}
- [ ] `pc-040` (metric): filters {'category': 'AC', 'gender': 'men', 'color': None, 'size': None, 'max_price': None, 'occasion': None}
- [ ] `pc-041` (metric): filters {'category': 'AC', 'gender': None, 'color': None, 'size': None, 'max_price': None, 'occasion': None}
- [ ] `pc-042` (metric): filters {'category': 'AC', 'gender': None, 'color': None, 'size': None, 'max_price': None, 'occasion': None}
- [ ] `pc-044` (metric): filters {'category': 'DR', 'gender': None, 'color': None, 'size': None, 'max_price': None, 'occasion': None}
- [ ] `pc-045` (metric): filters {'category': 'CV', 'gender': None, 'color': None, 'size': None, 'max_price': None, 'occasion': None}
- [ ] `pc-046` (metric): filters {'category': 'QT', 'gender': 'men', 'color': None, 'size': None, 'max_price': None, 'occasion': 'party'}
- [ ] `pc-047` (metric): filters {'category': 'PL', 'gender': 'unisex', 'color': None, 'size': None, 'max_price': None, 'occasion': None}
- [ ] `pc-048` (metric): filters {'category': 'OT', 'gender': 'unisex', 'color': None, 'size': None, 'max_price': None, 'occasion': None}
- [ ] `pc-049` (metric): filters {'category': 'SM', 'gender': None, 'color': None, 'size': None, 'max_price': None, 'occasion': None}
- [ ] `pc-050` (metric): filters {'category': 'KN', 'gender': None, 'color': None, 'size': None, 'max_price': None, 'occasion': None}
- [ ] `pc-051` (metric): filters {'category': 'SM', 'gender': None, 'color': None, 'size': None, 'max_price': None, 'occasion': None}
- [ ] `pc-052` (metric): filters {'category': 'JN', 'gender': 'women', 'color': None, 'size': None, 'max_price': None, 'occasion': None}
- [ ] `pc-053` (metric): filters {'category': 'JN', 'gender': 'women', 'color': None, 'size': None, 'max_price': None, 'occasion': None}
- [ ] `pc-054` (metric): filters {'category': 'SM', 'gender': None, 'color': None, 'size': None, 'max_price': None, 'occasion': None}
- [ ] `pc-055` (metric): filters {'category': 'KN', 'gender': None, 'color': None, 'size': None, 'max_price': None, 'occasion': None}
- [ ] `pc-056` (metric): filters {'category': 'QT', 'gender': None, 'color': None, 'size': None, 'max_price': None, 'occasion': None}
- [ ] `pc-057` (metric): filters {'category': 'DR', 'gender': None, 'color': None, 'size': 'S', 'max_price': None, 'occasion': None}
- [ ] `pc-058` (metric): filters {'category': 'OT', 'gender': None, 'color': None, 'size': None, 'max_price': None, 'occasion': None}
- [ ] `pc-059` (metric): filters {'category': 'AC', 'gender': None, 'color': None, 'size': None, 'max_price': None, 'occasion': None}; query reworded
- [ ] `pc-060` (metric): filters {'category': 'BZ', 'gender': None, 'color': 'BEI', 'size': None, 'max_price': None, 'occasion': None}
- [ ] `pc-103`: subtype chit_chat -> other_domain
- [ ] `pc-104`: subtype chit_chat -> other_domain
- [ ] `pc-106`: subtype chit_chat -> other_domain
- [ ] `pc-112`: subtype chit_chat -> other_domain
- [ ] `pc-113`: subtype chit_chat -> other_domain
- [ ] `pc-114`: subtype chit_chat -> other_domain
- [ ] `pc-115`: subtype chit_chat -> other_domain
- [ ] `pc-116`: subtype chit_chat -> other_domain
- [ ] `pc-117`: subtype chit_chat -> other_domain
- [ ] `pc-148`: subtype chit_chat -> other_domain
- [ ] `pc-149`: subtype chit_chat -> other_domain
- [ ] `pc-150`: subtype chit_chat -> other_domain
- [ ] `pc-164`: subtype other_domain -> out_of_scope_service
- [ ] `pc-166`: subtype other_domain -> out_of_scope_service
- [ ] `pc-234`: subtype out_of_scope_service -> other_domain
- [ ] `pc-235`: subtype out_of_scope_service -> other_domain
