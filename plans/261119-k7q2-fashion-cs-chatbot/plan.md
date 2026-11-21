# Plan: fashion customer-care chatbot (portfolio)

Status: **revised after `/plan-review` rounds 1 and 2, waiting for owner approval.**
No `/cook` before approval.
Input: `BRIEF.md` and `plans/reports/brainstorm-261119-fashion-cs-chatbot.md` (owner approved every recommended answer on 2026-11-19).
Process note: `/plan` Step 2 normally spawns the `planner` agent to research the codebase; this repo has no code yet (two tracked files), so the plan was written on the main thread from the brief and the approved brainstorm.

## Context

- Background: a Vietnamese-first customer-care bot for a fictional mid-range fashion brand, built to production standard as a portfolio piece, running on 100% synthetic data against a local simulator and at most a sandbox Messenger page.
  The hardest constraint is correctness: price, stock, SKU, promotion and policy facts come only from tools, every fact, offer and policy statement the customer sees is rendered by code from tool results and authored texts, and code re-checks SKU and stock before anything is confirmed.
  The model's own words are limited to vetted phrases and short fact-free transitions, in one consistent register (`mình / bạn` by default, `em / anh` or `em / chị` when the customer addresses themselves that way; owner to confirm); sample rendered replies are in `phase-04-conversation-engine.md`.
- User story: as a shopper writing informal Vietnamese on Messenger, I want fast, correct answers about products, sizes, stock, orders and policies, and an easy way to place an order, so that I buy without waiting for staff; as shop staff, I want the bot to hand me complete draft orders and hard cases with a summary, so that I only do the work that needs a human.
- Working brand name: **"Lanh Studio"** (unisex smart-casual, 250-350 SKUs, where a SKU is a size-color variant, over about 60-80 styles; 3 stores plus 1 online warehouse).
  It is a working label only: the name lives in config and synthetic data, never in package or module names, and Phase 1 runs a collision search before it appears anywhere public.
- Non-goals: real fanpage deployment; writing orders into a sales system (the bot hands off drafts); payments; real customer data; a production admin UI; model fine-tuning; voice; code execution or sandboxed tools; a git remote or CI run on a hosted provider without the owner's consent.

## Architecture (approved option D: deterministic controller with LLM steps)

```mermaid
flowchart LR
  subgraph Channels
    M[Messenger adapter] --> N
    P[Inbox-tool adapter] --> N
    S[Web simulator] --> N
  end
  N[Verify + durable inbound row] --> D[Queue, debounce, lock]
  D --> G[Pre-guards: kill switch, takeover, abuse, injection, VIP, 24h window, budget]
  G --> U[Understand: 1 structured LLM call]
  U --> R[Code router]
  R --> F[Flow nodes: tools, DraftOrder validators, retrieval]
  F --> W[Writer: chat text + typed claims]
  W --> C[Post-check: claim bindings, fact screen, citations, verifier]
  C --> X[Code renders claims]
  X --> O[Outbox: send-time checks, send, reconcile]
  F -. handoff .-> H[Staff queue]
```

- Package: `src/fashioncs/` (brand-neutral), modules `domain`, `db`, `data`, `tools`, `knowledge`, `llm`, `engine`, `guards`, `channels`, `ingress`, `api`, `obs`.
- Knowledge sources as files: `knowledge/` (policy revisions with clause ids and their own params, FAQ, size guide prose, care guide, teencode table, brand sheet).
- Eval: `eval/` (scenarios with gold labels, retrieval golden set, graders, baselines, embedding cache).
- Stack: Python 3.12, FastAPI, LangGraph, Pydantic v2, SQLAlchemy 2 async + Alembic, Postgres 16 with pgvector and `pg_trgm`, Redis, arq job queue, Anthropic SDK behind `LLMClient`, `docker compose`, one `fashioncs` CLI run through `uv` (works in PowerShell).
- LLM tiers: `claude-haiku-5-5` on every LLM node; escalation of the writer to `claude-sonnet-5-5` only for failure classes measured in eval.
  Reference prices from the claude-api skill table cached 2026-11-03 (per million tokens, input / output): Haiku 5.5 $0.10 / $0.50, Sonnet 5.5 $2 / $10.
  Prices live in a config table, not in code.

State contracts and the typed-claim design: `phase-04-conversation-engine.md`.

## Phases

| # | Phase | Complexity | Depends on | File |
|---|---|---|---|---|
| 0 | Foundation, tooling, LLM port | small | none | `phase-00-foundation.md` |
| 1 | Synthetic brand data, authored policy texts and schema | large | 0 | `phase-01-synthetic-data.md` |
| 2 | Tool layer: 12 SQL tools, ports and fakes for 2 retrieval tools | medium | 1 | `phase-02-tools.md` |
| 3 | Knowledge and RAG (completes `search_products` and `lookup_policy`) | large | 1, 2; owner golden-set spot-check before the test split is used | `phase-03-rag.md` |
| 4 | Conversation engine with typed claims | large | 2, Phase 3 integration gate | `phase-04-conversation-engine.md` |
| 5 | Guardrails, exceptions, handoff, budget, data boundaries | large | 4 | `phase-05-guardrails-exceptions.md` |
| 6 | Channels, durable ingress, outbox | large | 4, 5 | `phase-06-channels.md` |
| 7 | Evaluation harness and gates | large | 4, 5, 6 for latency runs (Tier 1 tests start in Phase 2) | `phase-07-eval.md` |
| 8 | Observability, cost, ops, rollout | medium | 6, 7 | `phase-08-ops-rollout.md` |

Progress (hints only; `/cook` artifact gates are the real gate):
- [x] Phase 0
- [x] Phase 1
- [x] Phase 2
- [ ] Phase 3
- [ ] Phase 4
- [ ] Phase 5
- [ ] Phase 6
- [ ] Phase 7
- [ ] Phase 8

## Tool contracts (summary; full schemas in `phase-02-tools.md`)

Every tool returns `ToolResult[T]`: `Ok(data, as_of, source)` or `Err(code, retryable, message)` with codes `NOT_FOUND`, `INVALID_INPUT`, `AMBIGUOUS`, `UNAVAILABLE`, `TIMEOUT`, `FORBIDDEN`, `CONFLICT`, `RATE_LIMITED`.
Tools take a `ToolContext` with the **verified caller** from the channel adapter and authorize every read and write themselves; the graph calls most tools deterministically, and the model sees only a scoped, read-only subset in the ambiguous-search loop.

| Tool | Input (key fields) | Output (key fields) | Facts it owns |
|---|---|---|---|
| `search_products` | query, filters (category, gender, color, size, max_price, occasion), limit ≤ 10 | candidates: style_code, name, score; decision | candidate ids only, never a price or stock |
| `get_product` | style_code or sku | product, variants (sku, size, color), material, care, size_chart_id, active | SKU, variants, attributes |
| `check_stock` | sku, location (optional) | per-location status (in stock, low, out), as_of | stock status |
| `get_price` | sku, at | list_price, applied promotions, final_price, valid_until | price, promotions |
| `get_shipping_quote` | city, district, method, subtotal | fee, free_shipping_applied, lead time range | delivery fees and times |
| `recommend_size` | style_code, height_cm, weight_kg, fit_pref, usual_size | size, confidence, alternatives, chart measurements, or `needs_more_info` | size advice, chart values |
| `lookup_policy` | query, topic, as_of | snapshot_id, clauses with revision and `depends_on`, decision | policy text (RAG, Phase 3) |
| `get_store_info` | store_id or city | address, hours, phone (synthetic) | store facts |
| `get_customer` | none (verified caller only) | masked profile, order_count, lifetime_value, tier, vip | customer facts |
| `get_order_status` | order_id, phone_last4 when not the caller's own order | status, timeline, carrier, eta | order status (authorized, per-requester limits, staff alerts) |
| `get_recommendations` | style_code, size | in-stock matching items with promo flag | cross-sell candidates |
| `create_draft_order` | DraftOrder, content-derived idempotency_key | draft_id, revalidated lines, shipping, total | draft order (re-checks SKU, stock, price, shipping) |
| `create_return_request` | order_id, items, reason | request_id or ineligible + clause_id, with snapshot_id; staff_review for a defect claim | eligibility (owner-only, policy snapshot at order date) |
| `handoff_to_staff` | reason, priority, summary, draft_id (optional) | ticket_id; sets takeover | handoff |

Answers that may come **only** from tools, and only as code-rendered claims: price, promotion, stock status, SKU and variants, size chart values, policy terms and numbers, order status, store info, delivery fees and times, customer history.

## RAG at a glance (full design in `phase-03-rag.md`)

The owner asked specifically how the RAG part works; this is the summary, and the phase file holds the detail.

**1. What is retrieved vs looked up.**
SQL lookup (never RAG): SKU, variants, prices, promotions, stock, store info, shipping fees and lead times, size chart tables, orders, customers.
Retrieved: policy prose (returns, exchanges, warranty, shipping, payment, privacy, loyalty), FAQ, size-guide prose, care guides, and product descriptions for semantic product search.
The product index returns **candidate style codes only**; every fact about a candidate is re-read from SQL by `get_product`, `check_stock` and `get_price`.

**2. Policy revisions, snapshots and clause chunks.**
Policies are immutable revisions, each with its own params (return window, thresholds) in front matter, so changing a number creates a new revision instead of editing the old one.
Each **policy subject** in a reply gets its own snapshot, resolved after any order in the message is verified: the Vietnam-local order date for an order-specific question, today for a general one (half-open effective ranges); eligibility, retrieval, rendering and the verifier for that subject all read that snapshot, and a reply covers at most one order-specific subject (otherwise the bot asks which order).
One clause is one chunk with a stable id (`RET-3.2`); clauses declare `depends_on` exceptions that always travel with them, carry an **authored customer rendering** with param slots, and, when they decide eligibility, typed conditions and outcomes.

**3. Hybrid retrieval, and the answer decision.**
Postgres full-text (stored `tsvector` over accent-stripped text) and `pg_trgm`, plus an exact cosine scan over pgvector rows (a few hundred rows, so no approximate index until a recorded threshold), with filters applied first and Reciprocal Rank Fusion for ordering.
A hit expands to the full clause plus its `depends_on` clauses.
Whether to answer, clarify or abstain is **not** an RRF threshold (RRF is rank-only); it uses calibrated per-retriever signals (raw dense cosine, lexical match ratio, raw-vs-rewrite disagreement), and the writer must cite or return `no_supporting_clause`.
An optional cross-encoder reranker stays off unless the A/B shows a significant gain within budget.
Bake-off 2026-11-21 to 2026-11-22 (`phase-03-rag.md`): none of the three Apache-2.0 candidates passed, so the reranker is wired behind `FASHIONCS_RERANKER`, off by default, for the serving path only (the Tier 1 gate does not apply it).

**4. Vietnamese handling.**
One Python normalizer is the single authority (NFC, lowercase, accent stripping with explicit `đ → d`, teencode expansion that keeps the original tokens, negation and size extraction); retrieval runs on both the raw-normalized query and the accent-restored query from the existing understanding call.
The embedding model is chosen by a local bake-off with paired bootstrap confidence intervals; each model is an **embedding generation** with its own vector table and a dimension fixed as a literal in an immutable migration, swapped by an atomic pointer with the old generation kept for rollback.

**5. Citations and the answer check.**
The model never writes a policy sentence: it selects a clause and binds its conditions, and code renders the clause's authored text with params from the subject's snapshot; refs are `(snapshot_id, clause_id)`, and allowed refs are the retrieved clauses plus clause ids returned by tools.
A missing condition becomes a question ("sản phẩm đã qua sử dụng chưa ạ?") or the clause's authored conditional wording; definitive eligibility for an order comes only from the eligibility tool.
One batched Haiku verifier call per reply checks **applicability** (right clause for this situation, conditions and exceptions satisfied, nothing omitted) and fails closed.
All the bot's questions, offers and quick replies are rendered by code; free chat text passes a fact screen (categorized Vietnamese and English lexicon, number words only before unit nouns, accented matching, multiword exclusions), and a hit drops that segment rather than the whole reply.

**6. Freshness.**
Incremental, idempotent indexing keyed on rendered-text hashes plus a `pipeline_version` of the normalizer, chunker and renderer code; complete index builds are published atomically after their eval passes and pinned per turn; stale indexes fail closed for policy answers; cache keys include route, filters, snapshot, build and generation.

**7. Budget.**
Retrieval p95 ≤ 300 ms without reranker (about 175 ms estimated); the batched verifier runs only on replies with policy claims (about USD 0.0003-0.0004 each at the cached Haiku price).

**8. Testing.**
CI (keyless): normalizer, chunker, snapshots, indexer, answer decision, citation checks, and the golden set (about 620 base queries generated by construction, including 160 in-topic hard negatives and 160 off-topic, split by situation and clause family) against a Postgres service container with a committed, fingerprinted embedding cache; both the deterministic and the recorded runtime query paths are gated, CI scores the dev split plus a frozen-test checksum, and stale fixtures fail loudly.
**Unaccented gate, re-specified 2026-11-22** (coordinator decision; the 2026-11-21 proposal and the bake-off evidence are in `phase-03-rag.md`).
The no-accent (and teencode) gate is measured end to end, after the Phase 4 understanding step restores accents (`recorded_normalized_query`), with the same thresholds: recall@5 ≥ 0.90, MRR ≥ 0.75, gap to accented ≤ 5 points.
The deterministic number stays in every report as the reported floor: dev no-accent kb recall@5 0.597 (0.5975 unrounded; the gate report rounds it to 0.598), MRR 0.424.
Phase 4 may start; Phase 4 is not done until the end-to-end unaccented gate passes, which needs the owner's API keys.
The end-to-end gate covers both no_accent and teencode because the understanding step now owns both normalizations: its retrieval query restores accents and writes teencode out, accepted word by word by code against `knowledge/teencode.yaml` (2026-11-22).
In code since 2026-11-22: the deterministic gate (`fashioncs eval retrieval`, `index`) reports those cells as a floor and never blocks on them; `fashioncs eval e2e --yes` is the end-to-end gate Phase 4 points at (exit 2 without a key: not measured).
Local real-model eval: the embedding bake-off; a **full-context arm** (the whole small policy corpus in a cached prompt) compared with retrieval on paired inputs with a pre-registered 2-point non-inferiority margin, where non-inferior means the simpler full-context path is adopted for policy questions and inconclusive keeps retrieval; end-to-end policy QA graded against the gold sources; verifier applicability errors on at least 150 mutation-generated wrong selections.

## Exception handling (summary; full matrix in `phase-05-guardrails-exceptions.md`)

| Case | Bot behavior |
|---|---|
| Out of stock in requested size or color | Never confirm; offer other sizes, colors, stores, or similar in-stock styles from tools |
| Unclear size | Ask height, weight and fit; `recommend_size`; low confidence gives two sizes plus chart values |
| Image-only message | Vision description, at most 3 candidates, customer confirms SKU; no confident match asks for a code or hands off |
| Complaint or strong negative sentiment | Empathy, collect order id, high-priority handoff; no promise outside policy |
| Return or exchange | Owner-only, else staff; policy snapshot at the order date; eligible creates request plus handoff; ineligible cites the tool-returned clause and offers staff; a defect claim goes to staff with photos, never decided by the bot |
| High-value customer | Greet, collect the request, hand off with summary |
| Prompt injection, direct or inside retrieved content | Configurable guard (default warn and flag); user and retrieved text never become instructions; tool arguments only from validated entities |
| Off-topic, abuse | Short redirect; abuse gets one template warning, then silence and staff flag, no LLM call |
| Order status for someone else's order | Order id plus last 4 phone digits; per-requester limits; a per-order failure budget routes every phone check to staff, the account owner keeps access (owner decision M4) |
| LLM error, 429, timeout, refusal, bad structured output | Bounded retries, provider fallback with cooldown, template reply plus handoff; never invent a fact |
| Tool or DB timeout | Retry idempotent reads once; otherwise state nothing factual and hand off |
| Cost cap per conversation (USD 0.05) | Worst-case cost reserved before every call; a refused reservation hands off |
| Human takeover (staff echo not in our outbox, inbox assignment), kill switch | Bot silent; re-checked right before every send |
| Message arrives while a reply is being prepared | Reply superseded and recomputed with all messages, within a 12 s turn deadline; later messages queue as the next turn |
| Correction after "yes" while the draft is being written | Commit-point check aborts the stale write; the corrected draft is written; a correction after the commit is attached to the ticket and acknowledged |
| Two orders under different policy revisions in one message | Bot asks which order first; each order is answered under its own revision |
| Send result unknown | Reconciled by echo message id, never blindly re-sent |
| Outside the 24-hour window | Bot does not send; queue for staff (human-agent tag is for human replies only) |
| Stock changed between confirmation and draft | `create_draft_order` re-checks and returns `CONFLICT`; bot explains and re-offers |

## Evaluation (summary; full design in `phase-07-eval.md`)

- Tier 1, CI, keyless: unit and contract tests, scripted multi-turn scenarios against `FakeLLM` and recorded replays, the retrieval golden set with the fingerprinted embedding cache, fault tests for ingress and send.
- Tier 2, local, real model, owner-triggered: about 150-200 scenarios in families with LLM-simulated customers (personas, no-accent, teencode, bursts, images, address forms), each run 3 times, graded against **state-conditioned expectations** (the right next action for the state the conversation is in), so a customer who takes a different path is still graded correctly; latency runs go through the real HTTP ingress, queue and outbox with a declared simulated send profile.
- Gold sources: a **code oracle** written separately from the tools checks every rendered fact; golden queries and verifier wrong answers are **labelled by construction**; only outcomes, handoff reasons and ambiguous situations are hand-labelled (drafted by the implementer, audited by the owner on a sample plus every disagreement); tone labels stay with the owner.
- A fact-leak extractor (lexicon plus an LLM extractor, separate from the runtime screen) runs on every Tier 2 reply; any fact outside a rendered claim is a failure.
- Tier 3, regression gate (local, needs a key): Tier 2 metrics against a committed baseline stamped with its git and plan revision; any correctness violation, fact leak or a drop beyond tolerance fails.
- Metrics and initial targets: information correctness 100% (zero tolerance), fact leaks 0, wrong-SKU drafts 0, order capture ≥ 90%, resolution without human ≥ 70%, handoff correctness ≥ 95%, clause selection and citation precision ≥ 0.95, citation recall ≥ 0.90, verifier applicability false-accept 0 of at least 150 mutations, avoidable regeneration ≤ 5%, generic fallback ≤ 3%, judge tone ≥ 4 of 5, p50 ≤ 3 s and p95 ≤ 8 s blended at a frozen turn mix, average cost ≤ USD 0.01 per conversation; rates reported with 95% confidence intervals over independent families.

## Latency and cost budget per turn

KPI span: from receipt of the last message of a burst at the ingress (webhook or simulator HTTP) to the Send API returning, debounce included; Phase 7 measures exactly this span.
Model latencies are planning assumptions `[speculation:assumed]` until Phase 7 measures them, and the Haiku 5.5 minimum cacheable prompt length is verified in Phase 0.

| Stage | p50 | p95 | Notes |
|---|---|---|---|
| Ingress, inbound row, queue, lock, load_state | 30 ms | 80 ms | |
| Debounce wait | 800 ms | 800 ms | deviation from the brainstorm's 1-1.5 s, tuned in Phase 7 |
| Pre-guards and budget reservation | 10 ms | 20 ms | code and Redis |
| Understand (Haiku, structured) | 800 ms | 1.8 s | ~2.5k input tokens, cached prefix if above the minimum |
| Tools (SQL) | 50 ms | 150 ms | parallel where independent |
| Retrieval (embed + hybrid) | 60 ms | 180 ms | policy and product-search turns |
| Writer (Haiku) | 1.0 s | 2.2 s | |
| Post-check, rendering | 15 ms | 20 ms | |
| Verifier (Haiku, batched, replies with policy claims) | 600 ms | 1.2 s | |
| Send-time checks, outbox, Send API | 220 ms | 650 ms | |
| **Total, policy turn** | **~3.6 s** | **~7.1 s** | |
| **Total, product or order turn** | **~3.0 s** | **~5.9 s** | |
| Fallback search loop turn | +1.5 s per extra tool round | | reported as its own turn type |
| Image turn | +~1.5 s for vision | | reported as its own turn type |

The running summary updates after send, off the latency path; embedding inference runs in a worker pool, off the event loop.
Stated before measurement: product and order turns sum to about 2.985 s at the listed medians, so there is no p50 margin on paper (and summed medians understate a skewed total), and policy turns are expected to miss 3 s p50 by construction (about 3.6 s).
The approved 3 s / 8 s target stays: Phase 7 freezes the turn-type weights, burst schedules, concurrency, cache states and a simulated send profile before the first measurement, reports every turn type separately with regeneration and recomputes included, and any proposal to change targets goes to the owner with the measured numbers.
Measured levers: a 300 ms speculative start against the 800 ms debounce, writer-free replies for fully specified transactional turns (about 1 s saved at p50 where tone holds), prompt caching, low effort on Haiku nodes, and the batched verifier.

Cost per turn at cached Haiku prices: understanding ~USD 0.00035, writer ~USD 0.0005, verifier ~USD 0.0003-0.0004, so about USD 0.001 per turn and about USD 0.0075 for an 8-turn conversation with a quarter policy turns, before prompt-cache savings.
One Sonnet 5.5 reply costs about USD 0.01 by itself, so escalation must stay rare (target ≤ 5% of conversations), and every call reserves its worst-case cost against the USD 0.05 cap before it runs.

## Rollout (summary; full runbook in `phase-08-ops-rollout.md`)

This repo stops before go-live; the runbook documents how it would go live.
1. Shadow: the bot drafts replies on real traffic, staff never see them in the thread; compare against staff replies.
2. Staff-assist: drafts appear as suggestions in the inbox tool; staff edit and send.
3. One page, limited intents and hours, bot replies directly with instant takeover.
4. Wider: more pages and intents as metrics hold.
Each stage has entry and exit criteria, a kill switch and a rollback path.

## Reference: GoClaw (ideas only)

The owner runs a fork of GoClaw, an open-source Go agent platform licensed CC BY-NC 4.0, and asked that it be read as a reference.
No code or text is copied into this repo; ideas are re-expressed and cited by path in `D:/Projects/personal/goclaw` (and its research report `D:/Projects/personal/tech-research/goclaw-deep-research.md`).

| Idea | GoClaw evidence | Decision | Why |
|---|---|---|---|
| Ordered provider fallback with per-candidate cooldown | `internal/providers/model_fallback.go` | Adopt (Phase 0) | Avoids hammering a failing provider on every turn |
| Pricing cache reads and writes at their own rates | `internal/tracing/cost.go` | Adopt (Phase 0) | Cost per conversation is wrong without it once prompt caching is on |
| Atomic budget deduction | `internal/hooks/budget/budget.go` | Adopt as per-call worst-case reservation (Phase 5) | Makes the USD 0.05 cap a hard limit instead of an after-the-fact check |
| Injection guard with configurable action (log, warn, block) | `internal/agent/input_guard.go` | Adopt, default warn (Phase 5) | Customers should not be blocked for odd wording; flags feed the eval |
| Admin-reply and bot-echo tracking for takeover | `internal/channels/facebook/messenger_handler.go`, `internal/channels/facebook/facebook.go` | Adopt, matching by outbox message id instead of timing (Phase 6) | Closes the takeover-detection gap deterministically |
| Staff assignment as a takeover signal; bot-loop regression test; echo de-duplication | `internal/channels/pancake/message_handler.go`, `pancake_loop_regression_test.go`, `echo_dedup.go` | Adopt (Phase 6) | Inbox tools signal staff ownership by assignment; reply loops are a known failure |
| Inbox-tool API layout (v1 public API for messages, v2 for the conversation list) | `internal/channels/pancake/api_client.go:19-20,104` | Use as a lead, confirm against live docs (Phase 6) | Narrows an open gap; a fork's client is not an API contract |
| 24 h webhook de-duplication with periodic eviction | `internal/channels/facebook/facebook.go:27-28` | Already covered (unique inbound row; Redis TTL) | Same intent, durable store here |
| SSRF guard on outbound fetches | `internal/security/ssrf.go` | Adopt for attachment fetching (Phase 6) | Image URLs come from untrusted payloads |
| Buffered trace writer, stale-span marking, trace retention | `internal/tracing/collector.go` | Adopt (Phase 8) | Low write overhead; answers the retention gap |
| Scrubbing tool output before it reaches the model | `internal/tools/scrub.go` | Adapt: tool outputs carry masked PII only (Phase 2) | Our tools return DB rows, not secrets; the risk here is PII |
| Docker sandbox for code execution | `internal/sandbox/sandbox.go` | Reject | The bot has no code-execution or file tools |
| Multi-tier long-term memory with auto-inject by relevance | `internal/memory/auto_injector.go`, `internal/vault/search.go` | Reject | Free-text memory would become an unverified fact source; customer history comes from SQL and the conversation keeps a bounded running summary |
| Layered permission system (gateway, global, agent, channel, owner) | `internal/permissions/policy.go` | Reject the layering, keep per-tool authorization | Single-tenant bot; authorization belongs at each tool against the verified caller |
| No output-side grounding gate found in the observe stage `[speculation:derived]` (a search for grounding or validation there found nothing; absence is not proven) | `internal/pipeline/observe_stage.go` | Treat as the gap this plan fills | Typed claims plus post-check are this project's main difference |

## Risks

1. **Router misclassification and multi-intent turns**: wrong flow, poor resolution. Mitigation: multi-label intents, confidence threshold, raw-vs-rewrite disagreement check, fallback read-only general node, routing accuracy tracked in eval.
2. **Typed claims make replies stiff, or the fact screen over-rejects**: lower resolution. Mitigation: a code-owned phrase bank per register, composite claims for frequent combinations, a conversation-level register, dropping only the offending chat segment, benign warm-chat fixtures in Tier 1, owner review of golden multi-claim renders, and the avoidable-fallback and tone metrics in Tier 2.
3. **Haiku 5.5 quality on teencode and no-accent Vietnamese**: misunderstanding. Mitigation: Tier 2 subsets per writing style; Sonnet escalation for measured failure classes only.
4. **Latency has no p50 margin**: blended p50 and policy p50 breach. Mitigation: per-stage timing, parallel tool calls, prompt caching (minimum length verified), low effort on Haiku nodes, the speculative-start trial, writer-free transactional replies, batched verifier; the owner decides on any target change with measured numbers.
5. **Synthetic data too clean**: eval overstates quality. Mitigation: noise injection, in-topic hard negatives, adversarial personas, owner spot-check of 30 transcripts.
6. **Golden-set leakage or test-set tuning**: inflated retrieval scores. Mitigation: grouped splits, dev-only tuning, confidence intervals, minimum subset sizes.
7. **Meta and inbox-tool API details are partly unverified**: adapter rework. Mitigation: adapters behind one interface with recorded fixtures; Phase 6 starts with a doc verification task.
8. **Graph sprawl**: maintainability. Mitigation: one node contract, new intent equals new node registration, closed claim enum.

## Dependencies

- External: Anthropic API (owner's key in local `.env`); Postgres 16 with pgvector and `pg_trgm`; Redis; a local embedding model downloaded once; optionally a cross-encoder reranker.
- Libraries `[speculation:prior]`, versions pinned in Phase 0: fastapi, uvicorn, pydantic, pydantic-settings, langgraph, anthropic, sqlalchemy, asyncpg, alembic, pgvector (Python), redis, arq, sentence-transformers (or FlagEmbedding), httpx, structlog, typer, pytest, pytest-asyncio, hypothesis, ruff, mypy, Faker (vi_VN locale).
- Owner (audit, not authoring), about 150 items per baseline: a stratified 30-item audit of the golden set before the test split is used (Phase 3); 30-item audits for each of 3 hand-label kinds and a disagreement and leak-adjudication queue capped at 30 (Phase 7); 30 tone transcripts for judge calibration and one review of golden multi-claim renders (Phases 4 and 7); confirmation of the register pair table (Phase 4); consent before any sandbox Messenger connection, remote or push.
  Everything else (authored policy renderings and FAQ answers, the oracle, labels by construction, drafted hand labels) is implementer work inside the phases.

## Success Criteria (overall)

- [ ] Functional: the simulator completes the order, stock, size, shipping, policy, order-status, return and complaint journeys end to end; draft orders reach the staff queue with revalidated lines.
- [ ] Correctness: zero wrong prices, stock statuses, SKUs or policy terms against the code oracle across Tier 2 runs, zero fact leaks outside rendered claims; every policy answer carries verified clause citations from the right policy revision for its subject.
- [ ] Naturalness: judge tone ≥ 4 of 5 on the owner-calibrated rubric, avoidable regeneration ≤ 5% and generic fallback ≤ 3% per reply type, consistent register in every reply.
- [ ] Performance: blended p50 ≤ 3 s and p95 ≤ 8 s per bot reply at the frozen turn mix, measured through the real ingress path with the declared send profile, with per-turn-type numbers reported; average cost ≤ USD 0.01 per conversation and no conversation above USD 0.05.
- [ ] Retrieval: golden-set targets in `phase-03-rag.md` met on the held-out test split for both query paths, including no-accent, teencode and hard-negative subsets.
- [ ] Security: webhook signatures verified, tool-level authorization, log allowlist and transcript retention, injection suite (direct and indirect) passes, simulator and ops routes gated, `security-reviewer` pass with no CRITICAL or HIGH open.
- [ ] Reliability: ingress and send fault tests pass (crash before enqueue, lost send response, duplicate delivery, mid-turn message, kill switch in flight).
- [ ] Tests: business logic coverage ≥ 80%, critical paths (tools, validators, renderer, fact screen, citation checks) ≥ 90%; Tier 1 green; Tier 3 gate passes against the committed baseline.
- [ ] Ops: kill switch, takeover, budget cap and stale-index behavior demonstrated in the simulator; rollout runbook written.

## Spec elements

- acceptance: see `## Success Criteria (overall)` and each phase file's success criteria.
- io_contracts: see `## Tool contracts` here, full schemas in `phase-02-tools.md`; `InboundMessage`, `OutboundMessage` and `ChannelAdapter` in `phase-06-channels.md`; `ConversationState`, `DraftOrder`, `FactSheet` and the typed `ReplyDraft` in `phase-04-conversation-engine.md`; `PolicySnapshot`, `RetrievalResult` and embedding generations in `phase-03-rag.md`.
- integration: Anthropic Messages API through `LLMClient`; Meta Graph API Send and webhooks; inbox-tool public API; Postgres and Redis; see `## Architecture` and `## Dependencies`.
- patterns: greenfield; ports-and-adapters for LLM and channels, typed `ToolResult` with tool-level authorization, LangGraph nodes with one contract each, typed claims rendered by code, outbox for sends; conventions fixed in Phase 0 and recorded in `docs/code-standards.md` via `/docs-update`.
- edge_cases: see `## Exception handling` here and the full matrix in `phase-05-guardrails-exceptions.md`; RAG edge cases in `phase-03-rag.md`.
- gaps: 8 open items, none blocking approval; each is a verification task in its phase or an owner decision.
  - Meta webhook timeout and retry schedule not confirmed from Meta's own docs; the 24-hour window is confirmed only partly (human-agent tag is for human replies within 7 days; whether any extra message after 24 hours is allowed conflicts across sources).
  - Inbox-tool (Pancake-style) routes: GoClaw's client points to v1 for messages and v2 for the conversation list; still to be confirmed against the live docs.
  - Embedding candidates, their dimensions and CPU latency are prior knowledge until the Phase 3 bake-off.
  - Haiku 5.5 latency, minimum cacheable prompt length and Vietnamese quality are assumptions until Phases 0 and 7 measure them.
  - arq unique-job and deferral behavior for debounce not verified; Redis Streams is the fallback.
  - Brand name collision search not yet done.
  - Owner time: about 150 audit items per baseline (see Dependencies) and the register pair table to confirm.
  - Round-2 fixes have not been re-reviewed by the reviewers (the owner asked to stop after this round).

## Review Log

### Round 1 - debate (2026-11-19)
Reviewers: plan-reviewer (verification), architect (approach), Codex `gpt-6.2-sol` (verification and approach, cross-family).
39 findings (17 HIGH, 20 MEDIUM, 2 LOW) triaged into 11 auto-accept clusters, 1 debate thread and 4 single evaluations.

| ID(s) | Sev | Finding | Route | Decision | Action |
|---|---|---|---|---|---|
| agent-r1-f01, arch-r1-f01, codex-r1-f07 | HIGH | RRF score cannot drive abstention | auto_accept | accepted_fixed | Calibrated per-retriever answer decision, cite-or-abstain, hard negatives (phase-03 3.4, 3.6, 3.10) |
| agent-r1-f03, arch-r1-f02, codex-r1-f02 | HIGH | Unversioned params; three policy snapshots per turn | auto_accept | accepted_fixed | Immutable revisions with own params; one `PolicySnapshot` per turn (phase-03 3.2, phase-01, phase-02) |
| codex-r1-f01, agent-r1-f02, agent-r1-f04, arch-r1-f04, arch-r1-f03 | HIGH | Facts-only-from-tools not guaranteed; missing placeholder namespaces and tools; number words | auto_accept + debate dt-r1-01 (merged) | accepted_fixed | Typed claims rendered by code, full namespace, fact screen with Vietnamese numeral lexer, `get_shipping_quote`, chart values, independent grader (phase-04, phase-02, phase-07) |
| codex-r1-f03, agent-r1-f14, arch-r1-f05 | HIGH | Citations prove text exists, not that it applies | auto_accept | accepted_fixed | Full-clause and `depends_on` expansion, tool clause ids allowed, quote rules, guarded fallback, mandatory labels (phase-03 3.7) |
| codex-r1-f04, agent-r1-f10 | HIGH | Phase 2 and 3 circular gates | auto_accept | accepted_fixed | Ports and fakes in Phase 2, integration gate in Phase 3, criterion moved to Phase 4, owner step listed |
| codex-r1-f05, agent-r1-f07, codex-r1-f08, arch-r1-f09 | HIGH | Dimension rollback impossible; HNSW and filter semantics | auto_accept | accepted_fixed | Embedding generations with literal-dimension tables, atomic pointer, exact scan, filters before ranking (phase-03 3.4, 3.5) |
| codex-r1-f06, agent-r1-f09 | HIGH | Cache and index freshness gaps | auto_accept | accepted_fixed | `pipeline_version`, rendered-text hashes, atomic builds pinned per turn, wider cache key, fail closed (phase-03 3.8) |
| codex-r1-f09, agent-r1-f05, arch-r1-f06, arch-r1-f07, codex-r1-f10 | HIGH | Eval lacks independent gold; CI path mismatch; noise; cache fingerprint | auto_accept | accepted_fixed | Gold labels, grouped splits, dev-only tuning, CIs, recorded runtime queries, fingerprinted cache (phase-03 3.6, 3.10, phase-07) |
| codex-r1-f11, agent-r1-f08, agent-r1-f15 | HIGH | Latency span and missing stages | auto_accept | accepted_fixed | KPI span defined, rows added, per-type reporting, HTTP-path latency runs, cache minimum verified |
| codex-r1-f13, agent-r1-f12, agent-r1-f13 | HIGH | Authorization and data boundaries | auto_accept | accepted_fixed | Verified caller, tool authz, per-order lockout, log allowlist, retention, mode-gated simulator and ops (phase-02, phase-05) |
| codex-r1-f14, agent-r1-f11 | HIGH | Ingress, send and kill-switch atomicity | auto_accept | accepted_fixed | Durable inbound rows, supersede rule, fenced lock, outbox with echo reconciliation, send-time checks (phase-06) |
| codex-r1-f12 | MED | Cost cap not enforced | v1_evaluate | accepted_fixed | Worst-case reservation per call, batched verifier, separate eval ledger (phase-05) |
| codex-r1-f15 | MED | SKU count and Windows run path | v1_evaluate | accepted_fixed | SKU = variant, 250-350 SKUs; `uv run fashioncs` CLI (phase-00, phase-01) |
| agent-r1-f06 | MED | No single accent-stripping authority | v1_evaluate | accepted_fixed | Python normalizer with `đ → d`, stored columns (phase-03 3.3) |
| arch-r1-f08 | MED | No full-context baseline for a small policy corpus | v1_evaluate (approach, hybrid-minor) | accepted_fixed | Full-context arm added to the Tier 2 A/B; retrieval stays default (phase-03 3.10) |

Approach: Codex verdict keep; architect verdict hybrid-minor (additive eval arm), no switch proposed; **approach validated**, 0 escalations.
Judge follow-ups after the advisor check: the fact screen was scoped so the bot's own questions are templated `ask` segments (phase-04), leftover contradictions in phase-06 and phase-08 were removed, phases 5 and 6 were re-rated large, and every GoClaw citation was confirmed with a search in the cited file.
**Verdict Round 1**: 15 rows covering all 39 findings accepted and fixed, 0 rejected, 0 escalated. Exit: converged.
Bus-verify: see `~/.claude/artifacts/plan-review/20261119-202607-fashion-cs-chatbot-6b84/verify.json`.

### Round 2 - debate, focused follow-up requested by the owner (2026-11-19)
Focus: typed-claim naturalness and the fact screen, latency with no p50 margin and the 800 ms debounce, policy revisions and abstention, the full-context arm, owner labelling load.
32 findings (17 HIGH, 14 MEDIUM, 1 LOW) triaged into 8 clusters and 3 debate threads, all settled after one exchange.

| ID(s) | Sev | Finding | Route | Decision | Action |
|---|---|---|---|---|---|
| codex-r2-f01, arch-r2-f01, agent-r2-f01 | HIGH | Free text still carries facts: presupposing questions, unsupported offers, lexicon recall | auto_accept | accepted_fixed | All questions, offers and quick replies rendered by code; categorized VN and EN lexicon; fact-leak extractor on every Tier 2 reply (phase-04, phase-07) |
| agent-r2-f02, agent-r2-f13, codex-r2-f02 | HIGH | Screen false positives, whole-reply regeneration, quick replies, whole-reply tone | auto_accept | accepted_fixed | Accented token matching with exclusions, phrase bank, drop-segment on hit, shared regeneration budget, partial fallback, warm-chat fixtures, avoidable-fallback metric |
| agent-r2-f03, arch-r2-f04 | HIGH | Claim enum misses attributes, FAQ answers, greetings, acknowledgements | auto_accept | accepted_fixed | New claim types incl. composite claims and `knowledge_answer`; per-type Tier 1 coverage check |
| arch-r2-f02, agent-r2-f04, codex-r2-f06 | HIGH | Who writes a policy sentence; conditions and exceptions | debate dt-r2-01 (merged after x1) | accepted_fixed | Authored customer rendering per clause, typed conditions for decision-bearing clauses, verifier narrowed to applicability and fail-closed (phase-03 3.2, 3.7) |
| agent-r2-f05, arch-r2-f03, codex-r2-f05, agent-r2-f09 | HIGH | Snapshot pinned before the order is known; boundary semantics | auto_accept | accepted_fixed | `resolve_policy_context` per subject after verification, one order subject per reply, half-open Vietnam-local ranges, `window_start`, undelivered reason code |
| agent-r2-f06, codex-r2-f03, arch-r2-f07, agent-r2-f08 | HIGH | No p50 margin; mix-dependent gate; unmeasured send stage; supersede limits | debate dt-r2-02 (merged after x1) | accepted_fixed | Target kept at 3 s / 8 s; frozen mix, bursts, caches and simulated send profile; expected policy miss stated; speculative-start and writer-free trials; named deadline and lock TTL |
| codex-r2-f04 | HIGH | Superseded reply leaves a committed draft, return or handoff | debate dt-r2-03 (corroborated) | accepted_fixed | Atomic commit-point check before every write; post-commit corrections reach the ticket; handoff confirmation exempt from its own takeover (phase-06, phase-02) |
| codex-r2-f09, agent-r2-f07, arch-r2-f09, arch-r2-f05 | HIGH | No author for ~600 gold labels; oracle independence | auto_accept | accepted_fixed | Code oracle, labels by construction, implementer-drafted hand labels with owner audit, owner-only tone labels, state-conditioned expectations (phase-07) |
| codex-r2-f07, agent-r2-f10, arch-r2-f08 | HIGH | Golden-set subsets too small for the gates | auto_accept | accepted_fixed | 160 hard negatives and 160 off-topic base queries, base-only counts, cluster bootstrap, k-of-N gates, test split in tagged runs only (phase-03 3.6, 3.10) |
| codex-r2-f08, agent-r2-f11, arch-r2-f10 | MED | Full-context arm not fair or decidable | v1_evaluate | accepted_fixed | Paired inputs, pre-registered 2-point margin; non-inferior adopts full context, inconclusive keeps retrieval; flagged rollout contract |
| arch-r2-f06, agent-r2-f12 | MED | Mixed address forms; stacked sentences | auto_accept | accepted_fixed | Conversation-level register, composite claims, emoji allowlist, owner-reviewed golden renders |

Approach: Codex keep, architect keep (inline placeholders, paraphrase with round-trip checks and JSON slots considered and rejected because they leave the subject, negation or wording outside code); **approach validated**, 0 escalations.
Judge follow-ups after the advisor check: the handoff write is no longer gated on new messages (a customer who keeps typing still reaches staff), phase-03 now separates the dev-split CI gate from the tagged test-split run, leak-extractor hits count only after adjudication, the four new exception rows were added to the phase-05 matrix, phase 1 was re-rated large, the register became a pronoun pair table for the owner to confirm, three sample rendered replies were added to phase-04, and the owner's adjudication queue was capped.
**Verdict Round 2**: 11 rows covering all 32 findings accepted and fixed, 0 rejected, 0 escalated. Exit: converged. The fixes themselves were not re-reviewed.
Bus-verify: see `~/.claude/artifacts/plan-review/20261119-211341-fashion-cs-chatbot-r2-6182/verify.json`.

## Artifacts

- plan_lint_json: plans/261119-k7q2-fashion-cs-chatbot/plan-lint.json
