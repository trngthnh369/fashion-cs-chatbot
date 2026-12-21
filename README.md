# fashion-cs-chatbot

**A Vietnamese-first customer-care chatbot for Facebook Messenger that never lets the model state a price, stock level or policy itself**, built on fully synthetic brand data (*Lanh Studio*).

> **Portfolio & Synthetic Data Notice:** Every brand, store, product, customer, order, phone number, and address in this repository is synthetic. It has never been connected to a real Facebook Page or production sales system.

**[Watch the demo replay](https://trngthnh369.github.io/fashion-cs-chatbot/)**: four customer journeys recorded from the real webhook, queue and outbox, with English glosses.

[![Demo replay](docs/demo-replay.png)](https://trngthnh369.github.io/fashion-cs-chatbot/)

---

## Architecture at a Glance

Most LLM chatbots fail in e-commerce support by letting the model paraphrase prices, invent stock levels, or skip policy exceptions. `fashion-cs-chatbot` keeps the LLM away from facts:

- **One structured understanding call per turn** extracts intents, entities, sentiment, and code-checked Vietnamese query normalizations (accent restoration, teencode expansion, and one-edit typo repair).
- **A deterministic LangGraph controller** routes the turn, executes **15 authorized typed tools** (SQL facts + hybrid `pgvector`/FTS retrieval), and builds typed claims.
- **Code renders every factual statement** (price, promotion, stock, SKU, size chart, shipping fee, order status, and policy clauses with `depends_on` exceptions).
- **Post-checks fail closed** via a Vietnamese/English fact-leak lexicon and clause-applicability verifier before any message enters the transactional outbox.

```mermaid
flowchart LR
  IN["Messenger Webhook / Offline Demo"] --> VER["Verify HMAC + Durable Inbound Queue"]
  VER --> DEB["Burst Debounce + Lease Fence"]
  DEB --> PRE["Pre-Guards (Kill Switch, Takeover, Abuse, VIP, 24h, Cap)"]
  PRE --> UND["Understand (1 Structured LLM Call + VN Normalization)"]
  UND --> RTR["Deterministic LangGraph Router"]
  RTR --> TLS["Flow Nodes & 15 Typed Tools (SQL Facts + Hybrid RAG)"]
  TLS --> RND["Typed Claims & Code Renderer"]
  RND --> CHK["Post-Check (Fact-Leak Lexicon + Clause Applicability)"]
  CHK --> OUT["Transactional Outbox (Send-Time Re-Check + Echo Reconcile)"]
  OUT --> EXT["Meta Graph API / FakeGraph"]
  TLS -. "Handoff / Defect / Escalation" .-> STF["Staff Tickets & Alerts"]
```

## Key Engineering Highlights

- **Code-Rendered Facts & Independent Code Oracle:** Every factual claim comes from `ToolResult` outputs and authored templates, checked by a separate code oracle (`src/fashioncs/eval/oracle/`) that shares zero implementation code with the tools, plus a sentence-level fact-leak scanner (`src/fashioncs/eval/rendering.py`).
- **Temporal Policy Snapshots & `depends_on` Closure:** Policies are versioned as immutable revisions (`knowledge/policy/`) with parameterized slots (`{{param:...}}`). Order questions pin the policy snapshot active on the Vietnam-local order date, and retrieved clauses automatically expand their required exception clauses (`depends_on`).
- **Vietnamese-Native Hybrid Retrieval:** Combines Postgres FTS (`tsvector` over `đ → d` folded text), `pg_trgm`, and exact `pgvector` cosine similarity (`bge-m3` int8 generations) with calibrated per-retriever answer/clarify/abstain gates, plus code-verified NFC syllable typo repair (`src/fashioncs/knowledge/spelling.py`).
- **Production Messenger Reliability & Guardrails:** Raw-body `X-Hub-Signature-256` verification, durable Postgres inbound queue with claim-token fencing, outbox echo reconciliation for deterministic staff-takeover detection, worst-case `$0.05`/conversation budget reservation, allowlisted JSON logging (`obs/logging.py`), and dry-run/apply PII retention jobs.

---

## Verified Test & Evaluation Results

### Freshly Executed Checks (Keyless, Local Working Tree)

| Check | Command | Result | Notes / Scope |
|---|---|---|---|
| **Lint & Format** | `uv run fashioncs lint` | **PASS** | `ruff check .` (0 issues); `ruff format --check .` (321 files formatted) |
| **Static Typing** | `uv run fashioncs typecheck` | **PASS** | `mypy --strict src` (0 issues across 163 source files) |
| **Full Test Suite (Unit + Integration)** | `uv run fashioncs test -q` | **1,988 passed, 0 failed, 0 skipped** | Fresh run (`813.79s`, 2026-12-19) with live Docker Postgres 16 + `pgvector` and Redis 7 (`b-9a63cb490de2f86acc5c` index published in `dev` mode with `--skip-gate` for tracked `typo.kb_mrr` known gap) |
| **Applicability Mutants** | `uv run fashioncs eval applicability` | **PASS** | `0/49` false-accept (95% upper bound `6.1%`), `0/108` false-reject (`0.0%`); 28 prose-only conditions in 14 clauses reported unchecked |

### Committed Evaluation Artifacts (Tier 1 & Retrieval Dev Gate)

> *Note:* The Tier 1 scenario report below is the committed artifact in [`eval/reports/`](eval/reports/). The retrieval `dev` gate (cache) and applicability mutant check were freshly re-executed against the local Postgres + Redis stack on 2026-12-20 and matched these metrics (`kb recall@5 0.919`, `MRR 0.765`, `product recall@5 0.956`, `0/49` false-accept, `0/108` false-reject).

- **Tier 1 Scripted Controller Evaluation** ([`eval/reports/tier1-2026-11-25.md`](eval/reports/tier1-2026-11-25.md), code/plan `d0d4c76`):
  - **25 / 25** scenarios passed (**100.0%**) across 24 families (`FakeLLM` scripted model, testing controller/tools/rendering).
  - **0** correctness violations, **0** fact-bearing spans outside claims, **0** wrong-SKU drafts.
  - **2 / 2** `must_fail` grader self-checks rejected as expected.
- **Hybrid Retrieval Gate (`dev` split, committed `g1` cache)** ([`eval/reports/retrieval-g1-dev.json`](eval/reports/retrieval-g1-dev.json)):
  - **Accented:** KB Recall@5 `0.9195`, KB MRR `0.7653`, Product Recall@5 `0.9556`, Off-topic Wrong `0.0%`.
  - **Teencode:** KB Recall@5 `0.8814`, KB MRR `0.7343`, Product Recall@5 `0.9556`, Off-topic Wrong `0.0%`.
  - **Typo:** KB Recall@5 `0.9025`, KB MRR `0.7449` *(1 owner-approved open known gap below `0.75` threshold; tracked in [`eval/known_gaps.yaml`](eval/known_gaps.yaml))*, Product Recall@5 `0.9778`.
  - **No-Accent (deterministic floor):** KB Recall@5 `0.5975`, KB MRR `0.4237` (end-to-end restoration is gated by keyed `eval e2e --yes`).
- **Owner-Keyed Tier 2 (Not Yet Measured):** Real-model end-to-end rates (`eval local --yes`, est. `$2.45` for 456 conversations, hard cap `$4.90`), HTTP-path p50/p95 latency (`eval latency --yes`), prompt-cache smoke (`eval cache-smoke --yes`), and calibrated LLM judge tone await Anthropic API credit top-up (`invalid_request_error: credit balance too low` on 2026-12-19).

---

## 30-Second Offline Demo Quickstart

Run four scripted customer-care journeys end-to-end through the real Messenger webhook handler, queue worker, LangGraph controller, and outbox sender — **no API keys, no network calls**:

```sh
uv sync
uv run fashioncs up      # Starts Postgres 16 + pgvector and Redis 7 on 127.0.0.1
uv run fashioncs demo    # Isolated `fashioncs_demo` DB; ~21-29 s after first seed
```

Only the external edges are stand-ins (`FakeGraph` replaces Meta Graph API, `FakeLLM` serves scripted understanding outputs, keyword fakes replace indexed retrieval); every reply is rendered by production engine code:

1. **Order status with verification:** A non-owner is asked for the phone number's last 4 digits before receiving order status (with per-requester and per-order failure budgets).
2. **Order capture:** Product, size, contact collection, code-rendered confirmation, and plain `"ok"` conversion into a validated draft order + staff ticket.
3. **Complaint handling:** Empathetic template reply, high-priority staff ticket + alert, and immediate bot step-back.
4. **Staff takeover & release:** A staff echo from Page Inbox silences the bot deterministically until explicit `staff release`, after which the bot resumes.

---

## Development & Evaluation CLI

### Keyless Development & CI

```sh
uv run fashioncs up                         # Start local Postgres + Redis (127.0.0.1)
uv run fashioncs migrate                    # Run Alembic migrations (0001..0020)
uv run fashioncs seed                       # Seed deterministic synthetic world
uv run fashioncs index --encoder cache      # Build & publish retrieval index from cache
uv run fashioncs test                       # Run pytest suite (integration skips if stack down)
uv run fashioncs lint                       # ruff check + ruff format --check
uv run fashioncs typecheck                  # mypy --strict src
uv run fashioncs eval applicability         # Mutant check on policy clause selection
uv run fashioncs eval ci                    # CI=1 full pytest + retrieval gate + ratchet
uv run fashioncs eval report                # Emit eval/reports/tier1-<date>.{md,json}
uv run fashioncs eval digest --report eval/reports/tier1-<date>.json
```

### Owner-Triggered Keyed Evaluation (Requires `.env` API Key)

```sh
uv run fashioncs eval local --yes           # Tier 2 simulated customers (prints cost est. first)
uv run fashioncs eval latency --yes         # HTTP ingress-to-outbox latency under frozen protocol
uv run fashioncs eval cache-smoke --yes     # Verify prompt cache reads across prompt nodes
uv run fashioncs eval transcripts --yes     # Export simulated transcripts for judge calibration
uv run fashioncs eval gate --run <report.json>  # Tier 3 regression gate vs committed baseline
```

---

## Documentation & Project Map

- **Architecture & Module Map:** [`docs/codebase-summary.md`](docs/codebase-summary.md)
- **Production Rollout Runbook (Stage 0-3 & Incident Rules):** [`docs/rollout.md`](docs/rollout.md)
- **Coding Standards & Dev Environment:** [`docs/code-standards.md`](docs/code-standards.md), [`docs/dev-environment.md`](docs/dev-environment.md), [`docs/library-notes.md`](docs/library-notes.md)
- **LLM Judge Calibration Guide:** [`eval/judge/README.md`](eval/judge/README.md)
- **Design Plans & RAG Research:** [`plans/261119-k7q2-fashion-cs-chatbot/`](plans/261119-k7q2-fashion-cs-chatbot/), [`docs/research/protonx-rag-2026-12.md`](docs/research/protonx-rag-2026-12.md)
- **License:** [`LICENSE`](LICENSE) (MIT)

## Known Gaps & Scope Boundaries

- **Retrieval open gap:** `typo.kb_mrr` is `0.7449` against a `0.75` threshold (explicitly ratcheted in [`eval/known_gaps.yaml`](eval/known_gaps.yaml); `eval retrieval` stays strict).
- **Prose-only policy conditions:** `28` prose-only conditions across `14` clauses (beside `28` typed comparisons) are reported as `unchecked` by code rather than marked applicable (`src/fashioncs/engine/applicability.py`).
- **Pre-deployment boundary:** [`docs/rollout.md`](docs/rollout.md) documents the 4-stage rollout and Phase 8 ops roadmap; `fashioncs run` requires owner credentials, live ONNX encoder, and an ASGI server behind HTTPS before any live traffic.
