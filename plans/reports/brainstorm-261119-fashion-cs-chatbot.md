# Brainstorm: fashion customer-care chatbot (portfolio)

Date: 2026-11-19.
Input: `BRIEF.md` (commit 18faae1), which is the spec.
Status: **waiting for owner approval** of the five decisions in section 2.
No `/plan` and no product code until the owner answers.

## 0. Procedure notes

- Step 0 (docs context) skipped: the repo has no `docs/` and no `CLAUDE.md` yet; `/docs-init` belongs after the plan is approved.
- Step 0.5 (worth building?) skipped: the build decision, goals and KPIs are already owner-confirmed in `BRIEF.md`.
- Questions are batched in one block (section 2) as the dispatch requested, each with a recommended answer first.
- Claims I could not verify from this machine are tagged `[speculation:prior]` and become verification items in the plan.

## 1. Problem restated (from BRIEF.md, no new scope)

A Vietnamese-first customer-care bot for a fictional mid-range fashion brand, running on 100% synthetic data, never deployed to a real page.
It must answer product, stock, price, policy and order-status questions, collect a draft order and hand it to a human, and handle after-sales.
The discriminating constraint is correctness: price, stock, SKU and policy facts may come only from tools, and SKU plus stock must be re-checked by code before anything is confirmed.
Secondary constraints: cost per conversation, Messenger latency, two channel adapters behind one interface, a measurable eval with a regression gate.

## 2. Batched questions for the owner (answer all five in one reply)

Each question lists the recommended option first.
"Approve all recommended" is a valid answer.

### Q1. Brand concept

| Option | Description |
|---|---|
| **A (recommended)** | Unisex smart-casual brand: office wear plus weekend basics, men and women, about 300 SKUs over 8-10 categories, 3 stores (2 in Ho Chi Minh City, 1 in Hanoi) plus 1 online warehouse. |
| B | Womenswear only (dresses, blouses, office sets), about 250 SKUs, same store layout. |
| C | Menswear only (shirts, trousers, polos), about 200 SKUs. |

Why A: two size systems (men and women) and outfit pairing make the size advisor and cross-sell more interesting to demo, and the catalog stays small enough to synthesize well.
Name candidates (invented, **not yet checked** against real brands or trademarks; the plan includes a collision search before the name is used anywhere public): "Lanh Studio", "Nhip Basics", "Song Wear".
The owner can also supply a name.

### Q2. Stack and LLM provider

Fixed by the brief: Python, FastAPI, LangGraph, Pydantic structured output.

| Option | Description |
|---|---|
| **A (recommended)** | Anthropic as primary through a thin `LLMClient` port in our code. Start every LLM node on `claude-haiku-5-5` (router, extraction, reply writing), escalate a turn to `claude-sonnet-5-5` only on measured failure classes (complaints, multi-intent, long context). One optional second provider behind the same port as an outage fallback, chosen by the owner. |
| B | Single model for everything (`claude-sonnet-5-5` at low effort), no tiering. Simpler, one cache namespace, higher cost per turn. |
| C | Provider-agnostic from day one via a gateway library (LiteLLM-style), primary chosen per node by config. More flexibility, one more dependency and more surface to test. |

Reference prices (Anthropic first-party, from the skill's model table cached 2026-11-03, per million tokens input / output): Haiku 5.5 $0.10 / $0.50, Sonnet 5.5 $2 / $10, Opus 5.5 $4 / $20.
That is a 20x gap between Haiku 5.5 and Sonnet 5.5, so tiering is worth it only if Haiku holds quality on Vietnamese teencode; the eval decides, not the price table.
Supporting infrastructure in A: Postgres (catalog, stock, orders, customers, conversations) with pgvector for the policy and FAQ retrieval, Redis for dedupe, per-conversation lock, debounce and rate limits, all in `docker compose`.
Sub-choice the owner may override: SQLite plus in-process stores for a zero-infra demo (simpler to run, weaker production story).
Embeddings for Vietnamese text: a multilingual embedding model, choice deferred to the plan with a small retrieval eval `[speculation:prior]`.

### Q3. Latency and cost targets

Latency is measured from webhook receipt to the Send API call returning, per bot reply, excluding human handoff turns.
A `typing_on` sender action goes out within 1 second of receipt in every option.

| Option | p50 | p95 | Cost budget (average per conversation, measured) | Hard cap per conversation |
|---|---|---|---|---|
| **A (recommended)** | ≤ 3 s | ≤ 8 s | ≤ USD 0.01 | USD 0.05, then hand off to staff |
| B (tight) | ≤ 2 s | ≤ 5 s | ≤ USD 0.005 | USD 0.03 |
| C (relaxed) | ≤ 5 s | ≤ 12 s | ≤ USD 0.03 | USD 0.10 |

The cost numbers are budgets the eval measures from token usage logs, not figures derived from remembered prices.
The webhook returns 200 immediately and processes asynchronously, because Meta retries slow webhook deliveries `[speculation:prior]`: the exact timeout is a plan verification item.
A deliberate 1-1.5 s debounce window (customers often send 2-4 short messages in a row) counts inside the latency budget.

### Q4. Architecture

Recommended: **D, deterministic controller with LLM steps** (full comparison in section 3).
Options: A single agent with tools, B router plus specialist agents, C pure state machine, D hybrid controller, E multi-agent supervisor.

### Q5. Evaluation approach and CI gate

The real fork: the repo holds no secrets and has no remote, so a CI job cannot call a real model unless the owner later adds a key to the CI provider.

| Option | Description |
|---|---|
| **A (recommended)** | Three tiers. Tier 1 (CI, no key): unit and contract tests for tools and validators, plus scripted multi-turn scenarios run against a fake LLM and recorded replays, asserting tool calls, extracted slots and the fact check. Tier 2 (local, real model, owner-triggered): LLM-simulated customers with personas over about 150-200 synthetic scenarios, deterministic graders for facts and order capture, an LLM judge only for tone and resolution. Tier 3: the regression gate compares Tier 2 metrics against a committed baseline report and fails on drops beyond a set tolerance. |
| B | Tier 1 only (deterministic, no simulated customers). Cheapest and fully reproducible, but cannot show resolution rate or tone. |
| C | Real-model evals in CI with a key in CI secrets. Most realistic gate, needs a remote and a secret, which the brief forbids without asking. |

Metrics in every option: resolution rate without a human, information correctness (zero tolerance on price, stock, SKU, policy), order capture rate, handoff rate and handoff correctness, p50/p95 latency, cost per conversation.

### Assumed defaults (override only if wrong)

- **Image-only messages**: a vision-capable model describes the image, the bot searches candidates by attributes, shows at most 3 options and always asks the customer to confirm the SKU; with no confident match it asks for the product code or hands off. Synthetic catalog images are out of scope for v1, so the vision path is tested with a small set of generated or public-domain sample images.
- **Demo surface**: a local web chat simulator with a side panel showing the trace (route, tool calls, facts, cost, latency), plus a CLI runner for evals.
- **Inbox-tool adapter**: an interface plus a fake implementation; the Pancake-style adapter is written against its public API docs only after the plan verifies them `[speculation:prior]`.
- **Messenger adapter**: built against a sandbox test page only, connected only after the owner says so.
- **High-value customers**: more than N past orders or lifetime value above a threshold route to staff after the bot greets and collects the request.
- **Repo language**: code, docs and README in English; bot replies and synthetic conversations in Vietnamese with some English.

## 3. Architecture options

### A. Single agent with tools (ReAct)

One LLM with the full tool list and a long system prompt decides every step.
- Pros: least code; handles free-form and topic switches naturally; easy to demo; fastest path to a working bot.
- Cons: nothing forces the stock check before confirming an order, the model decides; the prompt grows with every rule; one model tier for every turn, so cost is high or quality is low; failures are hard to localize in eval; tool-choice errors grow with the tool count.
- Choose when: a prototype or a low-stakes FAQ bot.
- Complexity: small.

### B. Router plus specialist agents

A classifier picks an intent, then a specialist agent with a scoped tool set and prompt handles the turn.
- Pros: smaller prompts and tool sets per specialist; per-intent eval; cheap model for routing; specialists evolve independently.
- Cons: each specialist is still a free agent, so the stock self-check is still model-dependent; misroutes and topic switches mid-conversation need extra handling; shared state (draft order, customer profile) must be designed anyway.
- Choose when: intents are clearly separable and correctness is not mission-critical.
- Complexity: medium.

### C. Pure state machine with LLM for parsing only

Code owns every state and transition; the LLM only extracts slots and paraphrases templates.
- Pros: maximal determinism and testability; cheapest per turn; facts can never be invented.
- Cons: brittle against informal Vietnamese, multi-intent messages and topic switches; the state count explodes for after-sales and complaints; replies feel robotic, which hurts resolution rate; every new behavior is new code.
- Choose when: a narrow transactional flow only (for example order capture alone).
- Complexity: medium, growing to large as flows are added.

### D. Hybrid: deterministic controller with LLM steps (recommended)

A LangGraph graph where code owns control and correctness, and the LLM is used where language is the problem.
1. Ingress: the channel adapter normalizes to one `InboundMessage`; dedupe by message id; per-conversation lock; debounce bursts.
2. Pre-guards in code: kill switch, human takeover active (bot stays silent), abuse and prompt-injection heuristics, high-value customer flag, 24-hour window state.
3. Understand: one structured-output call returns intents (multi-label), entities (product code, size, color, height and weight, name, phone, address), sentiment and language.
4. Route in code from the structured result and conversation state: product info, stock, size advice, order capture, order status, return and exchange, policy and FAQ, complaint, off-topic.
5. Flow nodes: deterministic tool calls when entities are sufficient; a scoped, read-only tool loop only for ambiguous product search. Order capture is a typed `DraftOrder` state with code validators (SKU and variant exist, stock above zero at the chosen location, Vietnamese phone format, address completeness) before a confirmation summary.
6. Respond: the LLM writes the reply from a `FactSheet` built by code. Facts are referenced as placeholders (for example `{{price:SKU}}`) that code renders, so the model never types a price, stock count or SKU; a post-check rejects any leftover number or code not in the fact sheet, regenerates once, then falls back to a template.
7. Egress: send through the adapter; write the trace, token usage and cost.
- Pros: correctness rules are enforced by code, not by the prompt; cheap model on most nodes, escalation only where measured; every node is testable on its own; failures localize to a node in eval; new intents are new flow nodes behind the same contracts.
- Cons: more moving parts than A or B; router errors need a fallback path; the placeholder renderer and fact check need careful design so they do not make replies stiff.
- Choose when: correctness and measurability matter more than the smallest codebase, which is exactly the brief.
- Complexity: medium (about 7 graph stages, 8-9 tools, 2 adapters, 1 validator).

### E. Multi-agent supervisor

A supervisor LLM delegates to sub-agents that talk to each other.
- Pros: flexible for open-ended work; impressive diagrams.
- Cons: several LLM calls per turn breaks the latency and cost targets; nondeterministic and hard to eval; correctness still prompt-dependent; overkill for a CS bot.
- Choose when: long, open-ended research tasks, not chat support.
- Complexity: large.

Also considered and rejected: a hosted agent runtime (Anthropic Managed Agents).
It removes the loop code, but the portfolio's point is to show the orchestration, the guards and the eval in our own code, the brief names LangGraph, and a per-session hosted container is the wrong cost shape for short chat turns.

## 4. Trade-off table

Rating: ++ strong, + good, 0 neutral, - weak, -- poor.

| Approach | Quality (incl. fact correctness) | Simplicity | Robustness | Scalability | Long-term maintainability |
|---|---|---|---|---|---|
| A. Single agent | - (stock check is optional to the model) | ++ | - | 0 (cost grows with prompt) | - (one prompt holds every rule) |
| B. Router + specialists | 0 | + | 0 | + | + |
| C. Pure state machine | 0 (facts ++, conversation --) | 0 | + | - (states explode) | - |
| **D. Hybrid controller** | **++** | 0 | **++** | **+** | **++** |
| E. Multi-agent supervisor | 0 | -- | - | -- (calls per turn) | -- |

## 5. Recommendation

- **Choice: D, hybrid deterministic controller with LLM steps.** It is the only option where "facts only from tools" and "SKU plus stock re-checked before confirming" are enforced by code paths rather than by prompt wording, which is the brief's hardest constraint and the clearest portfolio signal.
- **Knowledge split**: structured lookup (SQL) for catalog, variants, stock by store, prices, promotions, orders and customers; a deterministic size recommender over the size chart tables; retrieval (hybrid keyword plus vector, clause ids cited) only for policy prose and FAQ. RAG never answers a price, stock or SKU question.
- **Rejected**: A (correctness depends on the model choosing to call tools), C (breaks on informal Vietnamese and topic switches), E (latency and cost), B (a subset of D without the code-enforced checks; D keeps its useful part, the routing).

### Biggest risks of D

1. **Router misclassification and multi-intent turns.** Mitigation: multi-label intents, a confidence threshold, a fallback general node with read-only tools, and routing accuracy as an eval metric.
2. **Fact placeholders make replies stiff, or the post-check rejects valid replies.** Mitigation: placeholders only for price, stock, SKU, dates and policy numbers; measure the false-reject rate in Tier 2 eval.
3. **Graph sprawl over time.** Mitigation: every flow node implements one contract (input state, tools allowed, output state), and a new intent is a new node registration, not a graph rewrite.

### Items the plan must verify before relying on them

- Meta Messenger: the 24-hour standard messaging window, the message tags allowed outside it (for example a human-agent tag), webhook retry and timeout behavior, the sender-action API, and handover between bot and inbox apps `[speculation:prior]`.
- Pancake-style inbox tools: public API shape for reading conversations, sending replies and assigning to staff `[speculation:prior]`.
- Haiku 5.5 quality on Vietnamese teencode and no-accent text: measured in Tier 2 before the tiering decision is final.
- Brand name collision search before the name appears anywhere public.

## 6. Next step

After the owner answers section 2: run `/plan plans/reports/brainstorm-261119-fashion-cs-chatbot.md` covering phases, tool contracts, exception handling, eval and rollout (shadow, staff-assist, one page, wider), then stop for plan approval.
Before `/plan`, run `/docs-init --light` so the plan has a docs layer to anchor to.
