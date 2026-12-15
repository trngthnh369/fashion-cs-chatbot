# Brief: production-grade customer-care chatbot for a fashion brand (portfolio)

Owner: Thinh.
Purpose: a public portfolio project that shows a customer-care chatbot built to production standard: architecture, tool calling, exception handling, evaluation, cost and latency.
It is NOT deployed to any real fanpage; it runs against a simulator and a sandbox Messenger page at most.
Target roles: AI Engineer / Backend Engineer - LLM (Python, FastAPI, LangChain or LangGraph, RAG, MCP, structured output).

## Brand and data
- A fictional mid-range fashion brand (make up the name; no real brand, no employer names, no real customers).
- 100% synthetic data: catalog (~200-400 SKUs with size and color variants), stock by size and by store (several stores + online warehouse), prices and promotions, size charts, return and exchange policy, FAQ, customers and order history, and conversation scenarios.
- Vietnamese-first conversations (customers write informal Vietnamese, no accents, teencode, mixed English), with some English.

## Business goals (owner-confirmed)
1. Orders from conversations: the bot collects product code, size, color, name, phone, address, checks stock, and hands a draft order to a human to confirm (it does not write orders into a sales system).
2. Share of customer-care volume handled by AI without a human (target a measurable resolution rate).
3. Correct information: never a wrong price, stock level, policy or SKU; every such fact comes from a tool, and the bot self-checks SKU and stock before it confirms anything.
4. Retention and after-sales: returning-customer recognition, order status, exchanges and returns, care after purchase.
5. Upsell and cross-sell that fits the customer (size, matching items, current promotions) without being pushy.
6. Cost and speed: the cheapest model mix that meets quality; deterministic code where a model is not needed; caching; a reply latency target for Messenger (p50 / p95 decided in brainstorm).

## Lessons from real-world bots to design for (generic, no source names)
- Known failure modes of fanpage bots: no stock lookup by store, no order-status lookup, closing an order on the wrong SKU because nothing checked SKU and stock, customers who send only an image with no text.
- High-value customers (many past orders) should go to a human.
- A continuous improvement loop: collect recurring errors daily, review, update knowledge and tests.

## What the brainstorm and plan must decide
- Architecture: single agent with tools vs router + specialist flows vs state machine with LLM steps; compare on quality, simplicity, robustness, scalability, maintainability.
- Tools and contracts: product search, stock by size/store, price and promotion, draft order + handoff, order status, customer history, policy lookup, handoff to staff; which answers may come only from tools.
- Knowledge: structured lookup vs RAG for catalog, size chart, policy, FAQ.
- Exceptions: out of stock, unclear size, complaints, returns, image-only messages, prompt injection, off-topic, abuse, API or model failure, timeouts, rate limits; human handoff and takeover.
- Guardrails: PII handling, no invented facts, no promises outside policy, Meta 24-hour messaging window rules.
- Channel: a Messenger webhook adapter (Meta Graph API) and an inbox-tool adapter interface (for tools like Pancake), both behind one interface; a local chat simulator for demos.
- Evaluation: a synthetic conversation test set with LLM-simulated customers, metrics (resolution rate, information correctness, order capture rate, handoff rate, latency, cost per conversation), regression gate in CI.
- Observability, cost tracking, kill switch, and a short rollout section describing how it would go live (shadow, staff-assist, one page, wider) even though this repo stops before that.

## Hard rules
- No employer code, data, names, internal docs or meeting content; nothing from any external or employer workspace is copied in.
- No secrets in the repo; keys only in a local .env; never print key values.
- Do not create a remote, push, or connect to any real Facebook page without asking the owner.
- Process: /brainstorm with the owner first (batched questions), then /plan, then /plan-review if he asks; stop for approval before any /cook.
