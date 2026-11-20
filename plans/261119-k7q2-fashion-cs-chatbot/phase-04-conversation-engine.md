---
phase_id: phase-04-conversation-engine
status: in_progress
effort: large
---

# Phase 4: Conversation engine (LangGraph, option D)

## Goal

A graph where code owns control flow and correctness, the LLM understands and plans the reply, and **every fact, offer and policy statement the customer sees is rendered by code** from tool results and authored texts; the model's own words carry no facts, and replies still read as warm, natural Vietnamese in one consistent register.

## State contracts

- `ConversationState`: conversation_id, verified caller, channel, customer (from `get_customer`, masked), history window (last N turns plus a running summary), active_flow, `DraftOrder` with a version number, pending_question, takeover flag, cost_so_far and cost reserved, turn_count, language, **register**, window_expires_at, the turn's inbound high-water mark, and the turn's pinned `build_id` and `generation_id`.
- **Register**: a pronoun **pair** plus particles and an emoji allowlist, chosen by code and passed to both templates and the writer; `post_check` rejects free text whose address terms disagree with it.
  Proposed pair table (owner to confirm, it is a brand decision): default `mình / bạn`; when the customer calls themselves "anh" or "chị" ("chị hỏi chút", "anh lấy"), the pair moves together to `em / anh` or `em / chị`, as Vietnamese shop staff usually do; the bot never calls a customer "em".
- `Understanding` (structured output of the understand node): `intents: [{name, confidence}]` (multi-label), `entities: {product_codes, style_refs, size, color, height_cm, weight_kg, fit_pref, name, phone, address, order_id, phone_last4, quantity, negations, dates}`, `normalized_query`, `sentiment`, `language`, `address_form`, `injection_suspected`, `image_present`.
- `DraftOrder`: lines `[{sku, qty, confirmed: bool}]`, customer name, phone, address, delivery method, note, `validation: {sku_ok, stock_ok, phone_ok, address_ok, shipping_ok}`, `confirmed_by_customer`, `version`.
- `PolicyContext` (per policy subject, not per turn): `{subject: general | order:<id>, snapshot_id, as_of}`; general subjects use today, order subjects use the verified order's revision-selection date (Phase 3 3.2).
- `FactSheet`: typed facts with `source`, `as_of`, bound entity; namespaces: `price:SKU` (with promo label and `valid_until`), `stock:SKU@LOC` (status only), `product:STYLE.{name,material,fit,care}`, `variant:SKU.{size,color}`, `size:STYLE.reco`, `chart:STYLE.SIZE.<measure>`, `shipping:QUOTE.{fee,lead_time}`, `order:ID.{status,eta,timeline}`, `store:ID.{address,hours,phone}`, `draft:ID.{lines,total}`, `request:ID`, `ticket:ID`, `customer:{tier,order_count,last_order_at}`, `param:<name>@<snapshot_id>`, `policy:<clause_id>@<snapshot_id>`, `knowledge:<chunk_id>@<build_id>`, `entity:<field>` (values the customer gave, such as height, echoed back).
- `ReplyDraft`: ordered segments, each one of
  - `chat_template {phrase_id}`: greetings, thanks, acknowledgements, closings and empathy lines from a code-owned phrase bank written in each register (for example "Dạ {addr} chờ {self} xíu nha", "Tiếc quá ạ"); never screened, because the text is vetted;
  - `chat {text}`: short free transitions and empathy the phrase bank does not cover; screened (below) and **dropped** on a hit;
  - `ask {ask_type, ...}`: the bot's questions, all rendered by code: `ask_slot` (missing size, height, address, order id), `ask_choice` (options from an enum or bound `FactSheet` entries, for example "đổi hay trả", sizes in stock), `confirm` (the draft summary), `ask_condition` (a missing policy condition such as "hàng đã qua sử dụng chưa"), `which_order`;
  - `offer {action}`: an offer of a next step, only from the actions the current flow can actually fulfil (`send_size_chart`, `show_alternatives`, `notify_staff`, `create_draft`); free-text offers such as "giữ hàng cho bạn" do not exist;
  - `claim {claim_type, bindings, refs}`: `claim_type` from a closed enum, rendered by code templates (several phrasings per type and register):
    - single facts: `price_of`, `stock_status`, `variant_options`, `product_attribute`, `size_recommendation`, `chart_values`, `shipping_quote`, `order_status`, `store_info`, `draft_summary`, `request_ack` (request, ticket or draft id), `customer_greeting` (returning-customer recognition), `recommendation`, `comparison` (computed by code, for example which of two variants is cheaper);
    - composite: `product_offer` (one variant's stock status, price and promotion in one sentence), `size_with_chart` (recommended size with its measurements), `alternatives` (other in-stock sizes or colors);
    - knowledge: `knowledge_answer` renders the **authored answer text** of a FAQ entry or guide section, with its ref;
    - policy: `policy_rule` renders the **authored customer rendering** of a clause from its revision (Phase 3 3.2) with param slots filled from the subject's snapshot; `return_eligibility` renders the eligibility tool's outcome with its clause;
    - restock dates and bundle pricing have no claim type: those questions route to `ask` or a handoff.
- **Quick replies** are derived by code from the current `ask_choice` or `confirm` options plus a closed list of intent labels; the model never writes them.

## Nodes

1. `load_state`: persisted state (Postgres checkpointer), verified caller, register, customer lookup on the first turn; pins `build_id` and `generation_id` for the turn; records the inbound high-water mark.
2. `understand`: one Haiku structured call (effort low; thinking setting decided by measurement in Phase 7 per the claude-api skill rules for Haiku 5.5); image present means a vision description is requested in the same call.
3. `route` (code): maps intents plus state to a flow; low confidence, conflicting intents or raw-vs-rewrite disagreement produce a clarifying `ask`; at most two intents handled per reply, the rest asked about.
4. `resolve_policy_context` (code, after `route` and after any order in the message is verified): builds one `PolicyContext` per policy subject; at most one order-scoped subject per reply, otherwise a `which_order` ask; retrieval, eligibility, rendering and verification for a subject all use its snapshot.
5. Flow nodes (one contract each: input state, allowed tools, output state, `FactSheet` entries):
   `product_info`, `stock_check`, `size_advice`, `order_capture`, `order_status`, `return_exchange`, `policy_faq`, `complaint`, `smalltalk_offtopic`, `general_fallback` (scoped read-only tool loop: `search_products`, `get_product`, `lookup_policy`, max 3 tool calls, its own turn type in latency reports).
6. `order_capture` slot filling: asks only for missing fields, one or two at a time; validators in code (SKU and variant exist, stock status in stock at the fulfilling location, Vietnamese mobile phone format, address has street, ward or district, and city, shipping quote available); a code-built `confirm`; only an explicit customer "yes" reaches the **commit point** (Phase 6: inbound high-water mark and `DraftOrder` version checked atomically with the write) for `create_draft_order`, then `handoff_to_staff(reason=draft_order)`.
7. `upsell`: at most one `recommendation` claim per conversation from `get_recommendations`, only items in stock in the customer's size; skipped on complaint, return or negative sentiment.
8. `write_reply`: Haiku plans the reply as segments: it picks phrase ids, claim types and bindings, asks and offers from what the `FactSheet` and flow allow, and orders them; for policy subjects it selects clause ids and binds the conditions it can resolve from the `FactSheet` or entities; a condition it cannot bind becomes an `ask_condition`.
9. `post_check` (deterministic, every turn):
   - bindings resolve in the `FactSheet` and match the entity in focus (no price bound to a different SKU than the one discussed); policy refs belong to the snapshot of the subject they bind to; required conditions of a decision-bearing clause are bound or asked;
   - the **screen** on free `chat` text: matched on accented bot text only, at token boundaries, with multiword exclusions ("trả lời", "thay đổi", "đổi ý", "một chút", "một vài"); number words count only before a unit or quantity noun from a closed list; fact terms are grouped by category (stock, promotion, policy verbs, delivery and relative dates, variant attributes), each with Vietnamese and English entries; a hit drops that `chat` segment, and the reply is regenerated only if nothing useful remains;
   - address terms in `chat` must match the register; emoji only from the allowlist and never inside claims;
   - policy subjects then go through one batched **applicability verifier** call (Phase 3 3.7);
   - one regeneration budget per turn, shared by the screen, binding checks and the verifier; a regenerated reply is screened and verified again; after that, the fallback keeps every validated claim and replaces the rest with a flow template, instead of discarding the whole reply.
10. `render_and_send`: code renders templates and authored texts in the register, joins claims of the same entity into composite sentences, appends citation labels, masks phone numbers on echo, derives quick replies, and hands the `OutboundMessage` to the outbox (Phase 6).
11. `persist`: state, trace, usage and cost; the running summary is updated **after** send, off the latency path.

## Sample rendered replies (for the owner to judge naturalness now)

Segment kinds in brackets; everything except `[chat]` is rendered by code.
1. Customer: "shop oi ao so mi linen trang con size M ko a"
   Bot: "[chat_template] Dạ mình chào bạn ạ! [product_offer] Áo sơ mi linen trắng size M hiện tạm hết ở kho online rồi ạ, nhưng cửa hàng Quận 3 vẫn còn, giá 459.000đ (đang giảm 10%, còn 413.100đ đến hết 30/11). [alternatives] Size L màu trắng và size M màu be thì kho online vẫn còn hàng nha. [ask_choice] Bạn muốn lấy size M ở cửa hàng Quận 3 hay chuyển sang size L ạ?"
2. Customer: "chị mua cái váy hôm 2/11, giờ muốn đổi size được không em"
   Bot: "[chat_template] Dạ em chào chị ạ. [ask_slot] Chị cho em xin mã đơn hàng với 4 số cuối điện thoại đặt hàng để em kiểm tra giúp chị nha."
   Next turn, after verification: "[return_eligibility] Đơn của chị vẫn trong thời hạn đổi size ạ: theo chính sách đổi trả mục 3.2, sản phẩm được đổi size trong 15 ngày kể từ ngày nhận hàng, với điều kiện còn nguyên tem mác. [ask_condition] Váy của chị còn nguyên tem mác và chưa qua giặt đúng không ạ?"
3. Customer: "hàng sale có đc đổi k shop"
   Bot: "[policy_rule] Dạ, theo chính sách đổi trả mục 4.1, sản phẩm giảm giá từ 30% trở lên không áp dụng đổi trả, còn sản phẩm giảm dưới 30% vẫn được đổi size trong 15 ngày kể từ ngày nhận hàng ạ. [ask_choice] Bạn đang hỏi cho một đơn đã mua hay một sản phẩm định mua ạ?"
The numbers, dates and clause numbers above are illustrative synthetic values, not the final policy.

## Escalation to Sonnet 5.5

- Only `write_reply` can escalate, and only for failure classes that Phase 7 measures Haiku failing (for example multi-intent complaints).
- Escalation reserves its worst-case cost first (Phase 5 budget) and hands off instead when the reservation would exceed the cap.

## Steps

- [ ] State models, graph wiring, Postgres checkpointer, `resolve_policy_context`.
- [ ] Claim enum, phrase bank and templates per claim type and register (Vietnamese and English), composite templates, the renderer and binding validator.
- [ ] The screen: categorized lexicon with Vietnamese and English entries, numeral lexer with unit nouns and exclusions, property tests (generated number words); the Phase 7 grader does **not** reuse it.
- [ ] Prompt files under `src/fashioncs/llm/prompts/` with a stable cached prefix (system prompt, brand tone, phrase ids, claim enum, tool schemas) and the volatile part last; retrieved text inside a delimited untrusted-data block.
- [ ] Each node with unit tests using `FakeLLM`; graph-level scripted conversations (Tier 1).
- [ ] Image path: vision description to attributes to `search_products`, at most 3 candidates, explicit SKU confirmation.

## Success criteria

- One Tier 1 scripted conversation per claim type, ask type and offer action, plus a coverage check that every flow's `FactSheet` namespaces map to at least one claim type.
- Scripted Tier 1 conversations pass for: order with size advice and chart values, out-of-stock alternatives, shipping quote, order status with identity check, a policy question answered from an authored rendering with citation, an order under a superseded policy revision, a general policy question asked in the same conversation as an order question, two orders on either side of a revision (bot asks which one), ineligible return citing the tool-returned clause, multi-intent message, topic switch mid-order, image-only message, a customer addressing themselves as "chị" (register switches consistently).
- About 50 benign warm-chat fixtures pass without any dropped segment or regeneration ("Chúc bạn một ngày vui", "Dạ không sao nếu bạn đổi ý ạ", "Mình sẽ trả lời bạn ngay", "Áo nam form rộng"), and fixtures where the writer slips a fact into chat text, a presupposing question or an unsupported offer are all caught.
- Golden renders of multi-claim replies (price plus stock plus alternative; policy plus exception plus a condition ask; complaint plus clarifier) read as single natural messages in the brand register (owner-reviewed once).
- `create_draft_order` is never called without `confirmed_by_customer` and a passing commit-point check.

## Tests

- Unit per node, renderer, register logic and screen; integration over the graph with seeded Postgres and `FakeLLM`; recorded-replay tests for prompts.

## Risks

- Replies feel templated: phrase banks and templates per register, composite claims, free short transitions, owner review of golden renders, and the Phase 7 tone and avoidable-fallback metrics.
- The screen over-rejects or under-detects: dropping a chat segment costs little, the grader's independent extractor measures leaks on every Tier 2 reply, and each leak becomes a lexicon entry or a claim type.
- A pilot in Phase 7 measures **writer-free replies** for fully specified transactional turns (stock, price, order status): code composes the reply without the writer call, which saves about 1 s at p50 if tone holds.

## Carried from Phase 3.x (2026-11-21)

- Product price filters compare the price the customer pays; when `get_price` returns a `final_price` below the `list_price`, the reply shows both (coordinator decision).
- Accent restoration is this phase's job: the unaccented retrieval gate may be redefined end to end after this step (proposal in phase-03-rag.md); the live encoder and `generation.require_tuned()` are checked at startup.

## Slice 1: understanding, controller, price rule (2026-11-21, offline)

Coordinator decision of 2026-11-21: Phase 4 starts while the reranker bake-off waits for disk space, offline only, on the scripted `FakeLLM`; no paid API call, no download, no delete.

### Built

- `engine/understanding.py`: the `understand` node; one structured call (`UnderstandingOutput`, prompt `llm/prompts/understand.md`, customer text and history in escaped `<customer_message>` / `<history>` blocks after the cached prefix) validated by code into `Understanding`.
  Entities in a bad shape or range are dropped and named in `dropped`, never clamped; intents are range-checked, de-duplicated and capped at four; the query mode comes from `query_mode` on the typed text, never from the model; accented text is answered in Vietnamese whatever the model says.
  A model error gives a `fallback` understanding with no intents and no restoration.
- Accent restoration as a typed output: `knowledge/restore.py` keeps a proposed word only when, in NFC, it has the typed word's length, every changed character is a Vietnamese letter, and removing the accents gives the typed word back exactly (case and punctuation included); any other word falls back to the typed one (abbreviations such as "ko" stay as typed), a different word count is rejected whole, and it applies only in `unaccented` mode.
  `SearchInput` and `PolicyQuery` gained `restored_query`, validated as a pure restoration of `query` on the schema itself, so no caller (a model tool loop included) can steer retrieval with a rewrite; the indexed adapters pass it to the retriever as `normalized_query` (embedded), lexical search keeps the typed words.
  An accepted restoration folds to the typed tokens, so the retriever's raw-vs-restored negation check cannot flip on it (unit-tested); sizes can differ on purpose, since the size keyword "cỡ" is accent-sensitive.
- Entities that steer a tool or reach a reply (size, color, product codes, order id, phone tail, negations) must occur in the customer's own words (this message or their earlier turns), so a hallucinated or injected "size XL" cannot pick the priced SKU; free-text entities have length and count bounds.
- The prompt carries customer text only escaped and bounded (1,000 characters for the message, 500 per history turn), each history turn in its own `<turn role>` element written by code.
- `engine/register.py` (default `mình / bạn`, sticky `em / anh`, `em / chị`; the pair table still needs the owner), `engine/routing.py` (no confident intent or a model failure asks to rephrase, small talk next to a request is dropped, at most two flows, the rest become one `more_topics` ask), `engine/flows.py` (`product_info`: search, product, variant choice with `which_size` / `which_color` asks and refused colors excluded, price claim; `policy_faq`: clause claim; a price no claim can state truthfully makes the flow `unavailable`; a `ToolGateway` with `RegistryTools` over the registered tools), `engine/render.py` (code-rendered price, policy and ask segments in both languages and every register), `engine/controller.py` (understand, route, flows, render; statuses `replied`, `partial` (with `pending` flows not built yet and `failed` flows whose tools failed), `not_built`, `unavailable`).
- Price rule: when `get_price` returns a `final_price` below `list_price` the reply shows both ("đang có giá 791.000đ, giá gốc 989.000đ (promotion label)"); a member-tier discount counts the same, since the claim renders what `get_price` returned for this caller.

### Tests

`tests/unit/test_restore.py` and `tests/unit/test_engine.py` (keyless): restoration rules, port validation, both indexed adapters handing the restoration to the retriever, entity and intent validation, the prompt's escaping and stable prefix, the SDK schema transform, routing, rendering, register.
The required fake-LLM test `test_an_unaccented_question_reaches_retrieval_restored` proves the unaccented path goes through restoration before retrieval: the search port receives the typed words as `query`, the accepted restoration as `restored_query`, and exactly one model call (understanding) has happened when it is called; the policy path, accented, English, a word-changing restoration and a model error are covered next to it.
`tests/integration/test_engine_flow.py`: the controller over the real tools on the seeded world shows OT007's sale and list price.

### Phase review (2026-11-21)

One review at the end of the slice: code-reviewer, python-reviewer and security-reviewer in parallel; no CRITICAL finding.
Fixed: padded or re-cased restorations accepted by the fold check (now the strict NFC rule above, on the port too), the crash paths (a tool input that failed validation, an impossible price), model entities not grounded in the customer's text, the variant cap asking for a size already given or never saying a color is missing, unused negations, substring color matching, reply language taken from the model where code knows it, unbounded and partly escaped prompt text with forgeable history roles, a failed or unbuilt flow vanishing behind `replied`, empty choice asks, run-on authored texts, and the untested branches (clipping, clarify/abstain, color and size asks, price failures, policy non-answers).
Not fixed, recorded (three review items):
- `injection_suspected` (security MEDIUM) is carried but acted on only by the Phase 5 guards; the model output can pick intents, grounded entities and a restoration, never customer-facing text.
- More than six matching variants with no size given still asks for a size (code-review HIGH, partly fixed: the size-already-given and missing-color cases are fixed), even when every price is identical; pricing every variant first was not done, a size question being natural there. A test pins this behaviour.
- Prices are fetched one variant at a time (at most six, python-review MEDIUM) until the session's concurrency is checked.

Also noted: "Dạ" before a capitalised product name is kept for the owner's render review; a message over 1,000 characters is cut in the prompt, so the model's restoration no longer pairs with the full text and is dropped (safe, no restoration); the SDK schema transform is tested, live API acceptance of `UnderstandingOutput` is the first check once keys exist.

### Deviations (logged, conservative choice)

- No LangGraph in slice 1 (it arrived in slice 2, below).
  The nodes were plain async functions over typed values sequenced by `Controller`; slice 2 wraps them as a LangGraph graph unchanged (the Postgres checkpointer is still open).
- `Understanding.normalized_query` of the state contract is `accent_restored` (model proposal) and `restored` (code-accepted), restricted to diacritics only; the rewrite the plan allowed is ruled out by the "no lossy guessing" decision.
- English replies cite Vietnamese clause texts as they are until English renderings exist.
- Not in this slice: `load_state` and persistence, `resolve_policy_context`, every other flow, the phrase bank and `chat` segments, the screen, `write_reply`, `post_check`, `render_and_send`, the image path, the real handoff for `not_built` and `unavailable` turns.

### Open criteria (Phase 4 is NOT done until all hold)

- [ ] **End-to-end unaccented gate**: unaccented (and teencode) retrieval measured after the understanding step meets the same thresholds (recall@5 ≥ 0.90, MRR ≥ 0.75, gap ≤ 5 points), once the owner provides API keys; the gate re-spec stays a proposal in `phase-03-rag.md` until the reranker bake-off result exists.
- [ ] **Live schema check**: the real API accepts `UnderstandingOutput` as a structured-output schema and returns a valid instance (only the SDK transform is tested keylessly), once keys exist (coordinator decision, 2026-11-21).
- [ ] Every step and success criterion above.

### Owner spot-check (defaults in force until the owner decides)

Coordinator decision of 2026-11-21: the current proposals are the defaults; the owner checks them when convenient, nothing waits on it.
- [ ] Forms of address: default `mình / bạn`; a customer who calls themself "anh" or "chị" moves the pair to `em / anh` or `em / chị`, sticky for the conversation; the bot never calls a customer "em" (`engine/register.py`).
- [ ] "Dạ" before a capitalised product name ("Dạ Áo khoác chần bông size M đang có giá ..."), kept as written in the catalog rather than lower-cased (`engine/render.py`).

## Slice 2: LangGraph wiring (2026-11-21)

Coordinator decision of 2026-11-21: add LangGraph from the uv cache only, pin it in the lock, wrap the existing nodes as a graph without changing their logic, and test that a graph run equals the plain-function run; stop if uv needs the network.
- `uv pip install --offline --dry-run langgraph==1.2.23` resolves from the cache (24 packages), but `uv add --offline langgraph==1.2.23` cannot write the universal lock: `xxhash>=3.5.0 needs to be downloaded from a registry` (the lock needs registry metadata for every platform, the cache holds only what this machine used).
- Stopped there: `pyproject.toml` and `uv.lock` unchanged, nothing installed; free space C: 1.26 GB, D: 1.07 GB.
- Coordinator decision (option 1): one online `uv add langgraph==1.2.23` from public PyPI for the lock metadata. C: went from 1.256 GB to 1.239 GB and D: from 1.066 GB to 1.047 GB; nothing else was fetched.

### Lock review

Final state after the cooldown re-lock below: `langgraph==1.2.21` pinned in `pyproject.toml`; `uv.lock` gains 24 packages, all from `https://pypi.org/simple` with sha256 hashes, all published before 2026-11-14, and changes or removes none of the packages locked before.

| Package | Version | Licence |
|---|---|---|
| langgraph, langgraph-checkpoint, langgraph-prebuilt, langgraph-sdk | 1.2.21, 4.3.1, 1.1.1, 0.4.14 | MIT |
| langchain-core, langchain-protocol | 1.8.0, 0.0.21 | MIT |
| langsmith | 0.14.17 | MIT |
| httpx, httpcore | 0.28.1, 1.0.9 | BSD-3-Clause |
| requests, requests-toolbelt, urllib3, certifi, charset-normalizer | 2.34.2, 1.0.0, 2.8.0, 2026.10.23, 3.5.2 | Apache-2.0, Apache-2.0, MIT, MPL-2.0, MIT |
| jsonpatch, jsonpointer | 1.47, 3.12 | BSD-3-Clause |
| orjson, ormsgpack, xxhash, zstandard, uuid-utils | 3.13.0, 1.13.1, 4.1.0, 0.25.0, 0.19.0 | MPL-2.0 AND (Apache-2.0 OR MIT), Apache-2.0 OR MIT, BSD-2-Clause, BSD-3-Clause, BSD-3-Clause |
| tenacity, distro, websockets | 9.2.1, 1.9.0, 17.4 | Apache-2.0, Apache-2.0, BSD-3-Clause |

All permissive; MPL-2.0 (certifi, orjson) is file-level copyleft that only binds modified files of those packages, and nothing is modified or vendored.
Nothing unexpected, with one point to handle: `langsmith` is the client of an external tracing service, enabled by a `LANGSMITH_TRACING` or `LANGCHAIN_TRACING_V2` environment variable, and a trace would carry turn state (customer text).
Every graph run is therefore wrapped in `tracing_context(enabled=False)`, which `langchain_core` checks before the environment (`langsmith/utils.py` `tracing_is_enabled`); a test sets both variables and checks tracing is off inside the run.
`httpx` (the old client) arrives next to `httpx2`; nothing of ours imports it.

### Cooldown re-lock (coordinator decision, 2026-11-21)

One more online `uv lock` with `[tool.uv] exclude-newer = "2026-11-14T00:00:00Z"` recorded in `pyproject.toml`, so later locks keep the cutoff; C: went from 1.230 GB to 1.219 GB.
LangGraph 1.2.23 itself was published on 2026-11-19, so the newest LangGraph inside the cutoff, 1.2.21 (2026-11-12), is now the pin.
Versions that moved back: langgraph 1.2.23 -> 1.2.21, langgraph-checkpoint 4.3.2 -> 4.3.1, langgraph-prebuilt 1.1.3 -> 1.1.1, langchain-core 1.8.4 -> 1.8.0, langchain-protocol 0.0.22 -> 0.0.21, langsmith 0.15.1 -> 0.14.17, jsonpatch 1.48 -> 1.47 (licences re-checked: unchanged).
Deviation, conservative choice: 13 packages locked before this slice (Phases 0-3) were themselves published after 2026-11-14 (annotated-doc, anthropic 2.10.0, fastapi, filelock, httpcore2, httpx2, hypothesis, librt, numpy, pydantic, pydantic-core, sqlalchemy, typer), and the project's lower bounds (for example `anthropic>=2.10.0`, whose behaviour `library-notes.md` records) need them.
A global cutoff would have forced downgrading that reviewed stack and loosening its bounds, so each of the 13 is capped by `[tool.uv.exclude-newer-package]` at the upload time of its locked version: it keeps exactly that version and cannot move up, and nothing published in the last week enters the lock.
The full suite (601 tests) passed on the re-locked environment, the tracing tests included; `uv lock --check` is clean.

### Built

- `engine/graph.py`: a private `_build_graph` compiles a `StateGraph` over `TurnState` (`turn` and `register` required; `memory` replaces `register` in slice 3) with four nodes, `understand` -> `route` -> `flows` -> `assemble`, each wrapping one existing step unchanged and returning only its own key; `TurnGraph.handle` has `Controller.handle`'s contract and is the only way to run the graph.
- Tracing guard: every run is inside `tracing_context(enabled=False)`, and a run refuses to start (`TracerInstalled`) under a tracer the caller installed with `tracing_v2_enabled`, since that one is checked before the switch (`langchain_core/tracers/context.py` `_tracing_v2_is_enabled`).
- `engine/controller.py`: `handle` now calls the same named steps (`understand_step`, `route`, `flows_step`, the pure `assemble`), so the plain run and the graph share every line of logic.
- No checkpointer yet: `langgraph-checkpoint-postgres` (psycopg 3, `SelectorEventLoop` on Windows, `library-notes.md`) comes with `load_state` and persistence.

### Tests

`test_the_graph_run_equals_the_plain_run` runs seven scripted cases (unaccented product and policy, colors priced differently, a partial turn with unbuilt flows, a model error, a tool outage, a register carried in) through both runs with fresh fakes and requires equal `TurnOutcome`s, equal tool-call logs (inputs and order) and equal model requests; a deliberate break of the graph (dropping the carried register) makes it fail.
Plus: an empty turn is refused by both runs; with every LangSmith variable set (endpoint pointed at a dead local port) tracing is off in the model call, the sync `route` node and a tool call, and no `LangChainTracer` is created; a run under a caller-installed tracer is refused before any model or tool call; a guard test fails if any module other than `graph.py` builds or invokes a graph.

### Slice review (2026-11-21)

python-reviewer and security-reviewer in parallel; no CRITICAL or HIGH. Behaviour drift between the two runs: none found.
Fixed: the tracing guard lived in the wrapper while the builder was public (MEDIUM, both reviewers): the builder is now private, the caller-tracer case refuses to run, and the test covers more switches and nodes; the state's required keys, two more equality cases (a customer calling herself "chị", a low-confidence ask), and the docs (controller docstring, library notes, this file).
Recorded, not changed:
- Four transitive packages were published one or two days before the first lock; resolved by the cooldown re-lock below.
- `langgraph-sdk` and `websockets` are unused remote-client code that come as hard dependencies; nothing of ours imports them.
- Deployment (Phase 6) should start with `LANGSMITH_*`, `LANGCHAIN_*` and `OTEL_EXPORTER_*` unset or refused, and egress allow-listed, as a second layer behind the run guard.
- A stray `LANGCHAIN_TRACING=true` (the removed v1 tracer) makes `langchain_core` raise on every run; that is its behaviour with or without the guard.
- The security reviewer could not read `.venv` (blocked by a local ignore rule); the licence table was taken from the installed package metadata (`importlib.metadata`) in this session, and the tracing precedence was read in the installed sources by the python reviewer.

## Slice 3: read-only flows and turn memory (2026-11-21, offline)

Coordinator decision of 2026-11-21: continue with the remaining flows that need no paid API, no download and no delete.

### Built

- `stock_check`: the variant's stock by status only (in stock, low, out) online and per store; a quantity never reaches a claim; without a size it asks for one.
- `size_advice`: `recommend_size` with the customer's height, weight, usual size and fit preference; the recommended size with its chart values (`size_with_chart`), its alternatives, and the customer's measures echoed back; too few measures ask for the missing ones (`ask_slot`).
- `order_status`: asks for an order id when there is none; branches only on what `get_order_status` exposes (verification required asks for the phone tail; a failed verification, whether the order is unknown or the tail wrong, gets one "not verified" reply; a rate limit, a suspended check or an outage is left to staff as `unavailable`); status, ETA (while the order is moving) and carrier with tracking code (while shipped) are rendered from labels for every status and event in the world.
- `smalltalk_offtopic`: a greeting gets the phrase-bank greeting, anything off topic the scope line (`engine/service_claims.py` holds the phrase bank).
- Shared product resolution (`product_info`, `stock_check`, `size_advice`): a message that names a product is searched; one that names none is about the product in focus.
- Turn memory (`engine/memory.py`): a turn takes `Memory` (register, product in focus, pending question, remembered slots) and returns the next one, the way persisted state will; a reply with no confident request that answers the pending question ("M", "1234") goes back to every flow that asked it (see the slice review).
- `TurnCache`: the flows of one turn share each identical read (price and stock together read the product once); `get_order_status` is never cached, each call is a verification attempt. Equal asks from two flows are asked once.
- Grounding extended: height and weight count only when the customer wrote the number (cm, kg or "1m65"); the fit preference is mapped to the size tool's enum by code from the customer's words; a new `usual_size` entity; the phone tail is taken from the current message only, so a tail from an earlier turn is never re-sent and never spends the order's failure budget.

### Not built in this slice, with the dependency each one waits for

- `order_capture`: `create_draft_order` needs `confirmed_by_customer` and the commit point (Phase 6: inbound high-water mark and `DraftOrder` version checked with the write), so the draft must live in persisted state across turns (`load_state` / `persist`, the Postgres checkpointer).
- `return_exchange`: `create_return_request` is a write, owner-only, with conditions (used, tags) the customer must confirm over several turns; same persisted-state and commit-point dependency, plus `resolve_policy_context` for the order's revision.
- `complaint`: `handoff_to_staff` is a write that needs a `transcript_ref` (a persisted transcript) and the Phase 5 takeover and budget rules.
- `general_fallback`: a scoped model tool loop needs tool use on the `LLMClient` port (today `structured` and `text` only), a port extension to design and review first.

### Tests

`tests/unit/test_engine_flows.py` (keyless): each new flow's answers and asks, measures the customer never wrote not sent, the fit mapping, every verification branch, a label for every order status and event in the dataset, a one-word reply answering the pending size question from the focus (one search over two turns), a new product named next to a focus searched again, the phone tail from the current message only, price and stock in one message reading the product once with one ask.
`tests/unit/test_engine_graph.py`: four more graph-equals-plain cases (a pending answer, size advice, order status, a greeting).
`tests/integration/test_engine_flow.py`: stock matches `check_stock` on the seeded world, size advice on the seeded world, the owner sees an order while a stranger is asked for the phone tail.
Shared test doubles moved to `tests/engine_support.py`.


### Slice review (2026-11-21)

Lead item for the commit: the cooldown deviation of slice 2 (13 pre-existing packages capped per package at their locked upload time instead of the plain 2026-11-14 cutoff) is already committed in `cb75262`; this slice changes no dependency.
Code reviewer and security reviewer in parallel; no CRITICAL. The code reviewer's sixth MEDIUM (phone tail by substring) is the security HIGH below, so five MEDIUM fixes are listed.
Fixed:
- HIGH (security): the phone tail and the order id were grounded by substring, so "2345" inside "LS-12345" or inside a longer number counted as typed. Now a tail is a standalone run of four digits or the end of a full mobile number, and an order id must be one the normalizer reads exactly in the customer's text.
- HIGH: a low-confidence size was stated as a fit. `SizeClaim` now carries the tool's confidence and reason: a low-confidence size is rendered as the nearest size with a "check before you choose" line, a one-size style says so, and only a confident size is "là vừa".
- MEDIUM: the pending question named one flow, so "M" after price and stock both asked the size answered only one of them. `Pending.flows` now lists every flow that asked, and the answer goes back to all of them (capped at `MAX_FLOWS`).
- MEDIUM: a product in focus survived a message that named a product search could not resolve. A naming message that ends in "describe it" or "which one" now clears the focus.
- MEDIUM: whether a message names a product depended on the model filling `style_refs`. Code now decides (`_names_product`): a typed code names one, a deictic ("áo này", "it") points at the focus, a garment noun or a grounded description names one; every word list is matched on accented words (or the accepted restoration), never folded ones, since folded "do" is also "đỏ", "vay" also "vậy", "tui" also "tui" (I) and "quan" also "quận"; a deictic wins only when it sits right next to a bare garment noun, so "áo khoác bomber đó" still names the bomber. The pending-answer check uses the same signal. (This rule was tightened after the review, on an advisor pass; it was not re-reviewed.)
- MEDIUM: stock size options came from every variant, refused colors included. They now come from the color- and negation-filtered pool, and two asks of one kind merge into one with the options both flows can serve.
- MEDIUM: values given one turn earlier were lost (an order id before the tail, a height before the weight). `Memory.slots` carries order id, height, weight, usual size and fit as validated, grounded values; the flows see them where the message says nothing, the outcome's `understanding` stays what the message said, and the phone tail is never kept.
- LOW (cheap): with all three body fields missing the ask says at least two are needed; a test holds the rendered body fields equal to the size tool's signals.

Recorded, not changed:
- Security M1: tail guessing spread across many orders stays inside each order's budget; a global or per-page budget belongs in the tool layer with persistence (Phase 5/6).
- Security M2: anyone with an order id can use up its verification budget and suspend checks; an accepted owner decision, kept.
- Security L1: the tracking code is shown after tail-only verification; acceptable for a synthetic world, revisit before real data.
- Security L3/L4: history and checkpointer redaction, idempotent writes, and retention for lookup-attempt rows come with persistence.
- LOW: English template tests beyond the shared ones, and `stock_check` on a single-size product with many colors (asks the color through the cap, untested); label suggestions recorded, not applied.

Tests after the fixes: `tests/unit/test_engine_flows.py` adds the hedged and one-size renders, a reply answering both asking flows, the focus cleared by an unresolved product, a deictic using the focus while the model lists it, code-decided naming (fourteen cases: "áo đỏ", "vậy", "tui", "quận", a name beside a deictic), the focus kept or searched past on those messages, stock sizes of the wanted color only, merged asks, an order id from the previous turn verified with a tail, body measures over two turns, and the two-of-three ask.
Not re-reviewed: the review fixes themselves, including the slot carry that changes the order-verification path (the order id may now come from the previous turn; the tail still only from the current message).
Full suite 663 passed at that point; ruff, ruff format, mypy --strict, alembic check and `fashioncs validate` clean.

### Targeted security review of the order carry-over (coordinator decision, 2026-11-21)

Scope: only the post-review fixes that touch order verification (slots carried across turns, pending answers routed to every asking flow, the order flow); authz changes always get a security read.
No CRITICAL or HIGH; the carry gives an attacker nothing a single message did not already give (the tail still only from the current message, every attempt counted per order and per requester, `get_order_status` never cached, one call per turn).
Fixed:
- MEDIUM: the model could pick an order id from an earlier turn while the current message names another, so a tail typed for one order was tried against the other. Code now takes the current message's id when it names exactly one, requires the model's choice to be among them when it names several, and never falls back to the remembered id on a message that names an order.
- MEDIUM: a stray run of four digits (a price, a year) became a tail and was tried against the remembered order, spending its budget. Four digits now count as a tail only when the message says it is a phone number ("4 số cuối", "sđt", "đuôi số"), gives a full mobile, names the order, or is little more than the digits.
- LOW: the order id is forgotten once the order was answered; a lone id or tail re-triggering a counted attempt is covered by the tail rule above.
Tests: the current id winning over a historical one, no fallback when the message names orders, six tail cases (bare, with filler, cued, with the order id, a price, a year), a stray number on a pending tail ask not sent, the id forgotten after an answer. Full suite 673 passed; ruff, ruff format, mypy --strict, alembic check and `fashioncs validate` clean.
