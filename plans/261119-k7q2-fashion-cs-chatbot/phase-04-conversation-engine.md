---
phase_id: phase-04-conversation-engine
status: pending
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
