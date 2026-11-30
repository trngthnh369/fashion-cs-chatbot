# fashion-cs-chatbot

A Vietnamese-first customer-care chatbot for a fictional fashion brand, on Facebook Messenger.
Every brand, customer, order, phone number and address in it is synthetic.
It has never been connected to a real page.

The design keeps the model away from facts: one structured understanding call per turn, then code routes the turn, calls typed tools and renders every price, stock level, order status and policy clause itself.
The architecture and the module map are in `docs/codebase-summary.md`; the plan and its phases in `plans/261119-k7q2-fashion-cs-chatbot/`.

## Run the offline demo

The demo plays four scripted chats through the real webhook handler and the same process loop that `fashioncs run` uses.
Only the edges are stand-ins: a fake Graph API takes the replies, a scripted fake model answers the one understanding call per turn, and keyword search replaces the indexed retrieval.
It makes no model call and no network call, and needs no API key.

```sh
uv sync
uv run fashioncs up      # Postgres and Redis in Docker, on 127.0.0.1
uv run fashioncs demo
```

The first run creates, migrates and seeds its own database, `fashioncs_demo`; later runs took 21 s to 29 s on the development machine.
Most of that is about 1,900 database round-trips, plus about 4 s of imports, so it moves with the machine's load.
Each run uses a fresh page and fresh customers, so runs never meet; the demo never empties its database.
It refuses a database name other than its own and a database host other than this machine.
A run that leaves its script, such as a reply that never comes, stops with an error instead of printing a different transcript.

What it shows:

1. **Order status.** A customer who does not own the order is asked for the phone number's last four digits before seeing its status.
2. **Order capture.** Product, size, contact, then a code-rendered confirmation; a plain "ok" turns it into a draft order and a ticket for staff.
3. **Complaint.** An apology, a high-priority ticket and alert, and the bot steps back.
4. **Staff takeover.** A staff reply in the Page Inbox reaches the webhook as an echo and silences the bot for that chat; after the release the bot answers again.

The output ends with what staff see: alerts and tickets, with ids, kinds and priorities only, never the customer's words.
Phone numbers in the bot's replies are masked.

## Develop

```sh
uv run fashioncs test        # pytest; integration tests need `fashioncs up`
uv run fashioncs lint        # ruff
uv run fashioncs typecheck   # mypy src
```

`fashioncs run` is the production loop: it refuses to start without a page token, the app secret, the app id, an API key, the live encoder and a current index.
It pins the index at start, so a reindex takes a restart.
A job that fails `loop_failure_limit` steps in a row (12 by default) stops the process with a non-zero exit, so a supervisor sees it.
Taking a page live, including the ASGI server for the webhook, is a decision for the owner.

## Evaluation

```sh
uv run fashioncs eval ci       # Tier 1, keyless: the suite with CI=1, then the retrieval gate
uv run fashioncs eval report   # Tier 1 report: eval/reports/tier1-<date>.md and .json
uv run fashioncs eval digest --report eval/reports/tier1-<date>.json   # failures grouped, with proposals
uv run fashioncs eval gate --run <report.json>   # Tier 3 gate against eval/baselines/baseline.json
```

Tier 1 tests the controller under a scripted model: the model's answers are written into each scenario, so it says nothing about the model's quality.
A scenario keeps three parts apart: what the customer types, the gold, and the scripted model.
The gold comes from the policy text, the order and catalog data or the exception matrix, and each scenario names its sources.
A script changes only to model a different model behaviour, never to make a failing expectation pass.
Every price, stock level, size, order status, draft total and return decision a reply shows is checked against a second implementation of the shop's rules, the code oracle in `src/fashioncs/eval/oracle/`, which shares no code with the tools.

The graders also read the reply the customer got, not only the typed parts it was built from, because a template change can break the text while the parts stay right.
The reply must be exactly the rendering of its parts, and each claim's values must appear in its own sentence: a template that drops a policy exception's text fails.
A keyless lexicon looks for amounts, durations, dates, ids, sizes, bare numbers and stock or price wording in every sentence (`src/fashioncs/eval/rendering.py`).
A span that the sentence's own claim does not carry is a leak, and the target is 0.
Every template, in every register and both languages, is checked once in the unit tests, and two constants in templates are lexicon entries held to the code value they repeat: the 4 digits of a phone tail and the at least 2 body measures.

The report gives pass rates by journey, writing style and turn type, with 95% intervals from a bootstrap over scenario families.
Every group has fewer than 40 families, so every interval is marked indicative, and the 25 scripted scenarios use one writing style until the simulator arrives.
The two deliberately wrong scenarios are listed as grader self-checks and kept out of every rate.
Latency, cost, tone and every rate with a real model are listed as not measured; they are on the owner checklist.
`eval report` writes the report even when a scenario fails, then exits 1 and names it, so the digest has something to read.
The Tier 3 gate compares a report with a committed baseline at the plan's tolerances and refuses to compare two tiers.
It recomputes a report's metrics from its records and refuses a report whose numbers disagree with them, and it fails a run that covers fewer scenarios or families than the baseline.
A journey's rate blocks only when both runs have at least 40 families in it; a smaller group is indicative, so the gate prints its drop and does not fail on it.
The overall rates and every zero-tolerance count, such as leaks, always block.
The baseline is the owner's first Tier 2 run, so until it exists the gate exits 2 and says so.
Its tests show it failing on the two regressions the plan names: a template that states a fact outside its claim, and one that drops a policy exception.

Tier 2 is for the owner to run with a key: `uv run fashioncs eval local --yes` plays 152 variants of 39 situations three times, a simulated customer against the bot's real model.
It prints its cost estimate first (about USD 2.45) and stops without `--yes`.
It also stops once its measured spend passes twice that estimate, and writes what ran as a `-capped` report that is never a baseline.
The simulated customer sees only its persona, its goal and the facts it knows; what it revealed is read from the text it actually sent.
Writing styles (no accents, teencode, typos, English) are deterministic transforms on top of its text, and they never change a fact such as an order id.
A run where the simulator refuses, or a state the customer never reached, is counted apart, never as a bot failure.
A run that never reached any state its checks need is not a pass either: it leaves the rates and is counted as not exercised.
Two situations are not built yet, a price dispute and repeated off-topic questions, and they fail on purpose until they are.
Latency is measured on the real webhook path with `uv run fashioncs eval latency --yes`, under the frozen protocol in `eval/latency_protocol.yaml`; the send delay is simulated and the report says so.

Tone is graded by an LLM judge, a secondary grader that only scores what code cannot: tone, warmth, address register, helpfulness, resolution and upsell, from 1 to 5.
It never changes a code grader's verdict, a refused or broken answer is excluded rather than scored, and its scores go to their own file, never into a rate or the gate.
It runs on Tier 2 only after a calibration against 30 transcripts the owner labelled, for the same rubric and model; the steps are in `eval/judge/README.md`.
`uv run fashioncs eval transcripts --yes` writes a Tier 2 run's conversations, simulated customers on synthetic data, to a gitignored file with an empty label column, and it refuses any database but the local `*_eval_test` one.
`uv run fashioncs eval cache-smoke --yes` calls each cached prompt twice and passes only if the second call reads the cache.

The retrieval gate has one open known gap: typo kb MRR is 0.7449 against a threshold of 0.75.
`eval ci` names it on every run and fails if it drops below 0.7449 or if any other cell fails.
`eval retrieval` stays strict and fails on it.
The gap is listed in `eval/known_gaps.yaml`, and only the owner adds or changes an entry there.

A policy answer shows its rule with every exception the rule depends on: the return window comes with the sale-item exclusion.
Before it is shown, code checks the picked clauses against the policy in force (`src/fashioncs/engine/applicability.py`): the right revision, the text of that revision, every dependency present and nothing else added.
A selection that fails is never shown: the bot asks the customer to rephrase.
The check can also hold an outcome against the facts and hand an order's chat to staff, but no reply shows an outcome or is about an order at that point yet, so those two paths are tested offline only.
The check is measured offline on 49 generated wrong selections (`fashioncs eval applicability`): none of them passes.
The generators mirror the check's own rules, so this shows the rules are enforced, not how often a real wrong pick slips through; a clause on the wrong topic is not modelled.
Read as a rule-of-three bound, 0 of 49 is about 6.1% at 95%; the target of 0 in 150 (about 2%) is not demonstrable with this corpus, and the report says so.

Conditions that exist only in the policy prose are not checked by code: 28 prose fragments beside 28 typed comparisons, in 14 clauses.
A clause carrying one is reported as unchecked, never as applicable; 20 of the 36 clause revisions have no such condition.

| Clause | Conditions only in prose |
|---|---|
| EXC-1.2 | "chưa giặt", "không có mùi lạ" |
| EXC-1.3 | "khi còn hàng", "đổi sang mẫu khác" |
| LOY-1.1 | "đã giao thành công và không bị trả lại", "lên hạng Bạc", "lên hạng Vàng" |
| LOY-1.2 | "Thành viên hạng Bạc", "hạng Vàng" |
| LOY-1.3 | "tổng giá trị đơn đã giao từ" the VIP threshold |
| PAY-1.1 | "cho đơn online", "Tại cửa hàng" |
| PAY-1.3 | "Đơn chọn chuyển khoản", "Quá thời hạn này mà cửa hàng chưa nhận được tiền" |
| RET-2.2 (r1 and r2) | "chưa giặt", "không có mùi lạ" |
| RET-3.1 (r1 and r2) | "Đơn thanh toán khi nhận hàng" |
| SHP-1.1 | "Giao nhanh áp dụng tại một số thành phố lớn" |
| SHP-1.3 | "Nhận tại cửa hàng" |
| SHP-1.4 | "Với đơn thanh toán khi nhận hàng", "Đơn đã chuyển khoản trước" |
| WAR-1.1 | "lỗi đường may, khóa kéo và cúc áo", "nếu không sửa được" |
| WAR-1.2 | "hao mòn do sử dụng thông thường", "hư hỏng do giặt, phơi hoặc ủi không đúng hướng dẫn" |
