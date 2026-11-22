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
uv run fashioncs eval ci     # Tier 1, keyless: the suite with CI=1, then the retrieval gate
```

Tier 1 tests the controller under a scripted model: the model's answers are written into each scenario, so it says nothing about the model's quality.
A scenario keeps three parts apart: what the customer types, the gold, and the scripted model.
The gold comes from the policy text, the order and catalog data or the exception matrix, and each scenario names its sources.
A script changes only to model a different model behaviour, never to make a failing expectation pass.
Every price, stock level, size, order status, draft total and return decision a reply shows is checked against a second implementation of the shop's rules, the code oracle in `src/fashioncs/eval/oracle/`, which shares no code with the tools.

The retrieval gate has one open known gap: typo kb MRR is 0.7449 against a threshold of 0.75.
`eval ci` names it on every run and fails if it drops below 0.7449 or if any other cell fails.
`eval retrieval` stays strict and fails on it.
The gap is listed in `eval/known_gaps.yaml`, and only the owner adds or changes an entry there.
