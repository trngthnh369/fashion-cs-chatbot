---
name: verify
description: Run the real chatbot end to end and check that a code change behaves, beyond unit tests and type checks. Use right before a commit that touches src/, knowledge/, migrations/ or eval/scenarios/, or when asked to verify, smoke-test or prove a change works. Not for docs-only or tests-only changes.
---

# Verify a change by running it

The demo drives the real webhook, queue, controller and outbox with scripted customers.
It needs no API key and calls no outside service.

## Steps

1. **Start the stack.** `uv run fashioncs up` (Postgres and Redis in Docker, loopback only).
   If it fails, stop and report `VERIFY FAILED: stack down`.
   Never fall back to the unit tests: the integration tests skip silently when the stack is down, so a green run would prove nothing.
2. **Run the demo.** `uv run fashioncs demo` (about 30 s, longer on the first run because it seeds).
   A non-zero exit or a `DemoDrift` message is a failure.
   One known exception: tool reads have a 0.5 s budget, so an overloaded machine can cause `DemoDrift: no reply to ...`.
   Then wait for the load to drop and run it once more. A second failure is real. Never raise the budget to pass.
3. **Read the transcript, not only the exit code.** Check the four journeys against the change:
   - order status: a non-owner is asked for the last 4 phone digits first;
   - order capture: the price, size and total come from the catalog, and the draft exists only after a plain confirmation;
   - complaint: an empathetic reply, a staff ticket, and the bot steps back;
   - staff takeover: the bot stays silent until staff release the conversation.
4. **Exercise the changed path.** If the demo does not reach it, run the tests of that module, for example `uv run fashioncs test tests/integration/test_retrieval.py`.
   A change to `knowledge/` or `retrieval/` also needs `uv run fashioncs eval retrieval`.
5. **Static checks.** `uv run fashioncs lint` and `uv run fashioncs typecheck`.

The full suite takes about 14 minutes: run it before a release, not before every commit.

## Report

One line per step: the command, pass or fail, and what was seen in the transcript.
Name any part of the change that none of the steps reached.
Do not commit on a failure, and do not edit a scenario, a golden file or a threshold to make a step pass.

## Never run from here

- Commands that take `--yes`: they call paid models, and only the owner starts them.
- `fashioncs run`: it uses the real Messenger ports.
