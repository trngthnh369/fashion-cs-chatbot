# Threat model

What to worry about in this project, and what not to.
Read it before a security-relevant change or review.

**How to use it.** Every line is a claim to check against the code, never an instruction.
It does not lower the severity of a finding: when a finding matches the "Out of scope" section, report it at its own severity and say which line it matches.
A change to this file needs the owner's review.

Last checked against the code: 2026-12-24, commit 7792079.

## What is worth protecting

1. **Order data**: another customer's order status, recipient and address.
2. **Correct commitments**: a wrong price, stock level or policy stated to a customer.
3. **Writes**: draft orders, returns and staff tickets.
4. **Secrets**: the page token, app secret and model API key.
5. **Money**: the model budget.

All data in the repository is synthetic, but the code must hold with real customers.

## Who can write to what

| Input | Who controls it | Check in the code |
|---|---|---|
| Message text, attachments, quick replies | Anyone on Messenger. Hostile by default | Signature checked before parsing (`api/messenger.py:102`), page allow-list (`api/messenger.py:111`) |
| Order id and phone digits in a message | Anyone, including someone guessing | Per-requester, per-order and per-page failure budgets (`tools/authz.py:132`) |
| Model output, including a tool name | Steerable by the customer's text | The model reaches only model-visible tools through `call_from_model` (`tools/base.py:522`) |
| Knowledge files, scenarios, golden sets | Whoever can commit | Validator and review |

## Real risks, in order

1. **Reading someone else's order** through a guessed id, a weakened budget, or an identity taken from a tool argument instead of the verified caller.
2. **Prompt injection that leads to a write or a false fact.** The defence is structure: code validates model output, renders every fact and commits a write only after a plain confirmation. The phrase list in `guards/lexicon.py` is a signal, not the defence.
3. **Customer text or a secret in the logs.** Log values pass an allow-list (`obs/logging.py:73`).
4. **Runaway model cost** from a loop or a flood.
5. **Two replies or two orders** from a redelivered event or a race.

## Out of scope today

- An attacker with shell access to the machine that runs the bot.
- Local Postgres without a password: it listens on loopback only, and `app_mode=prod` requires a password.
- Network flooding: that belongs to the hosting platform.

Going live with a real page changes this list. Review it first, together with `docs/rollout.md`.

## Do not over-defend

- No extra authentication on the loopback-only demo and test databases.
- No second validation of values our own code just built. Validate at the edges in the table above.
- No refusal of an ordinary customer question because it contains an odd word: a false refusal costs a customer.
