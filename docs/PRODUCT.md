# Product principles

How this product should behave, for anyone deciding between two reasonable designs.
Tone of voice lives in `knowledge/brand.md`; the current state lives in `docs/codebase-summary.md`.

## Who it is for

- **Customers** of a mid-range fashion shop who write on Messenger in Vietnamese, often without accents and with abbreviations.
- **Staff** who take over when the bot should stop.

## Principles, in order of priority

When two conflict, the higher one wins.

1. **Never state a fact the system did not look up.** Prices, stock, promotions, policy terms and order status are rendered by code from tools and authored text. No answer is better than a wrong one.
2. **Know when to step back.** A complaint, a VIP or a failed check goes to a person. Once staff take over, the bot stays silent until they release the conversation.
3. **Understand people as they write.** Missing accents, typos and slang are normal input, not errors.
4. **Confirm before committing.** An order or a return is written only after the customer plainly agrees to what the bot read back.
5. **Short and calm.** One question at a time, at most one suggestion, no hard selling.
6. **Fast and cheap enough to run.** Target p50 at most 3 s, p95 at most 8 s, and at most USD 0.01 per conversation on average.

## Not goals

- A general assistant that chats about anything.
- Persuading a customer to buy more.
- Taking payment in the chat: the bot only explains the payment policy.
- Running on a real page without the owner's decision.

## Ask the owner first

- A new kind of write, or a write without confirmation.
- Letting the model word a fact.
- Lowering an evaluation threshold or editing a known gap.
- Anything that costs money to run.
