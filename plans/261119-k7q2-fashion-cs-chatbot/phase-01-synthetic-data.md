---
phase_id: phase-01-synthetic-data
status: done
effort: large
---

# Phase 1: Synthetic brand data and schema

## Goal

A deterministic, seeded synthetic world for "Lanh Studio" (working name) that is rich enough to exercise every journey and messy enough to be honest.

## Steps

- [x] Brand collision search for the working name (generic web search for the name plus "thời trang" and "fashion"); if it collides, pick another invented name and change only config and data.
- [x] Brand sheet `knowledge/brand.md`: positioning, tone of voice (friendly, "mình/bạn", no hard selling), store list, hours.
- [x] Schema (Alembic): `categories`, `styles` (style_code, name, category, gender, material, fit, occasion tags, description, care, active, updated_at), `variants` (sku, style_code, size, color, barcode), `locations` (3 stores + `ONLINE_WH`), `stock` (sku, location, qty, updated_at), `prices` (sku, list_price, valid range), `promotions` (rule type: percent, fixed, bundle, tier; scope; valid range; stacking rule), `size_charts` (per gender and line, measurements per size), `size_fit_rules` (height and weight bands to size), `customers` (channel ids, masked phone, tier, consent), `orders`, `order_lines`, `order_events` (status timeline), `draft_orders`, `return_requests`, `handoff_tickets`, `conversations`, `turns`, `turn_traces`.
- [x] Generator `src/fashioncs/data/generate.py` with a fixed seed. **A SKU is a variant** (style + size + color), matching the brief's 200-400 SKUs: 250-350 SKUs over about 60-80 styles across 8-10 categories (shirts, polos, trousers, jeans, dresses, skirts, blazers, knitwear, outerwear, accessories), stock skewed so some size-color-location combinations are zero, 6-10 promotions with overlapping and expired windows, 500 customers (a VIP slice with many orders), 2,000 orders across all statuses.
- [x] `shipping_rules` table (zone by city and district, method, fee, lead time range).
- [x] Synthetic PII rules: names from Faker `vi_VN`; phone numbers in a reserved pattern (`0900 000 xxx` style range flagged as fake in config); addresses are invented street names on real city and district names only.
- [x] Knowledge source files: `knowledge/policy/<doc_id>/r<N>.md` revisions (returns, exchange, warranty, shipping, payment, privacy, loyalty), each with clause ids, `depends_on` links, half-open effective dates (Vietnam-local) and its own `params` (return window days and `window_start`, exchange window days, free-shipping threshold, sale-item exclusions) in front matter; every clause also carries its authored customer rendering (Vietnamese and English, with `{{param}}` slots) and, when it decides eligibility, its typed conditions, outcomes and authored conditional wording; `knowledge/faq.md`, `knowledge/size_guide.md`, `knowledge/care_guide.md` with an authored answer per entry or section; the returns policy has a superseded revision with a different return window, and seeded orders fall on both sides of the change, including one placed at 23:59 Vietnam time on the eve of the change, one on the first day of the new revision, and one not yet delivered.
- [x] Data validation script: referential integrity, every variant has a price, promotions resolve without ambiguity, every policy number in prose is a `{{param:...}}` reference resolved from its own revision, revisions of one document do not overlap in effective range, every clause has an authored rendering whose slots all resolve, every decision-bearing clause has typed conditions, `depends_on` has no missing targets or cycles, SKU count within 250-350.
- [x] `uv run fashioncs seed` loads everything into Postgres idempotently.

## Success criteria

- Same seed gives byte-identical output (hash check in a test).
- Validation script reports zero errors; at least 15% of size-color-location cells are zero stock; at least one style is inactive; at least one expired promotion exists.
- No real brand, person or phone number appears (fake-range check on all phones).

## Tests

- Unit: generator determinism, promotion resolver edge cases (stacking, expiry boundaries), validation rules.
- Integration: seed into the compose Postgres and count rows per table.

## Risks

- Data too clean: the generator includes deliberate oddities (discontinued styles, size gaps, a promo ending today, a store with zero stock for a whole category).

## Implementation record (2026-11-20)

Deviations are logged in `.claude/artifacts/phase1-synthetic-data/implementation-notes.md` (local, gitignored); the ones that matter downstream:

- **Ward, not district (contract change).** Vietnam has had two administrative tiers since 2025-07-01, so addresses and orders carry `ward` + `city`; shipping rules key on city.
  Phase 2 `get_shipping_quote` takes `(city, ward?)`, and Phase 4 normalises a legacy district name a customer types.
- **Fake phone prefix `0100`, not `0900`** (090 is a live mobile prefix). Phase 4 phone validation must accept `spec.FAKE_PHONE_PATTERN` in simulator mode.
- No faker library: names come from lists in `spec.py`; the dataset hash is pinned in `tests/unit/test_generate.py` (current value `03638fd3…`).
- The promotion engine (`domain/promotions.py`) landed here because order totals need it; Phase 2 adds property tests and `get_price` on top.
- `order_lines.exchange_count` backs EXC-1.4's `previous_exchanges` fact (0 for seeded rows).
- Decision rules are evaluated first-match (`Decision.evaluation`); RET-2.4 (no refund on sale items) yields to a manufacturing defect, and the seeded history holds no sale-item return under returns r2.
- `spec.FIXTURE_REVISION_CLOCK` (2026-10-20) is the injected date at which LS-90001 (r1) is inside its return window and LS-90002 (r2) is outside; at `AS_OF` both are expired. Phase 3 window tests use it.
- Integration tests run on their own `fashioncs_test` database; `seed` refuses in prod and `--force` asks (or needs `--yes`) before deleting bot data.

## Review findings not fixed as proposed (owner to accept or reject)

- Python review MEDIUM, per-table `TypedDict` rows instead of `Row = dict[str, Any]`: declined.
  The dicts live only in the generator, validator and loader, which the validator, the pinned hash and the DB round-trip test already guard; Phase 2 tools read typed ORM rows.
  Done instead: `Promotion` rejects non-int numbers at the row boundary.
- Code review M6, decision semantics: first-match evaluation is now declared, RET-2.4 yields to a defect, `window_start` is validated; outcome order and exhaustiveness are still not checked mechanically (Phase 3, with the decision evaluator).
- Code review M9, test gaps: every issue code now has a test, plus the free-shipping threshold edge and a tier-restricted exclusive promotion; tier-at-order and a VN/UTC promotion-window boundary still have no dedicated unit test (the validator replays both over the whole dataset).

## Open items carried forward

- Live smoke call to the Anthropic API: not run (no `.env` yet, owner decision); needs owner approval for the spend.
- Haiku 5.5 adaptive thinking is on by default: `LLMRequest` has no thinking field yet; Phase 4 sets thinking explicitly per call to fit the latency and cost budget.
- PRV-1.2 promises a 90-day transcript retention: Phase 5 implements the expiry job (no `expires_at` exists yet).
- Customer PII in `orders` (`recipient_phone`, address) and `customers.phone`: Phase 2 tool DTOs return `masked_phone` only, and Phase 5 redacts before writing turns and traces.

## Review findings deferred (LOW, one review pass, owner policy)

- On-time deliveries can land up to a day after `eta` (a random 2-10 h offset on `lead_max` days): about 10% of delivered orders; make lateness a deliberate share before Phase 2 "where is my order" tests rely on it.
- Few CHECK constraints on enum-like columns (`orders.status`, `channel`, `shipping_method`, `order_events.event`, `customers.gender`) and none on `size_fit_rules` band order or coverage.
- A FAQ or guide heading with no title text is dropped silently by the section parser (policy files catch it through the clause-id match).
- Bundle `min_qty` counts units of one order line: two different polos do not combine; document this in the Phase 2 `get_price` contract.
- Policy wording ambiguities for Phase 3: `order_total` versus subtotal in PAY-1.2, a transfer that arrives after the hold, COD refund method, whether a tier discount alone makes an item a "sale" item (the code says no), and FAQ-007/013/014 claims with no backing clause.
- `0100` is chosen as unassigned from the numbering-plan structure, not from a cited regulator table; ward names have secondary sources only (recorded in `spec.py`).
- `promotions.scope_values` and `styles.care_ref` are now checked; `CARE-5` (blazers, outerwear) is still never referenced because care maps by material.
- Python review LOWs left as is: discount rounding uses `Decimal` (correct; integer arithmetic would be simpler), a few bare numbers remain in `generate.py` (`randint(3, 60)`, `(1, 12)`, price rounding), and `Dataset.sha256()` is computed twice per CLI run.
- Security L3 checked: carrier names (`Lanh Express`, `Partner Post`) are invented and no real carrier, bank, marketplace or wallet name appears in `knowledge/`, `src/` or `tests/`.
