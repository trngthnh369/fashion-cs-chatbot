---
phase_id: phase-01-synthetic-data
status: pending
effort: large
---

# Phase 1: Synthetic brand data and schema

## Goal

A deterministic, seeded synthetic world for "Lanh Studio" (working name) that is rich enough to exercise every journey and messy enough to be honest.

## Steps

- [ ] Brand collision search for the working name (generic web search for the name plus "thời trang" and "fashion"); if it collides, pick another invented name and change only config and data.
- [ ] Brand sheet `knowledge/brand.md`: positioning, tone of voice (friendly, "mình/bạn", no hard selling), store list, hours.
- [ ] Schema (Alembic): `categories`, `styles` (style_code, name, category, gender, material, fit, occasion tags, description, care, active, updated_at), `variants` (sku, style_code, size, color, barcode), `locations` (3 stores + `ONLINE_WH`), `stock` (sku, location, qty, updated_at), `prices` (sku, list_price, valid range), `promotions` (rule type: percent, fixed, bundle, tier; scope; valid range; stacking rule), `size_charts` (per gender and line, measurements per size), `size_fit_rules` (height and weight bands to size), `customers` (channel ids, masked phone, tier, consent), `orders`, `order_lines`, `order_events` (status timeline), `draft_orders`, `return_requests`, `handoff_tickets`, `conversations`, `turns`, `turn_traces`.
- [ ] Generator `src/fashioncs/data/generate.py` with a fixed seed. **A SKU is a variant** (style + size + color), matching the brief's 200-400 SKUs: 250-350 SKUs over about 60-80 styles across 8-10 categories (shirts, polos, trousers, jeans, dresses, skirts, blazers, knitwear, outerwear, accessories), stock skewed so some size-color-location combinations are zero, 6-10 promotions with overlapping and expired windows, 500 customers (a VIP slice with many orders), 2,000 orders across all statuses.
- [ ] `shipping_rules` table (zone by city and district, method, fee, lead time range).
- [ ] Synthetic PII rules: names from Faker `vi_VN`; phone numbers in a reserved pattern (`0900 000 xxx` style range flagged as fake in config); addresses are invented street names on real city and district names only.
- [ ] Knowledge source files: `knowledge/policy/<doc_id>/r<N>.md` revisions (returns, exchange, warranty, shipping, payment, privacy, loyalty), each with clause ids, `depends_on` links, half-open effective dates (Vietnam-local) and its own `params` (return window days and `window_start`, exchange window days, free-shipping threshold, sale-item exclusions) in front matter; every clause also carries its authored customer rendering (Vietnamese and English, with `{{param}}` slots) and, when it decides eligibility, its typed conditions, outcomes and authored conditional wording; `knowledge/faq.md`, `knowledge/size_guide.md`, `knowledge/care_guide.md` with an authored answer per entry or section; the returns policy has a superseded revision with a different return window, and seeded orders fall on both sides of the change, including one placed at 23:59 Vietnam time on the eve of the change, one on the first day of the new revision, and one not yet delivered.
- [ ] Data validation script: referential integrity, every variant has a price, promotions resolve without ambiguity, every policy number in prose is a `{{param:...}}` reference resolved from its own revision, revisions of one document do not overlap in effective range, every clause has an authored rendering whose slots all resolve, every decision-bearing clause has typed conditions, `depends_on` has no missing targets or cycles, SKU count within 250-350.
- [ ] `uv run fashioncs seed` loads everything into Postgres idempotently.

## Success criteria

- Same seed gives byte-identical output (hash check in a test).
- Validation script reports zero errors; at least 15% of size-color-location cells are zero stock; at least one style is inactive; at least one expired promotion exists.
- No real brand, person or phone number appears (fake-range check on all phones).

## Tests

- Unit: generator determinism, promotion resolver edge cases (stacking, expiry boundaries), validation rules.
- Integration: seed into the compose Postgres and count rows per table.

## Risks

- Data too clean: the generator includes deliberate oddities (discontinued styles, size gaps, a promo ending today, a store with zero stock for a whole category).
