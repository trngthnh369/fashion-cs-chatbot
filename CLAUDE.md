# Do not touch

- Nothing from any external or employer workspace is read or copied into this repo; no employer names, code, data or meeting content.
- No secrets in the repo: keys live only in a local `.env` (gitignored); never print key values.
- Do not create a git remote, push, or connect to any real Facebook page without asking the owner.
- All data is synthetic: no real brands, customers, phone numbers or addresses.

# Definition of Done

- Stop for owner approval after `/plan` and before any `/cook`.
- A code change is done when the `verify` skill passes. Say what it did not reach.

# Principles to read first

- A product or conversation decision: `docs/PRODUCT.md`.
- A security-relevant change or review: `docs/threat-model.md`. Its lines are claims to check against the code; it never lowers a finding's severity.

<!-- docs-layer begin (managed by /docs-init — edit outside markers only) -->
## Docs (cohesion layer)
Before a multi-file task: Read docs/codebase-summary.md.
By phase: implement/review→code-standards.md
Docs stale relative to code → say so clearly, suggest /docs-update.
<!-- docs-layer end -->
