# Reranker bake-off summary (2026-11-21 to 2026-11-22)

Three Apache-2.0 cross-encoders, int8 ONNX, scored on the dev split over the 69 live policy/FAQ chunks (build `b-fdfd86d07f722dbfc490`).
Per-model reports: `rerank-bakeoff-2026-11-21-<model>.md` and `.json` in this folder.
**No candidate passes; the reranker stays off (`FASHIONCS_RERANKER` unset).**

## Pass rule (fixed before scoring)

One ordering must bring no_accent kb recall@5 to at least 0.90 and MRR to at least 0.75 with a gap of at most 0.05 to accented.
It must leave no other variant worse than the baseline by more than 0.005, keep every error budget, and add at most 200 ms p95 per query.

## Protocol

- Arms: `top8` re-orders the fused top 8 (the plan's design, 3.4); the four `corpus` arms re-rank the whole live corpus, with accent-folded documents and/or only for unaccented queries.
- One pair per run: the int8 exports quantize activations over the whole batch, so a pair's logit moves with its batch-mates (mMiniLM probe: up to 1.65 logits; the top-5 set differs for 69 of 120 queries between batch 1 and batch 32; the per-model reports' drift figure is a separate measurement over the corpus for one query). Every score is taken at batch 1; batch-32 drift is a diagnostic only.
- Early stop (coordinator, 2026-11-21): no_accent queries are scored first; if the best arm's no_accent recall@5 is under 0.80 once that block is done, the run stops and the other variants are not scored (budget). gte and bge stopped there; mMiniLM ran in full before the rule existed.

## Results (kb recall@5 / MRR)

Baseline (fused hybrid, generation 1): accented 0.911 / 0.755, no_accent 0.597 / 0.424 (0.5975 unrounded; the gate report rounds it to 0.598), teencode 0.890 / 0.739, typo 0.919 / 0.742, english 0.903 / 0.802.

| Model (size) | Arm | accented | no_accent | teencode | typo | english |
|---|---|---|---|---|---|---|
| mmarco-mMiniLMv2-L12 qint8 (119 MB) | top8 | 0.869 / 0.689 | 0.576 / 0.380 | 0.877 / 0.666 | 0.852 / 0.669 | 0.886 / 0.645 |
| | best corpus (corpus_folded) | 0.775 / 0.606 | 0.373 / 0.229 | 0.737 / 0.573 | 0.746 / 0.590 | 0.792 / 0.568 |
| gte-multilingual-reranker-base int8 (341 MB) | top8 | not scored | 0.538 / 0.319 | not scored | not scored | not scored |
| | best corpus (corpus_folded) | not scored | 0.347 / 0.217 | not scored | not scored | not scored |
| bge-reranker-v2-m3 int8 (571 MB) | top8 | not scored | 0.657 / 0.417 | not scored | not scored | not scored |
| | best corpus (corpus) | not scored | 0.428 / 0.272 | not scored | not scored | not scored |

- bge top8 is the only arm above the no_accent baseline recall (+6 points), but its MRR is below the baseline and it is 24 points short of the 0.90 gate (and of the 0.80 early-stop bar); its other variants were not scored.
- mMiniLM and gte top8 are below the baseline on no_accent; mMiniLM top8 is also below the baseline on every other variant.
- Re-ranking the whole corpus is worse than the fused order on no_accent for every model (0.347 to 0.428 against 0.597).

## Latency (added, ms; ranges across the five variants)

| Model | top8 p50 range | top8 p95 range | whole-corpus scoring | free RAM at timing |
|---|---|---|---|---|
| mMiniLM | 304-333 | 404-537 | p95 2680-3640 per query | 0.36 GB |
| gte | 999-1846 | 1462-8530 | mean 6054 per query | 0.07 GB |
| bge | 3183-6273 | 10672-25574 | mean 24129 per query | 0.10 GB |

**Caveat: these numbers were measured on an 8 GB host under heavy memory pressure** (0.07-0.36 GB free, about 2 GB in memory compression, the OS paging), so they are upper bounds, not the latency of a provisioned server.
They do not change the verdict: every model failed the quality half of the pass rule first, and even the smallest model's top-8 p95 is about twice the 200 ms budget.
Scoring a query against the whole corpus takes seconds on this host, which rules out the corpus arms whatever their quality; only the top8 arm was ever a live option (coordinator note, 2026-11-21).

## What follows

- The reranker code stays behind `FASHIONCS_RERANKER` (off by default), for the serving path only: a retriever given one re-orders the fused top 8 on `policy_faq` the way the `top8` arm did (same query text and chunk text; ties on the clause id rather than the canonical id); the answer decision is unchanged, and the Tier 1 gate never applies it.
- The unaccented gate is re-specified end to end, after the Phase 4 understanding step (applied 2026-11-22, `plans/261119-k7q2-fashion-cs-chatbot/phase-03-rag.md`); the deterministic 0.597 is kept as the reported floor.
