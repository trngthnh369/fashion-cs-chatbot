# Reranker bake-off (rerank-bakeoff-2026-11-21-gte-multilingual-reranker-base-int8)

Pass rule (fixed before scoring): A candidate closes the gap when one ordering, on the dev split: brings no_accent kb recall@5 to at least 0.90 and MRR to at least 0.75 with a gap of at most 0.05 to accented; leaves no other metric of any variant worse than the baseline by more than the gate's 0.005 tolerance; keeps every error budget; and adds at most 200 ms p95 per query. 'Gate passes' is said only when gate() returns no failure at all (teencode and typo fail today on their own).

Dev split only; 69 policy/FAQ chunks; build `b-fdfd86d07f722dbfc490`; recall@5 / MRR on kb answerable queries.

| Ordering | accented | no_accent | teencode | typo | english |
|---|---|---|---|---|---|
| baseline (fused) | 0.911 / 0.755 | 0.597 / 0.424 | 0.890 / 0.739 | 0.919 / 0.742 | 0.903 / 0.802 |
| gte-multilingual-reranker-base-int8 top8 (704 keys missing) | not scored | 0.538 / 0.319 | not scored | not scored | not scored |
| gte-multilingual-reranker-base-int8 corpus (704 keys missing) | not scored | 0.237 / 0.151 | not scored | not scored | not scored |
| gte-multilingual-reranker-base-int8 corpus_folded (704 keys missing) | not scored | 0.347 / 0.217 | not scored | not scored | not scored |
| gte-multilingual-reranker-base-int8 corpus_unaccented_only (1 keys missing) | not scored | 0.229 / 0.144 | not scored | not scored | not scored |
| gte-multilingual-reranker-base-int8 corpus_folded_unaccented_only (1 keys missing) | not scored | 0.339 / 0.210 | not scored | not scored | not scored |

Added latency of the top-8 pool per query, one query at a time, one pair per run, ms p50 / p95; the last column is the mean time to score one query against the whole corpus, a lower bound on that pool's p95. Free RAM at timing is listed per model in the verdicts.

| Model | accented | no_accent | teencode | typo | english | corpus (mean) |
|---|---|---|---|---|---|---|
| gte-multilingual-reranker-base-int8 | 999.3/1462.0 | 1845.7/8530.3 | 1323.5/2207.4 | 1108.4/2402.8 | 1187.8/2052.7 | 6054.1 |

On this 8 GB host, scoring one query against the whole corpus takes seconds (the corpus column), so the corpus arms cannot meet the 200 ms budget whatever their quality; only the top8 arm is a live option (coordinator note 2026-11-21).

Verdicts:

- gte-multilingual-reranker-base-int8: passing none; quality only none; incomplete ['top8', 'corpus', 'corpus_folded', 'corpus_unaccented_only', 'corpus_folded_unaccented_only']; scored one pair per run, 357/1062 queries in 1555.9 s; batch-32 drift (diagnostic) 1.45 logits; free RAM at timing 0.07 GB.
  - fails the quality half of the pass rule, remaining variants not scored (budget): best no_accent recall@5 0.538 is under 0.8 once the no_accent block is scored
- Baseline gate failures: no_accent.kb_recall5, no_accent.kb_mrr, no_accent.variant_gap, teencode.kb_recall5, teencode.kb_mrr, typo.kb_mrr.
- Pool mismatches (SQL clause not in the corpus): 0.
