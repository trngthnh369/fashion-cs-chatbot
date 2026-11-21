# Reranker bake-off (rerank-bakeoff-2026-11-21-mmarco-mminilmv2-l12-qint8)

Pass rule (fixed before scoring): A candidate closes the gap when one ordering, on the dev split: brings no_accent kb recall@5 to at least 0.90 and MRR to at least 0.75 with a gap of at most 0.05 to accented; leaves no other metric of any variant worse than the baseline by more than the gate's 0.005 tolerance; keeps every error budget; and adds at most 200 ms p95 per query. 'Gate passes' is said only when gate() returns no failure at all (teencode and typo fail today on their own).

Dev split only; 69 policy/FAQ chunks; build `b-fdfd86d07f722dbfc490`; recall@5 / MRR on kb answerable queries.

| Ordering | accented | no_accent | teencode | typo | english |
|---|---|---|---|---|---|
| baseline (fused) | 0.911 / 0.755 | 0.597 / 0.424 | 0.890 / 0.739 | 0.919 / 0.742 | 0.903 / 0.802 |
| mmarco-mminilmv2-l12-qint8 top8 | 0.869 / 0.689 | 0.576 / 0.380 | 0.877 / 0.666 | 0.852 / 0.669 | 0.886 / 0.645 |
| mmarco-mminilmv2-l12-qint8 corpus | 0.775 / 0.606 | 0.309 / 0.221 | 0.737 / 0.573 | 0.746 / 0.590 | 0.801 / 0.571 |
| mmarco-mminilmv2-l12-qint8 corpus_folded | 0.775 / 0.606 | 0.373 / 0.229 | 0.737 / 0.573 | 0.746 / 0.590 | 0.792 / 0.568 |
| mmarco-mminilmv2-l12-qint8 corpus_unaccented_only | 0.911 / 0.755 | 0.301 / 0.219 | 0.890 / 0.739 | 0.919 / 0.742 | 0.903 / 0.804 |
| mmarco-mminilmv2-l12-qint8 corpus_folded_unaccented_only | 0.911 / 0.755 | 0.364 / 0.228 | 0.890 / 0.739 | 0.919 / 0.742 | 0.894 / 0.801 |

Added latency per query, one query at a time, one pair per run, ms p50 / p95 (top8 | corpus); free RAM at timing is listed per model in the verdicts:

| Model | accented | no_accent | teencode | typo | english |
|---|---|---|---|---|---|
| mmarco-mminilmv2-l12-qint8 | 303.5/432.5 \| 2268.4/2787.8 | 333.0/524.5 \| 2289.9/2986.6 | 325.1/404.2 \| 2427.2/2680.4 | 315.0/511.1 \| 2502.2/3639.5 | 327.0/537.1 \| 2361.6/3402.5 |

Verdicts:

- mmarco-mminilmv2-l12-qint8: passing none; quality only none; incomplete none; scored one pair per run, 1062/1062 queries in 3107.3 s; batch-32 drift (diagnostic) 0.78 logits; free RAM at timing 0.36 GB.
- Baseline gate failures: no_accent.kb_recall5, no_accent.kb_mrr, no_accent.variant_gap, teencode.kb_recall5, teencode.kb_mrr, typo.kb_mrr.
- Pool mismatches (SQL clause not in the corpus): 0.
