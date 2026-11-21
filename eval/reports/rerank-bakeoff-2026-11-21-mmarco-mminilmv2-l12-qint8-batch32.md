# Reranker bake-off (rerank-bakeoff-2026-11-21-mmarco-mminilmv2-l12-qint8)

Pass rule (fixed before scoring): A candidate closes the gap when one ordering, on the dev split: brings no_accent kb recall@5 to at least 0.90 and MRR to at least 0.75 with a gap of at most 0.05 to accented; leaves no other metric of any variant worse than the baseline by more than the gate's 0.005 tolerance; keeps every error budget; and adds at most 200 ms p95 per query. 'Gate passes' is said only when gate() returns no failure at all (teencode and typo fail today on their own).

Dev split only; 69 policy/FAQ chunks; build `b-fdfd86d07f722dbfc490`; recall@5 / MRR on kb answerable queries.

| Ordering | accented | no_accent | teencode | typo | english |
|---|---|---|---|---|---|
| baseline (fused) | 0.911 / 0.755 | 0.597 / 0.424 | 0.890 / 0.739 | 0.919 / 0.742 | 0.903 / 0.802 |
| mmarco-mminilmv2-l12-qint8 top8 | 0.869 / 0.679 | 0.568 / 0.382 | 0.869 / 0.671 | 0.852 / 0.651 | 0.852 / 0.654 |
| mmarco-mminilmv2-l12-qint8 corpus | 0.775 / 0.610 | 0.292 / 0.221 | 0.712 / 0.568 | 0.725 / 0.574 | 0.775 / 0.582 |
| mmarco-mminilmv2-l12-qint8 corpus_folded | 0.775 / 0.610 | 0.390 / 0.244 | 0.712 / 0.568 | 0.725 / 0.574 | 0.767 / 0.577 |
| mmarco-mminilmv2-l12-qint8 corpus_unaccented_only | 0.911 / 0.755 | 0.284 / 0.214 | 0.890 / 0.739 | 0.919 / 0.742 | 0.903 / 0.804 |
| mmarco-mminilmv2-l12-qint8 corpus_folded_unaccented_only | 0.911 / 0.755 | 0.381 / 0.237 | 0.890 / 0.739 | 0.919 / 0.742 | 0.894 / 0.800 |

Added latency per query, one query at a time, ms p50 / p95 (top8 | corpus):

| Model | accented | no_accent | teencode | typo | english |
|---|---|---|---|---|---|
| mmarco-mminilmv2-l12-qint8 | 241.2/338.1 \| 2879.5/3401.5 | 325.6/586.3 \| 3277.3/3727.5 | 288.7/429.6 \| 3290.8/3999.1 | 316.6/460.5 \| 3392.6/4137.9 | 274.5/371.8 \| 3363.9/4290.5 |

Verdicts:

- mmarco-mminilmv2-l12-qint8: passing none; quality only none; batch drift 3.23e-01; 4126.8 s to score 73278 pairs.
- Baseline gate failures: no_accent.kb_recall5, no_accent.kb_mrr, no_accent.variant_gap, teencode.kb_recall5, teencode.kb_mrr, typo.kb_mrr.
- Pool mismatches (SQL clause not in the corpus): 0.
