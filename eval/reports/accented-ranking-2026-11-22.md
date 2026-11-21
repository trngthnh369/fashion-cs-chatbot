# Accented-mode ranking on dev: causes and the dense hub penalty (2026-11-22)

Build `b-9a63cb490de2f86acc5c`, generation 1 (bge-m3 int8), cache encoder, deterministic path; no paid API, no new embeddings.
Accented-mode fusion (`policy_faq:accented`) is dense only, so ranking quality there is the dense order.

## The dev queries whose evidence is not ranked first (accented variant, kb answerable)

77 of 118 put the evidence first; 41 do not (cosines are the chunk's raw dense score).

| item | RR | evidence (cosine) | ranked first instead (cosine) |
|---|---|---|---|
| pb-017 | 0.50 | PAY-1.2 [policy] 0.622 | FAQ-003 [faq] 0.636 |
| pb-036 | 0.25 | LOY-1.4 [policy] 0.566 | RET-2.4 [policy] 0.603 |
| pb-039 | 0.50 | FAQ-020 [faq] 0.513 | FAQ-017 [faq] 0.535 |
| pb-044 | 0.33 | PRV-1.3 [policy] 0.573 | FAQ-006 [faq] 0.591 |
| pb-045 | 0.00 | PRV-1.3 [policy] 0.506 | PRV-1.2 [policy] 0.586 |
| pb-046 | 0.50 | FAQ-001 [faq] 0.567 | FAQ-009 [faq] 0.579 |
| pb-047 | 0.33 | FAQ-001 [faq] 0.410 | FAQ-009 [faq] 0.461 |
| pb-048 | 0.50 | FAQ-001 [faq] 0.533 | FAQ-009 [faq] 0.540 |
| pb-084 | 0.25 | FAQ-016 [faq] 0.566 | FAQ-009 [faq] 0.600 |
| pb-103 | 0.50 | SZG-3 [size_guide] 0.539 | SZG-2 [size_guide] 0.544 |
| pb-105 | 0.50 | SZG-4 [size_guide] 0.610 | SZG-7 [size_guide] 0.666 |
| pb-211 | 0.33 | PAY-1.3 [policy] 0.541 | FAQ-009 [faq] 0.570 |
| pb-212 | 0.25 | PAY-1.4 [policy] 0.499 | FAQ-004 [faq] 0.546 |
| pb-213 | 0.33 | LOY-1.1 [policy] 0.522 | RET-2.4 [policy] 0.539 |
| pb-214 | 0.00 | LOY-1.4 [policy] 0.578 | FAQ-014 [faq] 0.617 |
| pb-218 | 0.50 | FAQ-012 [faq] 0.532 | CARE-5 [care_guide] 0.535 |
| pb-221 | 0.25 | SZG-3 [size_guide] 0.579 | SZG-2 [size_guide] 0.624 |
| pb-222 | 0.50 | SZG-6 [size_guide] 0.513 | SZG-7 [size_guide] 0.516 |
| pa-001 | 0.00 | RET-1.1 [policy] 0.537 | FAQ-009 [faq] 0.623 |
| pa-002 | 0.25 | RET-1.1 [policy] 0.608 | FAQ-016 [faq] 0.651 |
| pa-003 | 0.00 | RET-1.1 [policy] 0.519 | FAQ-002 [faq] 0.571 |
| pa-006 | 0.25 | RET-2.1 [policy] 0.616 | FAQ-009 [faq] 0.621 |
| pa-010 | 0.50 | RET-2.1 [policy] 0.614 | PAY-1.3 [policy] 0.647 |
| pa-013 | 0.20 | RET-2.2 [policy] 0.616 | FAQ-009 [faq] 0.644 |
| pa-020 | 0.50 | RET-2.2 [policy] 0.621 | RET-3.2 [policy] 0.639 |
| pa-021 | 0.33 | RET-2.2 [policy] 0.609 | FAQ-009 [faq] 0.640 |
| pa-026 | 0.20 | RET-2.2 [policy] 0.585 | FAQ-009 [faq] 0.625 |
| pa-040 | 0.33 | RET-2.4 [policy] 0.571 | RET-2.3 [policy] 0.599 |
| pa-048 | 0.33 | RET-3.1 [policy] 0.638 | SHP-1.3 [policy] 0.668 |
| pa-059 | 0.33 | EXC-1.1 [policy] 0.612 | EXC-1.3 [policy] 0.659 |
| pa-066 | 0.00 | EXC-1.2 [policy] 0.485 | FAQ-006 [faq] 0.656 |
| pa-069 | 0.50 | EXC-1.2 [policy] 0.654 | FAQ-006 [faq] 0.661 |
| pa-076 | 0.50 | EXC-1.3 [policy] 0.647 | FAQ-006 [faq] 0.663 |
| pa-081 | 0.20 | EXC-1.4 [policy] 0.519 | EXC-1.3 [policy] 0.601 |
| pa-090 | 0.50 | WAR-1.1 [policy] 0.608 | WAR-1.2 [policy] 0.641 |
| pa-100 | 0.12 | WAR-1.3 [policy] 0.569 | FAQ-001 [faq] 0.619 |
| pa-181 | 0.25 | RET-2.1 [policy] 0.520 | RET-2.3 [policy] 0.535 |
| pa-182 | 0.17 | RET-2.2 [policy] 0.543 | RET-3.1 [policy] 0.580 |
| pa-186 | 0.12 | EXC-1.4 [policy] 0.507 | FAQ-006 [faq] 0.618 |
| pa-187 | 0.17 | WAR-1.3 [policy] 0.515 | FAQ-005 [faq] 0.559 |
| pa-188 | 0.00 | WAR-1.2 [policy] 0.519 | WAR-1.1 [policy] 0.600 |

### Causes, grouped

| cause | items |
|---|---|
| a sibling clause of the same document wins (eo vs mông for "hông", "Khi chưa chắc size" vs "Cách đọc bảng size") | 18 |
| an FAQ entry beats the policy clause that holds the answer | 18 |
| another policy clause wins | 4 |
| a care guide beats an FAQ | 1 |

The most frequent winner is FAQ-009 ("Mình có thể giữ hàng ở cửa hàng để qua thử không?", 10 times), then FAQ-006 (5): short, generic entries phrased like a customer question, close to everything.
Their hub score (mean cosine to every other non-product chunk) is among the highest of the 69 chunks: FAQ-009 0.604 (the top), FAQ-006 and FAQ-011 0.593 (range 0.453 to 0.604, median 0.539).

## Candidates (measured offline on records collected once through `collect`, then confirmed on the real path)

- **Field boost for clause titles** (the title-trigram fuzzy channel at weights 0.01 to 0.1 in the accented mode): lowers accented MRR at every weight (0.01: 0.7268). Rejected.
- **Fusion weights per mode**: the lexical channel at 0.01 to 0.08 and the char-trigram channels of the typo study (`typo-mrr-diagnosis-2026-11-22.md`) lower every accented-mode variant. Rejected.
- **Chunk boundaries and titles in the indexed text**: already present (each chunk starts with its `section_path`, document title > clause title). A variant that drops the shared FAQ heading or the question phrasing from the embedded text is unmeasured: it needs a re-embed of the doc text with the local live model (same generation, not a new one) and a refreshed embedding cache. Not built.
- **Dense hub penalty** (built; shipped at weight 0 by coordinator decision after the test look, see the end of this report): order the dense list by `cosine - w x hub(chunk)`, hub = mean cosine to every other non-product chunk of the build (accented vectors). Ordering only; the signals and the answer decision keep the raw cosine.
  The gain holds from w 0.125 to 0.175. The weight was frozen at 0.155 by the pooled `tune_fusion` objective within the 0.005 tolerance; the window where typo passes with no drop is 0.152 to 0.155, one item at each edge (pa-021 typo enters at 0.152, pa-081 typo loses recall at 0.156).
  10 items improve and 4 to 8 worsen per variant; the displaced first-place winners are mostly FAQ-009 and FAQ-006.
  The `policy` route (the `lookup_policy` tool) keeps weight 0 on purpose: the golden set has no item on that route, so the penalty is unmeasured there.
  The runtime hub scores of the build equal the study's (69 chunks, FAQ-009 0.604, median 0.539), pinned by `test_the_accented_dense_order_carries_the_build_hub_penalty`.
- No candidate needs a new embedding generation.

## Dev, real path (`fashioncs eval retrieval`)

| variant | before (recall@5 / MRR) | after |
|---|---|---|
| accented | 0.911 / 0.7551 | 0.911 / 0.7778 |
| teencode | 0.890 / 0.7385 | 0.898 / 0.7581 |
| typo | 0.920 / 0.7425 | 0.920 / 0.7542 |
| no_accent, english | unchanged | unchanged |

No dev metric of any variant falls; the deterministic dev gate passes (floor cells reported).
End-to-end oracle (perfect understanding, no model call): the strict gate passes; accented, no_accent and teencode MRR 0.7778, typo 0.7542.

## Test split, the single pre-registered look (base w 0 and candidate in one run)

| variant | base (recall@5 / MRR) | candidate |
|---|---|---|
| accented | 0.917 / 0.7217 | 0.926 / 0.7338 |
| no_accent | 0.685 / 0.4411 | 0.685 / 0.4411 |
| teencode | 0.879 / 0.7206 | 0.887 / 0.7275 |
| typo | 0.909 / 0.7328 | 0.917 / 0.7415 |
| english | 0.903 / 0.7513 | 0.903 / 0.7513 |

- Replicates: accented-mode kb MRR and recall rise in all three variants.
- Fails the pre-registered "no metric falls by more than 0.005" on a non-gated diagnostic: `hard_negative_evidence_recall5` accented 0.8456 -> 0.8382, teencode 0.8235 -> 0.8162.
- On test the gate fails for base and candidate alike: accented kb MRR (0.72 to 0.73) and typo (0.73 to 0.74) are below 0.75, and no_accent off-topic wrong is over budget. Dev's 0.755 was optimistic: accented-mode ranking is short of the gate on held-out data, with or without the penalty.

## Decision

Coordinator, 2026-11-22: `dense_hub` `policy_faq:accented` is 0 in `g1.json`; the code and its tests stay.
The pre-registered criterion failed on test, and a typo pass inside a 0.152 to 0.155 window is fitting dev, not a fix.
Next candidate: drop the shared FAQ heading from the embedded text and re-embed locally (generation 1, a new build).
