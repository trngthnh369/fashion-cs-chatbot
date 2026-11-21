# Generation 2: batch-independent doc vectors (2026-11-22)

Coordinator decision 2026-11-22: build generation 2 (the same int8 bge-m3 file, every doc embedded alone, `kb_vectors_g2`), pre-register before measuring, tune on dev only, compare with the batch-1 numbers, keep the test split frozen.
This was the last retrieval-tuning slice for now.
The criterion is in `plans/261119-k7q2-fashion-cs-chatbot/phase-03-rag.md` ("Generation 2"), and it was written before any generation 2 vector existed.
No paid API and no download (the model files were already in the local Hugging Face cache). The writes went to Postgres (Docker on C:) and to `thresholds/g2.json`. The embedding cache on D: was not written.

## Verdict

- R1, determinism: **pass.** All 262 doc inputs, embedded alone twice and in one `encode` call over the whole list, are bit-identical. Live query vectors of generations 1 and 2 are bit-identical.
- R2: **fail.** Generation 2 after its one re-tune blocks on `typo.kb_recall5`, a cell generation 1 does not block on.
- Time-box outcome: typo still blocks, so typo is a known gap, the thresholds stay, and retrieval tuning stops.
- Generation 1 stays the active generation.

## Dev, one run, the same query vectors in every arm (kb recall@5 / MRR)

| variant | A generation 1 | B generation 2, g1 config | C generation 2, tuned |
|---|---|---|---|
| accented | 0.920 / 0.7653 | 0.911 / 0.7813 | 0.911 / 0.7813 |
| no_accent | 0.598 / 0.4237 | 0.606 / 0.4240 | 0.614 / 0.4171 |
| teencode | 0.881 / 0.7343 | 0.881 / 0.7204 | 0.881 / 0.7204 |
| typo | 0.903 / 0.7449 | 0.890 / 0.7542 | 0.890 / 0.7542 |
| english | 0.886 / 0.7835 | 0.903 / 0.8081 | 0.903 / 0.8102 |

- Arms:
  - A: generation 1 build `b-9a63cb490de2f86acc5c` with `g1.json`.
  - B: generation 2 build `b-dd9b93ab07d5206b1b16` (unpublished) with the generation 1 thresholds and fusion.
  - C: the same build with `g2.json`, the output of the one re-tune.
- Blocking cells:
  - A: `typo.kb_mrr`.
  - B and C: `typo.kb_recall5` (0.8898 against 0.90).
  - The floor cells (no_accent and teencode, gated end to end) are the same in all arms.
- C against A: 22 of 45 cells move.
  - The largest kb moves are english kb MRR +0.027, teencode kb MRR -0.014 and typo kb recall@5 -0.013.
  - Product recall@5 rises by up to 0.022.
  - Earlier work showed that re-embedding alone moves cells by 0.010 to 0.033, so these deltas are information, not a judgement per cell.
- The re-tune moved:
  - `policy_faq:unaccented` and `policy:unaccented` fusion, from dense 0 / lexical 0.25 to dense 0.25 / lexical 2.0;
  - product `dense_answer`, from 0.59 to 0.58.
  Everything else kept the generation 1 value.

## Known gap: typo

The gate stays strict (kb MRR 0.75, kb recall@5 0.90); typo misses it under both generations.
- Generation 1, active, batch-1 queries: typo kb MRR 0.7449 (interval 0.674 to 0.809, n 118). It is 0.0051 short; one item moving from rank 2 to rank 1 adds 0.0042.
- Generation 2: typo kb MRR 0.7542 passes, but typo kb recall@5 is 0.8898, 0.0102 short (about 1.2 of 118 items).
- Already tried in this phase, none clears it: a char n-gram channel, typo-tolerant lexical matching, repair before embedding, the dense hub penalty (weight 0), the FAQ text without its heading, and generation 2.

## State left behind

- Code: `EncoderSpec.max_batch` (left out of the fingerprint when unset, so generation 1's fingerprint is unchanged), `BGE_M3_ALONE`, `generation_2()`, migration 0007 and `KbVectorG2`, and `ops.tune_generation`. The tests cover the migration agreement, the batch policy and live determinism.
- Dev database: at revision 0007. The generation 2 build is unpublished. The pointer is on the generation 1 build.
- Open for the coordinator: keep generation 2 inactive as it is, or remove it. Removal means a downgrade, which deletes the generation 2 build rows and its table.

## Decision (coordinator, 2026-11-22)

Generation 2 stays inactive: nothing is downgraded or deleted.
It is the starting point for a later retrieval slice. There, typo kb MRR passes (0.7542), and typo kb recall@5 misses the 0.90 gate by about 1.2 of 118 items (0.8898).
Retrieval tuning is time-boxed out, and the next slice is Phase 5 offline.
