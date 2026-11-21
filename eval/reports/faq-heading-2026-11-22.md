# FAQ text without the shared heading, re-embedded: rejected on dev (2026-11-22)

Coordinator decision 2026-11-22: drop the FAQ heading boilerplate from the embedded text, re-embed locally with bge-m3 (generation 1, a new build), pre-register the criterion before measuring, test split once at the end.
The criterion is in `plans/261119-k7q2-fashion-cs-chatbot/phase-03-rag.md` ("FAQ text without the shared heading, re-embedded"), written before the code change.
No paid API; no download (the int8 bge-m3 files were already in the local Hugging Face cache).

## What was built and measured

- Candidate: a separate `Chunk.embedding_text`, where an FAQ chunk leaves out `Câu hỏi thường gặp > ` and keeps the question title and the answer. `Chunk.text` (the lexical tsv, the signals and the served answer) was unchanged. Only the vector inputs moved: `text_hash`, `unaccented_text`, `indexer.vector_inputs`, `cache.cache_inputs` and the bake-off encoder.
- `embed-cache refresh` added 40 rows (20 FAQ entries, accented and unaccented) and dropped the 40 old ones; the other 3503 rows stayed bit-identical.
- Candidate build `b-04b80fa5e2db5d08900b` (135 chunks, 262 vectors, `publish=False`). Base build `b-9a63cb490de2f86acc5c`. Both were scored in one run on the same code, each pinned by build id. The dev pointer never moved.

## Dev (kb recall@5 / MRR)

| variant | base | candidate |
|---|---|---|
| accented | 0.911 / 0.7551 | 0.911 / 0.7497 |
| no_accent | 0.597 / 0.4237 | 0.597 / 0.4237 |
| teencode | 0.890 / 0.7385 | 0.890 / 0.7362 |
| typo | 0.919 / 0.7425 | 0.919 / 0.7346 |
| english | 0.903 / 0.8023 | 0.886 / 0.7871 |

- (a) fails: the mean accented-mode kb MRR falls from 0.7454 to 0.7402.
- (b) fails: 11 cells worsen beyond 0.005:
  - accented: kb_mrr.
  - teencode: kb_ndcg10, and hard_negative_wrong 0 -> 0.0118.
  - typo: kb_mrr, kb_ndcg10, hard_negative_evidence_recall5 0.8607 -> 0.8443, and hard_negative_wrong 0.0235 -> 0.0353.
  - english: kb_recall5 0.9025 -> 0.8856, kb_mrr 0.8023 -> 0.7871, kb_ndcg10, and hard_negative_evidence_recall5.
- Control holds: `product_recall5` and `product_off_topic_wrong` are equal between the arms.
- Per the pre-registration the slice stopped here. The test split was not looked at.

## Diagnostic: the batch-noise floor of a re-embed

The int8 encoder's output depends on the batch a text is embedded in, because activation quantization is dynamic.
- The same text embedded alone and inside a batch of six agrees at cosine 0.983.
- The same batch run twice agrees at 1.0.
- A text embedded alone twice is identical.
- Re-embedding the 20 old FAQ texts live in the refresh's batch layout gives vectors at cosine 0.976 to 0.984 (mean) against the cached ones.

The accented-mode dense order was re-scored offline from the candidate build's rows with three sets of FAQ vectors.
The offline scoring reproduces the real path exactly for base and candidate in accented, teencode and typo. English uses another query path and is left out.

| arm (kb MRR) | accented | teencode | typo | mean |
|---|---|---|---|---|
| base: old text, cached vectors | 0.7551 | 0.7385 | 0.7425 | 0.7454 |
| control: old text, re-embedded | 0.7569 | 0.7281 | 0.7402 | 0.7417 |
| candidate: new text, re-embedded | 0.7497 | 0.7362 | 0.7346 | 0.7402 |

- Re-embedding unchanged text moves teencode MRR by 0.010, twice the tolerance.
- The text effect (candidate against control) is a mean of -0.0015, inside that noise.
- The heading does not make the FAQ entries hubs. Their mean hub score goes from 0.539 to 0.537, and FAQ-009 stays at 0.604. The short question phrasing is what pulls them close to every query.

## What follows

- Rejected and reverted as pre-registered: `chunks.py`, `indexer.py`, `cache.py`, `bakeoff.py` and the committed cache were restored to HEAD. The dev index stays `b-9a63cb490de2f86acc5c` (current). The unpublished candidate build stays in the database, not deleted.
- With this encoder, any experiment that re-embeds part of the corpus cannot be judged at a 0.005 tolerance, because the batch noise alone is larger.
- Serving embeds one query at a time (batch 1). The cached query vectors were embedded in batches of 16, so the deterministic eval scores query vectors that differ from the served ones at cosine about 0.985.
- Proposal, not built: make the encoding batch-invariant. Embed every text alone (batch 1, deterministic), and re-embed the whole cache with the same int8 model file: 262 docs at about 145 ms plus 3281 queries at about 57 ms, about 4 minutes of CPU, about 7.3 MB of vectors.
  Vector rows are keyed by `text_hash` (pipeline version plus text), so new vectors for unchanged texts cannot sit beside the old ones in `kb_vectors_g1`. That makes it a new embedding generation (same model, batch-invariant encoding, a new vector table and a re-baseline of the thresholds, fusion and the gate), for the coordinator to decide.
