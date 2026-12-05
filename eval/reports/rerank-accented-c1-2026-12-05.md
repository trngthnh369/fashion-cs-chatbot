# C1: cross-encoder rerank of the fused top 8, accented query mode (2026-12-05)

Candidate C1 of `docs/research/protonx-rag-2026-12.md`, run on the coordinator's go of 2026-12-05.
Dev split only; no paid call; no download (gte and bge were already in the local Hugging Face cache, checked before loading).
Per-model score tables (gitignored): `.claude/artifacts/rerank-c1/`; full cells: `eval/reports/rerank-accented-c1-2026-12-05.json`.

## Verdict

**C1 fails its pre-registered rule, for both models.**
- gte: the quality half fails (mean accented-mode kb MRR down 0.053 on generation 1, 0.056 on generation 2).
- bge: the quality gain is large (mean accented-mode kb MRR up 0.056 on both generations), but the rule fails twice:
  - latency: top-8 rerank p95 1790 ms against the 200 ms budget;
  - one cell down by more than 0.005: `teencode.hard_negative_evidence_recall5`, -0.022 on generation 1 and -0.0054 on generation 2.
- Nothing is adopted; the reranker stays off (`FASHIONCS_RERANKER` unset), the gate and `eval/known_gaps.yaml` are unchanged.

The bge result is the first keyless signal well above the measured noise (a re-embed alone moved cells by about 0.010, batch-1 queries by up to 0.033), so what to do with it is a coordinator decision, listed at the end.

## Pre-registered rule (written before scoring, in the research note)

The mean accented-mode kb MRR (accented, teencode, typo) rises by at least 0.010 over the matching base, no cell of any variant goes down by more than 0.005, and the added p95 is at most 200 ms on an idle host.

## Method

- Arms: generation 1 (published build `b-9a63cb490de2f86acc5c`, committed embedding cache, `g1.json`) and generation 2 (unpublished build `b-dd9b93ab07d5206b1b16`, live encoder one text per call, `g2.json`), each without and with the reranker.
- Rerank scope: `policy_faq` records whose query mode is accented (the accented, teencode and typo variants); every other record keeps its fused order, so no_accent and english cells cannot move.
- The pool is the fused top 8; each clause takes the best logit over its chunks in force on the item's date (the bake-off `top8` arm and `search.rerank_top`); the query text is the cleaned, teencode-expanded raw query, as served.
- Scores: one pair per run (batch 1), so a pair's logit does not depend on its batch-mates or on the generation that asked for it; one table per model, 4,788 distinct pairs, no early stop.
- The bases reproduce the references exactly: generation 1 kb MRR accented 0.7653, teencode 0.7343, typo 0.7449 (batch-1 dev reference); generation 2 accented 0.7813, teencode 0.7204, typo 0.7542 (arm C of `generation-2-2026-11-22.md`).
- Generation 2 was collected on the accented-mode variants only, so its no_accent and english cells read 0 in the JSON and the no_accent gate failures listed there are an artefact of that, not a result.
- Latency: the served call, one batch over the top-8 chunks, 40 accented-mode queries after 3 warm-up, on this 8 GB host with about 0.7 GB free RAM (paging), so it is an upper bound.

## Results (dev, kb answerable; recall@5 / MRR)

| arm | accented | teencode | typo | mean MRR delta | worst cell |
|---|---|---|---|---|---|
| g1 base | 0.920 / 0.7653 | 0.881 / 0.7343 | 0.903 / 0.7449 | | |
| g1 + gte | 0.894 / 0.6958 | 0.928 / 0.6910 | 0.911 / 0.6995 | -0.053 | accented kb MRR -0.070 |
| g1 + bge | 0.936 / 0.8316 | 0.911 / 0.8075 | 0.898 / 0.7731 | +0.056 | teencode hard-negative evidence recall@5 -0.022 |
| g2 base | 0.911 / 0.7813 | 0.881 / 0.7204 | 0.890 / 0.7542 | | |
| g2 + gte | 0.898 / 0.6965 | 0.928 / 0.6864 | 0.920 / 0.7063 | -0.056 | accented kb MRR -0.085 |
| g2 + bge | 0.920 / 0.8284 | 0.920 / 0.8062 | 0.907 / 0.7899 | +0.056 | teencode hard-negative evidence recall@5 -0.0054 |

Top-8 rerank latency (ms): gte p50 761 / p95 993; bge p50 1453 / p95 1790.

What the deterministic gate would say (information only; nothing was adopted):
- g1 + bge: `typo.kb_mrr` 0.7731 passes, and the teencode cells pass, but `typo.kb_recall5` drops to 0.8983 (from 0.9025) and blocks; one blocking cell is traded for another, as generation 2 did on 2026-11-22.
- g2 + bge: accented, teencode and typo cells all pass (typo 0.907 / 0.7899).
- The other moved cells: kb nDCG@10 up on all three variants; hard-negative evidence recall@5 up on accented and typo; decisions, product and off-topic cells do not move (the rerank changes the order only).

## Why it differs from the 2026-11-21 bake-off

That bake-off judged no_accent only, where bge's top 8 lowered MRR (0.417 against 0.424); gte and bge stopped there and were never scored here.
On accented-mode queries the right clause is usually already in the fused top 8 and only its rank is wrong, which is what a cross-encoder fixes.

## Decisions for the coordinator

1. Whether the bge signal is worth a latency slice: the 200 ms budget is about 9x below the measured p95 on a paging host.
   Keyless levers, none measured: an idle-host measurement, a shorter `max_length` (512 now), reranking the top 5 instead of 8, a different thread count.
   Any change of the arm is a new pre-registration.
2. Whether the `teencode.hard_negative_evidence_recall5` drop (generation 2: 0.0054, just past the 0.005 tolerance) is a cell the rule should hold; the rule as written says yes, so it fails.
3. Whether C3 (lexical-pool cascade, expected weak) still runs: the packet said "C3 after C1 if C1 does not move the metric"; C1 moved the metric but failed its rule.
