# C2 typo repair: keyless parts and the oracle upper bound (2026-12-05)

Candidate C2 of `docs/research/protonx-rag-2026-12.md`: the understanding call may fix one mistyped word of an accented message, and code accepts the fix only by rule (`src/fashioncs/knowledge/spelling.py`, wired into `knowledge.restore.align`).
Dev split only, generation 1 (build `b-9a63cb490de2f86acc5c`), committed embedding cache, no model call, no download.

## What this number is, and is not

- It is an **upper bound under a perfect model**: for each dev typo variant the "model" proposes the golden accented query, code keeps what `restore.normalize_query` accepts, and retrieval runs the served path (`retrieval_eval.collect(restored=...)`, which passes `normalized_query` to `Retriever.candidates`).
- It is **not** the deterministic cell `typo.kb_mrr` of `eval/known_gaps.yaml`, and it does not close that gap (coordinator decision 2026-12-05: the deterministic cell closes only when the deterministic metric itself reaches 0.75).
- It is **not** an end-to-end measurement either: a real model's proposals are measured only by the paid `fashioncs eval e2e --split dev` run, which waits for a coordinator go.

## Acceptance rule on dev

- 338 dev typo texts; the rule accepts the golden original for 333.
  The 5 others: 3 refused on purpose ("aLnh" moved the capital letter; "choà" is itself a well-formed syllable in the old tone placement; "helol shop 👋" carries no diacritics, and repair is off for unaccented text), and 2 texts the typo generator left unchanged.
- No word of the knowledge base or of the dev accented queries is repairable (`test_no_correct_word_of_the_knowledge_base_or_dev_is_repairable`), so no one-edit proposal can replace any of them.
- Independent check, not committed (the source is gitignored research data): the shape check accepts every real word among 1,426 distinct accented words of the ProtonX lecture subtitles; the 73 it rejects are speech-recognition fragments and slips ("đâ", "thìở", "nhưững") plus the loanword "vectơ".
  The review found the rhyme list missing `qu` + `y` rhymes ("Quỳnh", "quýt"), `uêu` and `yêng`; fixed, and pinned by `test_attested_syllables_are_syllables`.

## Result (typo variant, dev, kb answerable queries)

| cell | deterministic | oracle (perfect model, code-checked) |
|---|---|---|
| kb recall@5 | 0.9025 | 0.9195 |
| kb MRR | 0.7449 (interval 0.674-0.809) | 0.7653 (interval 0.690-0.824) |
| product recall@5 | 0.9778 | 0.9556 |
| hard negative wrong | 0.0353 | 0.0471 |
| false abstain | 0.0089 | 0.0045 |

- Every oracle cell equals the dev accented cell exactly: an accepted repair gives back the accented text, so the typo variant then reads as the accented one.
  The product recall and hard-negative moves are therefore the accented variant's own values (which pass the gate), not a side effect of the rule.
- Against the pre-registration (the note's C2 section): the ceiling 0.7653 clears 0.755 and equals the accented figure, and the rule accepts no change to a correct word.
  The pre-registered test is the end-to-end one, with a real model; this oracle only shows the rule does not stand in its way.

## Changes in this slice

- `knowledge/spelling.py`: the NFC syllable shape check, `FOREIGN_WORDS` (calibrated on the knowledge base and dev, never test), `one_edit`, `repairable`, `repairs_word`.
- `knowledge/restore.py`: `align` accepts a repair in accented text only; unaccented text is unchanged.
- `engine/understanding.py`: an accented message with a word the shape check rejects now goes through normalization (a brand or English word does too; the same per-word rule applies to it).
- `tools/ports.py`: the port accepts the same repairs, so any caller is held to the rule.
- `llm/prompts/understand.md` (separate commit): the model is asked to fix one slip in a word that is not a word, and never to change a real word.
  It changes every understanding call; no end-to-end number had been recorded before it, so none goes stale.
- A repaired word can gain a negation the raw text lacks ("kohng" -> "không"); the retriever then sees the raw and normalized negations differ and downgrades the decision to CLARIFY (`retrieval/search.py`).
