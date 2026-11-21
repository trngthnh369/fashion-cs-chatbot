# Typo kb MRR on dev: diagnosis and fix attempts (2026-11-22)

Dev split, published build `b-fdfd86d07f722dbfc490`, generation 1, cache encoder, deterministic path; no paid API.
Typo kb MRR is 0.742 against the 0.75 gate (accented 0.755).
**No retrieval change reached 0.75 without moving another cell down; nothing was adopted.**

## Per-query failure list (typo vs accented, answerable kb items, n = 118)

The golden typo variant swaps two adjacent letters in one word of the accented query.
11 items rank their evidence lower than the accented form, 8 rank it higher, 99 are unchanged (net loss 1.49 RR, 0.0126 MRR).
Ranks are the evidence's position in each channel (`-` = not in the list). RR is 0 when the evidence is outside the served top 8 (pb-214 accented).

| item | evidence | typed word | RR accented -> typo | dense rank | lexical rank | fuzzy (title) rank |
|---|---|---|---|---|---|---|
| pa-004 | RET-2.1 | nhiêu -> nihêu | 1.00 -> 0.20 | 1 -> 5 | 4 -> 4 | - -> - |
| pa-035 | RET-2.4 | refund -> rfeund | 1.00 -> 0.25 | 1 -> 4 | - -> - | - -> - |
| pa-056 | RET-3.2 | ship -> hsip | 1.00 -> 0.50 | 1 -> 2 | 11 -> 9 | - -> - |
| pb-056 | FAQ-005 | đang -> ađng | 1.00 -> 0.50 | 1 -> 2 | 7 -> 7 | - -> - |
| pa-020 | RET-2.2 | shop -> shpo | 0.50 -> 0.33 | 2 -> 3 | - -> - | - -> - |
| pa-090 | WAR-1.1 | phần -> pầhn | 0.50 -> 0.33 | 2 -> 3 | 2 -> 2 | - -> - |
| pb-048 | FAQ-001 | Quốc, -> Qucố, | 0.50 -> 0.33 | 2 -> 3 | 2 -> 2 | - -> - |
| pb-103 | SZG-3 | nhất -> hnất | 0.50 -> 0.33 | 2 -> 3 | 12 -> - | - -> - |
| pb-211 | PAY-1.3 | chốt -> cốht | 0.33 -> 0.17 | 3 -> 6 | - -> - | - -> - |
| pb-221 | SZG-3 | hông -> hôgn | 0.25 -> 0.20 | 4 -> 5 | - -> - | - -> - |
| pa-187 | WAR-1.3 | măng -> ămng | 0.17 -> 0.14 | 6 -> 7 | 2 -> 2 | - -> - |
| pa-100 | WAR-1.3 | Studio -> Studoi | 0.12 -> 0.20 | 8 -> 5 | 3 -> 2 | - -> - |
| pa-002 | RET-1.1 | shop -> shpo | 0.25 -> 0.33 | 4 -> 3 | 2 -> 2 | - -> - |
| pb-214 | LOY-1.4 | mình -> mnìh | 0.00 -> 0.14 | 11 -> 7 | - -> - | - -> - |
| pa-182 | RET-2.2 | không -> kôhng | 0.17 -> 0.33 | 6 -> 3 | - -> - | - -> - |
| pa-021 | RET-2.2 | không -> kôhng | 0.33 -> 0.50 | 3 -> 2 | 5 -> 5 | - -> - |
| pb-044 | PRV-1.3 | shop -> shpo | 0.33 -> 0.50 | 3 -> 2 | 4 -> 4 | - -> - |
| pb-039 | PRV-1.1 | khác -> khcá | 0.50 -> 1.00 | 2 -> 1 | 1 -> 1 | - -> - |
| pa-048 | RET-3.1 | chưa -> chaư | 0.33 -> 1.00 | 3 -> 1 | 4 -> 4 | - -> - |

Why: typo queries are in the accented query mode, whose tuned fusion is dense only (`policy_faq:accented` dense 0.25, lexical 0, fuzzy 0).
Every loss is the dense rank moving one to four places; the lexical channel puts the evidence first for only 31 to 34 of 118 items in any variant (dense 75 to 77), and the title-trigram fuzzy channel finds none of these clauses.

## Attempts, in the coordinator's order (offline, on records collected once through `collect`)

kb recall@5 / MRR per variant; base: accented 0.911 / 0.7551, teencode 0.890 / 0.7385, typo 0.919 / 0.7425.

1. **Char n-gram channel in the accented mode** (definition fixed before looking: pg_trgm-style trigrams of the whole folded query, scored by the share found in the chunk's folded title and text; weight by the pooled objective `tune_fusion` uses).
   Every non-zero weight lowers all three variants (w 0.02: typo 0.898 / 0.7097); the pooled objective picks weight 0. Rejected.
2. **Typo-tolerant lexical channel** (token level, idf weighted; an out-of-vocabulary token matches by trigram similarity, or by one slip: swap, insert, delete, substitute).
   Best: typo 0.911 / 0.749 at weight 0.02 to 0.03, with accented up to 0.764 and teencode 0.744; the plateau does not move with the similarity threshold (0.2 to 0.5), so the gain is the exact-token idf matching, not typo tolerance. Never reaches 0.75, and typo recall@5 falls 0.008, past the 0.005 tolerance. Rejected.
   A small weight on the existing lexical channel (0.01 to 0.08) only lowers every variant.
3. **Repair before embedding** (not in the coordinator's list; measured, not built): replace a word that is not a Vietnamese syllable shape by the one corpus word one slip away.
   It recovers 49 of the 118 typo kb queries exactly but rewrites loanwords (tag -> tảng, bank -> bạn, chart -> chất, jean -> jeans) and English messages, and picks wrong accents (ađng -> dáng). Projected typo MRR 0.7365; even a perfect repair gives 0.7551, exactly the accented figure, because it also undoes the 8 items the typo helped.

## What this means

The typo cell sits on the same ceiling as accented: accented-mode MRR is 0.755, 0.005 above the gate, and the end-to-end oracle for no_accent and teencode rests on that same number.
Raising typo MRR durably means raising accented-mode ranking itself (the dense channel or the fusion as a whole), which is a retrieval-quality project, not a typo fix; the test split was not looked at, since nothing cleared dev.
