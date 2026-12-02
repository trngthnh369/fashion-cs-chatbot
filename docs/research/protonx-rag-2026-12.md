# ProtonX RAG lectures, applied to fashion-cs-chatbot (2026-12-02)

Research note for the owner and the coordinator.
Ideas only: no code was copied from any course material.
No lecture names a code repository or a license, so there is nothing whose license could allow copying.

## Scope and method

- Channel: `https://www.youtube.com/@ProtonX` (159 uploads listed on 2026-12-02; the `streams` tab is empty).
- Discovery: the full upload list, the channel's playlists (`n8n-rag`, `agent-book`, `Lớp học Agent Harness`), and a YouTube search `ytsearch30:ProtonX RAG`.
  Two web searches for ProtonX RAG courses returned no ProtonX page.
- Transcripts: `yt-dlp` (installed with `uv tool install yt-dlp`, 2026.11.23) with `--skip-download --write-auto-subs --write-subs --sub-langs "vi.*,en.*"`; no video or audio was downloaded.
  Every transcript is a Vietnamese auto-caption (`vi-orig`); there are no manual subtitles.
  The raw files sit in the gitignored `research-raw/` and were read as untrusted data.
- Timestamps are 30-second buckets of auto-captions (`[h:mm:ss]` is the bucket start), so a cited moment is within about 30 s.
  English terms are often misheard in the captions ("teding 3" for text-embedding-3, "nef" for Neo4j); such terms are marked inferred.
- Eleven transcripts (2024-2025, together about 545 KB) were read by three sub-agents with a fixed extraction brief.
  Context Harness, AgentBook Usecase 2, the AgentBook launch, the law-table demo, the QA-script flow and the two short Agentic RAG and class-output clips were read in full by the author of this note.
  Tool Harness, the agent overview, the class trailer, Graph Versioning and AgentBook Usecase 3 were only skimmed by keyword; their timestamps come from that skim.
  Four sub-agent timestamps behind ranked candidates were spot-checked against the transcripts and hold (TSQHqxV7Wrc 0:12:00-0:13:30, LqwvdPyZBhg 0:01:30 and 0:03:30-0:04:00, TYEnK__ROxs 0:05:00-0:07:30).
- Window: the packet asks for roughly the last 6 to 9 months (March to December 2026); older videos are included where they are the channel's actual RAG lectures.

## The headline finding

ProtonX's recent output (March to December 2026) is mostly about agents, the "Agent Harness" class, its AgentBook product and OCR, not RAG lectures.
Inside the window only one video teaches retrieval as such (Context Harness, 2026-12-01, a 7-minute overview); the AgentBook clips are product demos.
The channel's substantive RAG lectures are from 2024-2025.
No lecture covers typo, diacritic or teencode robustness, Vietnamese word segmentation in practice, score fusion such as RRF, or a retrieval evaluation with numbers on a real set (the one figure is a single-query P@5 of 1 in a student project).
So nothing in the lectures targets the open gap `typo.kb_mrr` directly; the candidates below that could move it come from combining a lecture technique with this repo's own diagnosis, and say so.

## Coverage

| Video | Date | Length | Status |
|---|---|---|---|
| Chi tiết Context Harness (`5O73mlH5PAA`) | 2026-12-01 | 6:52 | transcript, read |
| Chi tiết Tool Harness (`A4-RPcXh73Y`) | 2026-12-02 | 5:24 | transcript, skimmed: no retrieval content found |
| Tổng quan các khái niệm và thiết kế hệ thống Agent (`3vTL6Czrdcw`) | 2026-12-01 | 6:13 | transcript, skimmed: agent concepts only |
| Giới thiệu lớp học 7 Agent Harness (`r_4KdPzHElA`) | 2026-11-30 | 3:48 | transcript, skimmed: class trailer |
| Chi tiết Orchestration / Evaluation / Security Harness (`iysD6qZhCwk`, `r0J5OH8PTPM`, `ZUIAyutezt0`) | premiere pending | - | not yet published on 2026-12-02 ("Premieres in 11 hours / 35 hours / 2 days") |
| [AgentBook] Graph Versioning (`dYHlnAjqqi4`) | 2026-06-12 | 10:50 | transcript, skimmed |
| [AgentBook] Usecase 3: knowledge graph (`0aqgUQ1iGOM`) | 2026-05-14 | 6:35 | transcript, skimmed (demo) |
| [AgentBook] Usecase 2: exact keyword search (`eG61dP742L8`) | 2026-05-05 | 3:27 | transcript, read |
| AgentBook launch (`3RYzz0aoSg8`) | 2026-04-03 | 6:48 | transcript, read (OCR and search demo) |
| Chatbot on law data with complex tables (`TsQ7RPGpr2w`) | 2026-01-09 | 5:47 | transcript, read (demo) |
| Xây dựng chatbot theo kịch bản QA (`O0QWP08hem0`) | 2025-10-13 | 4:23 | transcript, read (n8n demo) |
| Đầu ra lớp học làm Chatbot với RAG (`4_NDguGU0E4`) | 2025-09-06 | 0:58 | transcript, read (trailer) |
| Chỉ số Groundedness (`UXbVntg7-wY`) | 2025-07-08 | 11:59 | transcript, sub-agent |
| Giới thiệu Agentic RAG (`z4nm23UsAyM`) | 2025-07-01 | 4:06 | transcript, sub-agent |
| Semantic Chunking (`a_zNH0mDRV4`) | 2025-06-29 | 5:13 | transcript, sub-agent |
| Ứng dụng Agentic RAG Chatbot, lớp Agent 01 (`bV8hR9syYrQ`) | 2025-03-17 | 2:18 | transcript, read (demo) |
| RAG Chatbot with Cursor and OpenAI Assistants File Search (`jX1Oqkj3gRE`) | 2025-03-24 | 35:20 | **not fetched**: outside the window, and it uses a hosted vendor file search, which this stack rules out (keyless, local retrieval) |
| Elastic Search, HuggingFace, Prefect search engine (`WXe8xr-ZQwQ`) | 2025-01-08 | 35:37 | transcript, sub-agent |
| Graph RAG phần 1 / phần 2 (`NJJWAgEUtL8`, `C-107KsLUzc`) | 2024-12-18 / 12-23 | 2:49:05 / 1:45:34 | transcript, sub-agent |
| Semantic Router thay bằng LLM Tool (`LqwvdPyZBhg`) | 2024-11-22 | 15:16 | transcript, sub-agent |
| Máy tìm kiếm với TF-IDF và BM25 (`TYEnK__ROxs`) | 2024-09-26 | 2:11:07 | transcript, sub-agent |
| Semantic Router và Reflection (`TSQHqxV7Wrc`) | 2024-08-04 | 22:39 | transcript, sub-agent |
| Cache ngữ nghĩa cho GPT (`KxYiGWyHuR8`) | 2024-06-06 | 1:16:06 | transcript, sub-agent |
| Chi tiết về RAG (`jZ4hN4evesg`) | 2024-05-23 | 1:08:40 | transcript, sub-agent (the file stops at the class break, 1:08:00) |
| Older RAG demos (`zzN3FEuzVt4`, `wyW3-w_fS7A`, `aqygQ-hshUc`, `VjVHAfFvnQM`, `QaUuW9LQ9DA`, `2HRjoG2ZCKI`, `0ZOoPHcVZls`) | 2024-2025 | short | not fetched: demos or news clips superseded by the lectures above |

URL of every video: `https://www.youtube.com/watch?v=<id>`.

## Per-video techniques

### Chi tiết Context Harness (2026-12-01)

https://www.youtube.com/watch?v=5O73mlH5PAA
- RAG as eight steps in two halves: chunk, embed, store in a vector database; embed the question, take the nearest chunks, assemble system prompt plus question plus context [0:01:00]-[0:01:30].
- Five chunking levels: fixed characters, recursive (paragraph, line, sentence), by document type (law, spreadsheet, code), semantic (merge adjacent sentences with close meaning), agentic (an LLM plans, cuts and checks); levels 2 to 4 are the common ones [0:02:00]-[0:02:30].
- Embedding choice matters: on a Vietnamese test BGE-M3 finds the right passage first "nearly 87%" of the time, while another model got about 12% [0:02:30]; the test set and metric are not shown.
- A keyword-only system is still RAG; embeddings are one way to search, not a requirement [0:03:00].
- Metadata table, a self-query filter: the model extracts law name, year and article number, and a filter cuts 10 million chunks to 12 before search [0:03:30].
- Small-to-big ("tìm con trả cha"): search the small clause, hand the model the whole article [0:03:30]-[0:04:00].
- Hierarchical search: chapter, then article, then clause [0:04:00].
- Rerank: a reranker re-scores the hits so the right sentence moves to the top [0:04:00]-[0:04:30].
- BM25 for text that must match word for word, "cheap and easy to scale" [0:04:30].
- GraphRAG, hybrid (semantic plus graph), multimodal and agentic RAG, one paragraph each [0:04:30]-[0:05:00].
- Memory: seven compression methods (summary, embedded memory, de-duplication of facts, tiered daily/weekly/monthly summaries, knowledge graph, distillation of user, goal and open tasks, latent compression) [0:05:00]-[0:06:00].

### [AgentBook] Usecase 2: exact keyword search (2026-05-05)

https://www.youtube.com/watch?v=eG61dP742L8
- "Advanced" search: the model first picks the files to search, then generates keyword variants of each information need (upper and lower case, English synonyms, e.g. "năm thành lập" and "found") and searches exhaustively with all of them [0:01:30]-[0:02:30].
- After retrieval it re-evaluates the result and states a confidence that the information is complete, then answers with citations [0:02:30]-[0:03:00].
- The product is said to run fully offline on local models [0:00:30]; no model or metric is named.

### [AgentBook] Graph Versioning (2026-06-12) and Usecase 3: knowledge graph (2026-05-14)

https://www.youtube.com/watch?v=dYHlnAjqqi4 and https://www.youtube.com/watch?v=0aqgUQ1iGOM
- Each ingest extracts entities and relations into a new graph version; earlier versions stay queryable [0:05:00]-[0:07:00] (dYHlnAjqqi4).
- A fixed set of questions must keep their answers as data is added; a version that breaks one can be rolled back [0:02:00]-[0:03:00], [0:08:30]-[0:10:00] (dYHlnAjqqi4).
- Graph traversal is presented as the most accurate retrieval for case analysis, with every claim checked against graph relations [0:01:30], [0:05:30] (0aqgUQ1iGOM); a demo, no method details.

### AgentBook launch (2026-04-03) and law chatbot with complex tables (2026-01-09)

https://www.youtube.com/watch?v=3RYzz0aoSg8 and https://www.youtube.com/watch?v=TsQ7RPGpr2w
- The claim in both: answer quality on large document sets is decided by ingest quality (OCR that keeps table structure, merged cells and headers) [0:02:30]-[0:03:00] (3RYzz0aoSg8), [0:02:30] (TsQ7RPGpr2w).
- Answers cite the page [0:01:30] (TsQ7RPGpr2w); a needle-in-a-haystack demo inserts one web article into a large corpus and retrieves it [0:01:00]-[0:01:30] (3RYzz0aoSg8).

### Xây dựng chatbot theo kịch bản QA (2025-10-13)

https://www.youtube.com/watch?v=O0QWP08hem0
- An n8n flow loads a question-answer sheet into a vector store and answers by retrieval, with a style instruction ("dạ", "ạ", "nha") added to the prompt and a short chat memory [0:00:30]-[0:03:00].

### Chỉ số Groundedness (2025-07-08)

https://www.youtube.com/watch?v=UXbVntg7-wY
- An LLM judge splits the answer into sentences and labels each against the context: supported 1, contradictory 0, unsupported 0, filler excluded; the score is the mean [0:01:00]-[0:03:30].
- The prompt requires a quote from the context for supported and contradictory labels, a reason for every label, strictness, and no use of the judge's own knowledge [0:06:00]-[0:08:30].
- Run on Gemini (inferred, "Jai") on Vertex AI [0:04:00]-[0:05:00]; only a toy example is scored.

### Giới thiệu Agentic RAG (2025-07-01) and Agentic RAG Chatbot, lớp Agent 01 (2025-03-17)

https://www.youtube.com/watch?v=z4nm23UsAyM and https://www.youtube.com/watch?v=bV8hR9syYrQ
- A manager agent routes the query to specialist agents with tools (vector search, web search, Google Sheets, APIs) and re-assigns on a wrong route; risk named: agents loop without returning [0:00:00]-[0:03:30] (z4nm23UsAyM).
- Demo: product questions go to the database, a store question goes to a sheet of store addresses [0:00:00]-[0:01:30] (bV8hR9syYrQ).

### Semantic Chunking (2025-06-29)

https://www.youtube.com/watch?v=a_zNH0mDRV4
- Split on sentence ends, embed each sentence, start a new chunk when the cosine to the previous sentence drops below a threshold (example 0.8) [0:00:00]-[0:02:00].
- Implemented with `langchain_experimental` SemanticChunker and OpenAI embeddings [0:02:30]-[0:03:00].
  The lecture explains its parameter as a similarity threshold; LangChain's percentile setting is a percentile of sentence distances `[speculation:prior]`.

### Elastic Search, HuggingFace, Prefect search engine (2025-01-08, student project with instructor comments)

https://www.youtube.com/watch?v=WXe8xr-ZQwQ
- Keyword index plus a dense-vector field in Elasticsearch [0:01:30], [0:07:30]; all-mpnet-base-v2 (inferred) embeddings [0:06:00]-[0:07:00].
- Three strategies: hybrid (keyword hits re-sorted by cosine), fallback (kNN first, keyword search only when kNN returns nothing), tier (a fine-tuned query classifier sends simple queries to keyword search) [0:08:30]-[0:14:30].
- The instructor suggests enriching the query with an LLM, generating several texts and averaging their vectors, a HyDE-like idea (inferred) [0:28:30]-[0:29:00].
- Evaluation: P@5 and MRR@5 on MS MARCO, figures shown for one query only [0:12:00]-[0:13:00]; English, because no Vietnamese evaluation set was available [0:25:30].

### Graph RAG phần 1 and phần 2 (2024-12-18, 2024-12-23)

https://www.youtube.com/watch?v=NJJWAgEUtL8 and https://www.youtube.com/watch?v=C-107KsLUzc
- Part 1: an LLM extracts (entity, relation, entity) triples from about 30 phone records with a fixed output format and a rule that names stay Vietnamese [1:04:00]-[1:07:30]; triples go into Neo4j (inferred) [1:22:00]-[1:24:00]; questions become Cypher through schema plus few-shot examples [1:30:30]-[1:46:30].
- Entity linking with RapidFuzz (inferred) before the graph lookup ("Nokia 3210" to "Nokia 3210 4G", score 95) [2:09:30]-[2:12:30].
- Part 2: node embeddings from a GCN graph auto-encoder, then top-k nodes kept only when directly connected to the query node [0:34:00]-[1:07:30]; Microsoft GraphRAG explained but dropped as too costly in LLM calls [1:17:00]-[1:31:00].
- The lecturer's own advice: graphs for domains with dense, clear relations, vector search for loose text [2:27:30]-[2:32:00] (part 1).

### Semantic Router replaced by an LLM tool (2024-11-22, student flower-shop bot)

https://www.youtube.com/watch?v=LqwvdPyZBhg
- Version 1: SemanticChunker with a 0.9 percentile breakpoint [0:01:00]; FAISS vector search plus LangChain BM25 retriever, then a cross-encoder reranker over the hits [0:01:00]-[0:01:30]; parent-document retrieval [0:10:30]-[0:11:30].
- Version 2: one LLM call with a `retrieve(query)` tool replaces router plus reflection; for in-domain questions it must call the tool with a standalone query built from the latest message plus the history [0:03:30]-[0:04:00].
- Open question raised: return chunks by a score threshold or a fixed top-k [0:09:30]-[0:10:00]; no evaluation.

### Máy tìm kiếm với TF-IDF và BM25 (2024-09-26)

https://www.youtube.com/watch?v=TYEnK__ROxs
- TF-IDF and an inverted index built from scratch on a Vietnamese Wikipedia sample [0:16:30]-[1:28:00].
- Single-syllable tokens split words ("miền" and "Trung" score separately) [1:36:30]-[1:37:30]: the cost of no word segmentation, shown, not fixed.
- BM25 explained: k1 "usually 1.25" as spoken, b in [0, 1], term-frequency saturation [1:43:00]-[1:54:30]; not implemented beyond dividing TF by a constant.
- Production pattern: a cheap lexical stage returns about 100 candidates, then embeddings re-sort them by cosine [0:05:00]-[0:07:30]; a cascade, not score fusion.

### Semantic Router và Reflection (2024-08-04)

https://www.youtube.com/watch?v=TSQHqxV7Wrc
- Semantic router: an LLM generates about 1,000 sample questions per route, the query's mean cosine per route picks the route, no threshold given [0:02:00]-[0:06:30].
- Reflection: the chat history is joined and an LLM rewrites the latest message into one standalone sentence before retrieval ("màu trắng" after "Samsung còn không?") [0:09:00]-[0:13:30].

### Cache ngữ nghĩa cho GPT (2024-06-06)

https://www.youtube.com/watch?v=KxYiGWyHuR8
- Embed the query, return a stored answer when a cached query is similar above a threshold ("above 90%" as an example), else call the LLM and store [0:22:00]-[0:26:30]; walkthrough of a cache library, GPTCache (inferred) [0:16:00]-[1:09:00].
- Invalidation is not discussed [0:37:30].

### Chi tiết về RAG (2024-05-23)

https://www.youtube.com/watch?v=jZ4hN4evesg
- Dense-only RAG: sentence-transformers embeddings (about 1024 dimensions, model not named), MongoDB Atlas `$vectorSearch` with 150 candidates and top 4, context stuffed into Gemma [0:25:30]-[0:56:00].
- A grounding instruction ("answer only from the provided documents") [0:26:00]; PhoBERT suggested as a Vietnamese drop-in, not used [0:29:00].

## Technique matrix against this stack

Fit criteria: Vietnamese input with no-accent, teencode and typo variants; a small corpus (69 policy, FAQ and guide chunks plus product docs); clauses with a `depends_on` structure; replies rendered by code from typed claims, never written by a model.
Cost: keyless (no download, no paid call), download (model size and license), or paid (API calls with an estimate).
Paid estimates use `src/fashioncs/llm/prices.toml` and the plan's figure of about USD 0.001 per understanding call (`phase-07-eval.md` line 124).

| Technique (lecture) | Already in the stack? | Fit | Cost |
|---|---|---|---|
| Structure-aware chunking, level 3 (Context Harness) | Yes: one chunk per clause, FAQ entry or guide subsection, split near 350 tokens at sentence ends with the section path repeated (`src/fashioncs/knowledge/chunks.py:36`, `:149-154`) | Better than semantic chunking for authored clauses with ids | - |
| Semantic chunking (a_zNH0mDRV4, LqwvdPyZBhg) | No, on purpose | Poor: it would break clause ids, citations and `depends_on` | keyless, but a regression |
| Small-to-big / parent document (Context Harness, LqwvdPyZBhg) | Yes: a hit on any sub-chunk returns the full clause plus its `depends_on` closure (`src/fashioncs/retrieval/search.py:731-761`) | Done | - |
| Metadata self-query filter (Context Harness) | Yes, in SQL before ranking: `doc_type` by route, effective range, active build, product attribute filters (`phase-03-rag.md` 3.4 step 1; `search.py:459` paid-price filter) | Done; codes and order ids also skip retrieval (`phase-03-rag.md` 3.1) | - |
| Hierarchical search (Context Harness) | No | Poor: 69 kb chunks, nothing to prune | - |
| BM25 / keyword search (Context Harness, TYEnK__ROxs) | Partly: `ts_rank_cd` over folded syllables and bigrams (`search.py:234-241`, `:415-417`); a BM25 prototype reached 0.657 unaccented recall@5 (`phase-03-rag.md` line 273); lexical weight is 0 in the accented mode (`src/fashioncs/retrieval/thresholds/g1.json` `policy_faq:accented`) | Tried on typo: an idf-weighted typo-tolerant lexical channel plateaued at 0.749 typo MRR with recall@5 down 0.008 (`phase-03-rag.md` line 397) | keyless |
| Lexical-then-dense cascade (TYEnK__ROxs, WXe8xr-ZQwQ "hybrid") | No: weighted RRF fusion instead (`search.py:248-268`) | Unmeasured as a cascade; see candidate C3 | keyless |
| KNN-first, keyword fallback (WXe8xr-ZQwQ) | Partly: per-query-mode fusion (accented, unaccented, english) picks dense or lexical (`search.py:194`, `g1.json`) | Done in a better form | - |
| Cross-encoder rerank (Context Harness, LqwvdPyZBhg) | Built, off: `retrieval/reranker.py`, `search.rerank_top` (`search.py:280-298`), `FASHIONCS_RERANKER` | Failed the no_accent bake-off; gte and bge were never scored on accented, typo or teencode (early stop, `phase-03-rag.md` lines 350-358); see candidate C1 | keyless: all three models already in the local Hugging Face cache (mMiniLM 119 MB, gte 341 MB, bge 571 MB, all Apache-2.0, `reranker.py:40-59`) |
| BGE-M3 embeddings (Context Harness) | Yes: bge-m3 int8, generation 1 active, generation 2 built and inactive (`docs/codebase-summary.md`, `phase-03-rag.md` lines 481-521) | Done | - |
| Vietnamese word segmentation (TYEnK__ROxs, problem shown) | Approximated by syllable bigrams in the tsquery (`search.py:234-241`) | Cannot move typo: lexical weight is 0 in the accented mode | download (a segmenter) |
| Reflection: standalone query from history (TSQHqxV7Wrc, LqwvdPyZBhg v2) | No: policy retrieval uses the latest message only (`src/fashioncs/engine/flows.py:342-343`); the understanding call sees the last 6 history turns (`src/fashioncs/engine/understanding.py:66`, `:215-229`) but `normalized_query` is aligned word by word to the latest message (`src/fashioncs/knowledge/restore.py:193-219`) | High for Messenger follow-ups ("thế hàng sale thì sao?"), unmeasured: the golden set is single-turn; candidate C5 | paid to measure |
| LLM query rewrite for typos (reflection idea applied to spelling) | No: the understanding step adds diacritics and expands teencode keys only (`restore.py:193-219`); typo variants pass through as typed (`phase-03-rag.md` line 388) | High; candidate C2 | keyless to build, paid to measure |
| Semantic router (TSQHqxV7Wrc) | Replaced, as LqwvdPyZBhg v2 recommends: one structured understanding call, then code routing (`engine/understanding.py`, `engine/routing.py`) | Done | - |
| Keyword-variant multi-query expansion (AgentBook Usecase 2), HyDE (WXe8xr-ZQwQ, mentioned) | No | Low: an extra paid call per policy turn and more latency against p95 8 s, for a small corpus; candidate C4 | paid: one extra Haiku call per policy turn, about USD 0.0005-0.001 |
| Answer-confidence self-check (AgentBook Usecase 2) | Yes, deterministically: `answer | clarify | abstain` on calibrated signals (`search.py:207`) plus the applicability check (`src/fashioncs/engine/applicability.py`) | Done | - |
| Semantic answer cache (KxYiGWyHuR8) | No; plan 3.8 describes a short-TTL retrieval-result cache keyed by snapshot and build, not built (no cache code in `src/fashioncs/retrieval/`) | Poor: replies depend on stock, promotions and the policy snapshot of the day; a turn costs about USD 0.001 | - |
| Groundedness judge (UXbVntg7-wY) | Covered differently: replies are rendered by code, and a keyless lexicon checks every reply sentence for unsupported values, target 0 leaks (`src/fashioncs/eval/rendering.py`); an LLM judge exists for tone (`src/fashioncs/eval/judge.py:212`) | Low: no model writes customer-facing text | - |
| GraphRAG, graph embeddings (NJJWAgEUtL8, C-107KsLUzc, AgentBook) | Partly: `depends_on` is an explicit, index-checked clause graph; product codes resolve by exact or trigram match (`phase-03-rag.md` 3.1) | Poor: small authored corpus; the lecturer's own rule puts loose text on vectors | paid (LLM extraction) |
| Graph versioning with fixed regression questions (dYHlnAjqqi4) | Yes, as content-addressed index builds published only after the retrieval gate, with a rollback window (`phase-03-rag.md` 3.5, 3.8) | Done | - |
| Agentic RAG (z4nm23UsAyM) | Partly: a scoped read-only tool loop as fallback (`src/fashioncs/engine/fallback_flow.py`) | Kept scoped on purpose (code-rendered facts) | - |
| Table-aware OCR ingest (TsQ7RPGpr2w, 3RYzz0aoSg8) | Not applicable: the knowledge base is authored Markdown | - | - |
| Memory compression (Context Harness) | Out of retrieval scope (`engine/memory.py`) | - | - |

## Ranked candidates

Baseline for every comparison: the dev reference under batch-1 query vectors (`phase-03-rag.md` lines 475-479): kb recall@5 / MRR accented 0.920 / 0.7653, no_accent 0.598 / 0.4237, teencode 0.881 / 0.7343, typo 0.903 / 0.7449, english 0.886 / 0.7835.
The gap: typo kb MRR 0.7449 against 0.75, short by 0.0051, about 0.6 of one item's reciprocal rank (one item moving from rank 2 to 1 adds 0.0042).
Measured noise: a re-embed alone moved cells by about 0.010, batch-1 query vectors moved cells by up to 0.033 (`phase-03-rag.md` lines 441, 461).
So a pre-registered expectation below is an effect size well above that noise, never "crosses 0.75 by one item": the coordinator already rejected a one-item pass as fitting dev (`phase-03-rag.md` line 418).
Test split: frozen for retrieval work, one look spent; the next look is the final acceptance run (`phase-03-rag.md` lines 445-452).
Each candidate is measured on dev; none takes a test look of its own.

### Tier A: moves the deterministic cell `typo.kb_mrr` (the one in `eval/known_gaps.yaml`, measured by `fashioncs eval ci`)

**C1. Cross-encoder rerank of the fused top 8 in the accented query mode.**
Source: Context Harness [0:04:00]-[0:04:30]; LqwvdPyZBhg [0:01:30].
What differs from the rejected arm: the 2026-11-21 bake-off judged rerankers on no_accent only; gte and bge stopped there and were never scored on accented, typo or teencode.
`rerank_top` only re-orders the fused top 8, so its ceiling is recall@8 of the fused list, which is not measured; the 1.000 accented ceiling in `phase-03-rag.md` line 276 is for the larger dense plus lexical top-20 pool.
Arms: generation 1 and generation 2, each with bge and gte over the top 8 of `policy_faq` in the accented mode only (`search.rerank_top` exists).
Generation 2 is the interesting base (scoring it needs no activation, but adopting it would need the coordinator's decision and a generation 2 embedding cache, `phase-03-rag.md` line 496): its typo kb MRR is already 0.7542 and only typo recall@5 misses (0.8898, about 1.2 items), and a reranker over the top 8 can lift items from ranks 6-8 into the top 5.
Metric: typo, accented and teencode kb MRR and recall@5; every other cell as a regression check; top-8 rerank p95.
Pre-registered expectation: the mean accented-mode kb MRR (accented, teencode, typo) rises by at least 0.010 over the matching base with no cell of any variant down by more than 0.005, and the added p95 is at most 200 ms on an idle host.
Prior evidence against it: mMiniLM top 8 scored below the baseline on every variant, bge top 8 lowered no_accent MRR (0.417 against 0.424), and top-8 p95 was 8.5 s (gte) and 25.6 s (bge) on the paging 8 GB host (`phase-03-rag.md` lines 356-361).
I expect the quality half to fail or the latency half to fail; the value of the run is a clean "no" on the one keyless lecture technique not yet measured on these variants.
Cost: keyless, no download, CPU only; needs an idle host for the latency number.

**C3. Lexical-pool cascade in the accented mode.**
Source: TYEnK__ROxs [0:05:00]-[0:07:30]; WXe8xr-ZQwQ [0:08:30]-[0:10:30].
What differs from the rejected arms: those added lexical as a fused score; a cascade keeps the dense order and only drops dense candidates outside the lexical top N, which would remove dense hubs that share no content syllable with the query (the hub study found FAQ-009 winning 10 times, `phase-03-rag.md` line 413).
Pre-registered expectation: weak; with 69 kb chunks a lexical pool large enough to keep recall (the evidence must be in it) removes few hubs.
Accept on the same rule as C1 (accented-mode mean MRR up by at least 0.010, no cell down by more than 0.005), with N fixed from a dev sweep reported in full so the window is visible.
Cost: keyless.

**C6 (not from a lecture, listed for completeness). bge-m3 sparse or multi-vector heads.**
The lectures recommend bge-m3 but never its lexical-weight or ColBERT outputs; the int8 ONNX export in use is dense-only `[speculation:assumed]`, so this needs another export (download, a new generation).
Not ranked; named so nobody mistakes it for a lecture technique.

### Tier B: moves `eval e2e` only (the end-to-end gate after the understanding step)

A gain here closes `typo.kb_mrr` only if the owner re-specifies typo the way no_accent and teencode were re-specified on 2026-11-22: the deterministic number stays as a reported floor and the same thresholds are held end to end (`phase-03-rag.md` lines 364-370).
That is an owner decision; this note does not assume it.

**C2. Code-checked typo repair inside the understanding call.**
Source: Reflection, TSQHqxV7Wrc [0:12:00]-[0:13:30]; the LLM-tool rewrite, LqwvdPyZBhg [0:03:30]-[0:04:00]; the repo's own diagnosis (`phase-03-rag.md` lines 381-399).
What it is: the model already returns `normalized_query`; it would also fix misspelled words, and code accepts a fix only when the typed word and the fix are one edit apart (adjacent swap, one letter more, less or different), the fix has a valid Vietnamese syllable shape (the shape check behind the English mode, `src/fashioncs/knowledge/normalize.py:153`), and the word is not a product name, size, code, number or order id (the existing `_keeps_numbers_and_codes` guard, `restore.py:217`).
What differs from the rejected arm: the reverted repair picked corrections from a 413-word index vocabulary with no context and broke 99 of 338 correct accented queries (`phase-03-rag.md` line 385); here the model proposes in context and code only bounds it, the pattern that already passed for teencode.
Ceiling: a perfect repair gives the accented figure (0.7653 under batch 1), above 0.75 by 0.015.
Pre-registered expectation: dev end-to-end typo kb MRR at least 0.755 and within 0.010 of the end-to-end accented figure; zero accepted changes on the 338 dev accented variants (no false repair of a correct word); no other variant's end-to-end cell down by more than 0.005.
Keyless parts: the acceptance rule, its unit tests over the golden typo and accented variants (every typo variant must accept its accented original; every accented variant must reject any change), and an offline oracle with the golden accented query as the "model" answer.
Paid part: `fashioncs eval e2e --split dev`, after a coordinator go: typo variants only, about 338 calls x USD 0.001 = about USD 0.34; all five dev variants, about 1,690 calls = about USD 1.7.
Per-turn cost in production: no extra call, a few dozen more prompt tokens.

**C4. Keyword-variant multi-query or HyDE expansion.**
Source: AgentBook Usecase 2 [0:01:30]-[0:02:30]; WXe8xr-ZQwQ [0:28:30]-[0:29:00] (mentioned only).
Ranked last: an extra paid call and its latency on every policy turn, a free-text model output entering retrieval with no code check, and no evidence that recall (0.903 to 0.920 on accented-mode variants) is the problem rather than order.
Cost if ever tried: about USD 0.0005-0.001 extra per policy turn; a dev measurement about USD 0.3-1.7.

### Tier C: new capability, metric not in the golden set yet

**C5. History-aware standalone retrieval query for policy follow-ups.**
Source: TSQHqxV7Wrc [0:09:00]-[0:13:30]; LqwvdPyZBhg [0:03:30]-[0:04:00].
Gap in the stack: `policy_faq` retrieves on the latest message only (`flows.py:342-343`), so a follow-up like "thế hàng sale thì sao?" after a returns question searches without "đổi trả".
It cannot move `typo.kb_mrr`; it needs its own synthetic multi-turn retrieval set, authored and pre-registered before any measurement, never mixed into the frozen split.
Risk to bound: a model-written standalone query is free text, so code would accept only words from the latest message or the recent history (the same alignment idea as `restore.align`), and the applicability check still guards the clause pick.
Cost: keyless to build and to test offline; measuring with a real model is paid, roughly the size of the new set x USD 0.001.

### Rejected after review (already done, or no fit)

Semantic chunking, hierarchical search, semantic answer cache, GraphRAG and graph embeddings, an LLM groundedness judge for replies, a semantic router, agentic multi-agent retrieval: see the matrix for the reason and the file that already covers each.

## Recommendation

1. **Build C2 first, keyless parts only, and ask the owner for the typo re-spec.**
   It is the only candidate whose ceiling clears the threshold by more than the noise (0.7653 against 0.75) and it follows the path the project already took for no_accent and teencode: reading a customer's spelling is the understanding step's job.
   Without the re-spec it changes nothing in `eval ci`, so the decision comes before the paid run (about USD 0.34 for dev typo variants).
2. **Run C1 offline in parallel, keyless, dev only, with the models already cached.**
   It is the one lecture technique never measured on the variants that matter, and generation 2 plus a top-8 rerank is the only keyless route left that could lift the deterministic cell; I expect a clean "no", which closes the question.
3. **C5 after that**, as its own slice with a new multi-turn set: the largest real-world gap the lectures expose, but not the known gap.
4. **Not C3 or C4** unless C1 and C2 both fail; C3 is cheap but weak, C4 is paid on every turn.

## Owner and coordinator decisions needed

- Re-specify `typo.kb_mrr` as an end-to-end cell (deterministic number kept as a floor, same thresholds), as no_accent and teencode were on 2026-11-22? Without it, only Tier A can close the gap.
- The packet says "measure on the frozen test split"; the test-split ledger says no per-slice looks, one final acceptance run.
  This note assumes dev for each candidate and the single final look; a per-candidate test look would be a change to that ledger.
- Go for the paid C2 measurement (about USD 0.34 dev typo variants, about USD 1.7 all dev variants) once its keyless parts are built and reviewed.
