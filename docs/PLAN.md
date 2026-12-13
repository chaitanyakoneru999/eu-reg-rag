# Advanced RAG plan

How eu-reg-rag goes from a basic "embed and search" pipeline to a **distributed, advanced RAG** system for legal text, and how we prove each step helps.

**The idea:** "advanced" doesn't mean a pile of techniques. Each technique below fixes a **specific way RAG fails on legal text**, and each one is **measured** (quality *and* latency) against an evaluation set before it's kept.

---

## 1. Why legal text is hard for plain RAG

| Problem | Example | What fixes it |
|---|---|---|
| Exact terms matter, not just meaning | "Article 6(2)", "Annex III", "high-risk" | Hybrid search (keyword + vector) |
| Answers span linked provisions | Art. 6 → "systems listed in Annex III" | Following cross-references |
| Defined terms change the meaning | "provider" has a precise meaning in Art. 3 | Adding the relevant definitions to the prompt |
| A paragraph alone lacks context | "Paragraph 1 shall not apply where…" | Breadcrumb headers + full parent article |
| Questions span several laws | "How do GDPR and the Data Act differ on…" | Splitting the question into parts |
| Wrong answers are costly | Inventing an obligation | Checked citations + refusing when unsupported |

---

## 2. Target pipeline

```
Question
  │
  ├─ 1. Query understanding  -> rules first (regex), LLM only when rules can't decide
  ├─ 2. Hybrid retrieval     -> dense (bge-m3) + BM25 (IDF), merged with RRF, metadata filters
  ├─ 3. Reranking            -> cross-encoder narrows top 20-50 to top 8 (latency-budgeted)
  ├─ 4. Context expansion    -> full parent article + referenced articles + definitions
  ├─ 5. Grounded generation  -> qwen3 answers, citing chunk IDs
  ├─ 6. Self-check           -> citations valid? context enough? if not, retry
  ▼
Answer + citations (law > article > paragraph)        every step traced in LangSmith
```

---

## 3. Phases

### Phase 0: Ingestion ✅ done
Download → Docling parse → **structure-aware chunking** with breadcrumb headers and `parent_id`. See the [README](../README.md) for details.

Chunking quality issues found and fixed:
- **Recital counts:** recitals are now numbered from Docling's printed `(N)` marker, not by counting list items. Recitals broken across a page, and recitals Docling labelled as plain text, used to create extra or missing recitals. All 8 laws now have recitals numbered 1…N with no gaps (e.g. AI Act 180, GDPR 173).
- **Oversized chunks:** long recitals are split into parts, and `split_long` falls back from line breaks to sentences, then semicolons, then spaces. Max chunk size is now 2,500 characters (it was 8,010).
- **Page-header junk** (`EN`, publication dates, "Official Journal…") is filtered out of chunk text.
- **Chapter titles** now appear in breadcrumbs, and stray characters are stripped from titles.
- **Paragraph/point numbers** come from Docling's printed markers, page-broken points are rejoined, and a Docling reading-order error (Article 1 heading block placed after body text, in the CRA and the DGA) is repaired. Validation now also covers sections per chapter, paragraphs per article, and empty articles/annexes.

Current output: **3,375 chunks**.

### Phase 1: Indexing ✅ done
Built: dense + BM25 (IDF) index in Qdrant, cross-reference graph (2,641 references, 129 between laws in the corpus), definitions glossary (307 definitions). Details in the [README](../README.md).
- **Contextual embedding.** Embed `context_header + text`, not just `text`. Then "Paragraph 3" carries "AI Act > High-risk > Article 6" with it. It costs nothing at query time.
- **Dense and sparse vectors in Qdrant**, stored as two named vectors on the same point:
  - dense: `bge-m3` via Ollama
  - sparse: BM25 via `fastembed` (`Qdrant/bm25`). Ollama only returns bge-m3's dense output, so the keyword side comes from BM25.
  - ⚠️ **Create the sparse vector with `modifier=models.Modifier.IDF`.** fastembed's BM25 produces only the term-frequency part; Qdrant applies the IDF part at query time **only if this modifier is set**. Without it, common words count as much as rare legal terms and keyword search gets noticeably worse.
- **Payload indexes** on `regulation`, `doc_type`, `number`, `chapter`, for filtering and direct article lookup.
- **Cross-reference graph.** Use regex to pull links out of each chunk ("Article 6(2)", "Annex III", "Regulation (EU) 2016/679") and store them as edges, e.g. `ai_act_art6 -> ai_act_annexIII`. **This is the legal-specific part that sets the project apart.**
- **Definitions glossary.** Turn the definitions articles (AI Act Art. 3, GDPR Art. 4, …) into a lookup table: term → definition chunk.
- *Optional:* Anthropic-style **contextual retrieval**, where the LLM writes one sentence of context per chunk. With about 3,400 chunks and qwen3:8b this takes a few hours locally, so compare it against plain breadcrumbs before keeping it.

### Phase 2: Query understanding (rules first, LLM second)
Every local LLM call adds seconds of latency, so the router is **two-stage**:

1. **Rule-based router (regex, microseconds, 100% reliable on what it matches):**
   - **Direct lookup:** "Article 5 of the AI Act", "GDPR Art. 17", "Annex III AI Act" → fetch by metadata and skip vector search.
   - **Law detection:** law names and aliases ("GDPR", "AI Act", "NIS2", "Data Act", …) → `regulation` filter.
   - **Definition questions:** "what is a / definition of …" → go straight to the definitions glossary.
2. **LLM router (qwen3, JSON output), only when the rules can't decide:**
   - **Splitting comparison questions:** "GDPR vs Data Act on data portability" → one sub-question per law.
   - **Query rewriting / multi-query (+ RRF)** for vague wording:
     "AI cop cameras" → "real-time remote biometric identification … law enforcement".

Log which stage handled each query, so you can see how often the LLM is actually needed.

### Phase 3: Retrieval and reranking
- **Hybrid search** → top candidates, merged with **Reciprocal Rank Fusion (RRF)**, which Qdrant's Query API does natively.
- **Cross-encoder reranker:** `bge-reranker-v2-m3` (pairs with bge-m3, multilingual) via `sentence-transformers`. Narrows the candidates to the top 8. Usually the **single biggest quality jump**.
- ⚠️ **Latency budget.** bge-reranker-v2-m3 is a large model: reranking 50 chunks on a laptop CPU can take **5–15 s per question**. Measure it. If it's too slow, rerank the top **20–30** instead, try a smaller reranker, or use the GPU if there is one. Report latency next to quality (see the ablation table).

### Phase 4: Context expansion (small-to-big)
- **Parent retrieval.** Match on paragraph chunks, give the LLM the whole article (rebuilt from `parent_id`).
- **Following cross-references.** Follow one hop of the reference graph for the top hits and add the linked provision, within a token budget.
- **Adding definitions.** If a defined term appears in the question or context, include its definition.
- **Recitals as background.** Recitals explain *why* an article exists, so add the related ones, clearly labelled as non-binding.

### Phase 5: Grounded generation
- The prompt requires every claim to cite a chunk ID like `[ai_act_art6_p2]`, which the UI shows as "AI Act, Art. 6(2)".
- **Citation check** after generation: every cited ID must be in the context, and quoted text must actually appear in that chunk.
- **Refusing to answer:** if the context doesn't support an answer, say so rather than guess.

### Phase 6: Self-correction (Corrective RAG, kept simple)
A small loop, capped at 2 retries:

```
grade retrieved context -> weak? -> rewrite query / follow references -> retrieve again
                        -> answer -> check citations
```

Plain Python control flow; no agent framework needed at this size.

### Phase 7: Evaluation (runs alongside every phase)
This is what makes the project credible.

**Status:** golden set (63 questions, 45 dev / 18 test) and the retrieval eval (`eval/run_eval.py`) are built. Dev baseline at k = 5: dense R@5 0.855 / MRR 0.739, BM25 0.368 / 0.313, plain RRF hybrid 0.789 / 0.688. Hybrid losing to dense is the first thing Phase 3 has to fix. Full table and analysis in the [README](../README.md). The test split hasn't been run yet: it gets run once, for the final ablation table.

**Golden question set**
- 100–150 questions across five types: lookup · definition · cross-reference · multi-law comparison · **unanswerable** (**at least 15%** unanswerable).
- Each question is labelled with the `parent_id`s that should be found.
- **Write the questions yourself, or check every AI-generated one by hand.** Unchecked synthetic questions tend to copy the chunk's wording and make retrieval look easier than it is.
- **Dev/test split: ~70% dev / ~30% test.** Tune prompts, `k`, weights and so on **only on dev**. Report final numbers on the **untouched test set**, which you run as rarely as possible. Tuning and reporting on the same questions overfits and inflates the numbers.

**Retrieval metrics** (article level; deterministic and cheap because chunk IDs are stable)
- **Precision@k:** what share of the top-k results are relevant
- **Recall@k:** what share of the relevant articles appear in the top k
- **MRR:** how high the first relevant result ranks

**Generation metrics: the RAG Triad**
- **Context relevance:** is the retrieved context relevant to the question?
- **Groundedness (faithfulness):** is every claim in the answer supported by the context?
- **Answer relevance:** does the answer actually address the question?

Plus: **citation precision** (cited IDs that really support the claim) and the **refusal rate** on unanswerable questions. These are scored with an LLM-as-judge (or Ragas), and the judge prompts are checked against a small set of hand-labelled answers.

**Ablation table** (reported on the **test** set), the main result to show:

| Setup | P@5 | R@5 | MRR | Context rel. | Groundedness | Answer rel. | p50 latency |
|---|---|---|---|---|---|---|---|
| Dense only (baseline) | | | | | | | |
| + BM25 hybrid | | | | | | | |
| + reranker | | | | | | | |
| + parent / reference expansion | | | | | | | |
| + router / query rewriting | | | | | | | |
| + CRAG loop | | | | | | | |

Latency is a column on purpose: a quality gain that costs 10 s per question is a real trade-off and worth showing.

### Phase 8: Serving
- **FastAPI** endpoint plus a simple **Streamlit / Gradio** UI: answer, clickable citations, retrieved chunks.
- **Tracing with LangSmith:** every query traced end to end (route taken, retrieved IDs and scores, rerank results, prompt, answer, latency per step). LangSmith datasets and experiments can also hold the golden set and eval runs.
- **Caching** of embeddings and answers.

### Phase 9: Distributed ingestion
The ingestion steps (download → parse → chunk → embed → index) become **independent jobs run by workers**, so the corpus can grow beyond 8 laws and parsing (the slow Docling step) runs in parallel.

**9a: Local first** (same design, no cloud cost)
- **Job queue:** one job per document per stage (e.g. a local Redis queue, or `multiprocessing` + a SQLite queue).
- **Several worker processes** take jobs and run parse / chunk / embed in parallel.
- **Job-status table** (SQLite): `doc_id, stage, status, attempts, sha256, error, updated_at`. Every stage is idempotent (the SHA-256 checks already exist).
- **Retries with backoff** and a **dead-letter** status after N failed attempts.
- Measure **throughput** (documents/minute) with 1 worker and with N workers.

**9b: AWS**

| Local piece | AWS service |
|---|---|
| `data/raw`, `data/processed` | **S3** buckets (raw PDFs, Docling JSON, chunks) |
| Job queue | **SQS** (+ a dead-letter queue) |
| Worker processes | **ECS Fargate** tasks (containerised workers, scaled on queue depth) |
| Job-status table | **DynamoDB** |
| Qdrant (local) | **Pinecone** (managed vector DB, dense + sparse) |
| Ollama embeddings | Same model served on a GPU instance, or a hosted embedding API |

Flow: *upload PDF to S3 → S3 event → SQS → Fargate worker parses → writes to S3 + DynamoDB → next-stage message → embed worker → upsert to Pinecone.*

Keep the **vector store behind one small interface** (`upsert`, `hybrid_search`, `fetch_by_id`), so the same retrieval code runs against Qdrant locally and Pinecone on AWS.

---

## 4. Planned code layout

```
src/eu_reg_rag/
  ingest/    download ✅, parse ✅, chunk ✅, xrefs ✅, definitions ✅
  index/     embed.py, store.py (Qdrant | Pinecone behind one interface), build_index.py
  retrieve/  rules.py, router.py, hybrid.py, rerank.py, expand.py
  generate/  prompt.py, answer.py, verify.py
  eval/      golden_dev.jsonl, golden_test.jsonl, run_eval.py
  app/       api.py, ui.py
  workers/   queue.py, worker.py, status.py        (Phase 9)
infra/       Dockerfile, AWS setup (S3, SQS, Fargate, DynamoDB)  (Phase 9b)
```

---

## 5. Build order

```
0. Finish chunking (recitals + oversized chunks)       ✅ done
1. Embed + index (dense + BM25 stored together)        -> baseline works        ✅ done
   cross-reference graph + definitions glossary                                  ✅ done
2. Golden set (~50 questions to start, dev/test split) -> baseline numbers       ✅ done (63 questions)
3. + BM25 hybrid (IDF!) -> + reranker                  -> measure each, incl. latency   <- we are here
   (baseline: plain RRF hybrid < dense, so try weighted fusion / rerank first)
4. + parent expansion, cross-refs, definitions
5. + rule router -> LLM router, query splitting, CRAG loop
6. Serving: FastAPI + UI + LangSmith tracing
7. Distributed ingestion: local workers -> AWS (S3, SQS, Fargate, DynamoDB, Pinecone)
```

---

## 6. Techniques at a glance

| Technique | Where | Problem it solves |
|---|---|---|
| Structure-aware chunking | Phase 0 ✅ | Chunks match the law's structure |
| Breadcrumb / contextual embedding | Phase 1 | Paragraphs lose their context |
| Hybrid dense + BM25 (IDF) with RRF | Phase 1, 3 | Exact legal terms and article numbers |
| Metadata filtering + direct lookup | Phase 1, 2 | "Article X of law Y" questions |
| Cross-reference graph | Phase 1, 4 | Answers spread over linked provisions |
| Definitions glossary | Phase 1, 4 | Defined terms change the meaning |
| Rule-first, LLM-second routing | Phase 2 | Fast, reliable routing; LLM only when needed |
| Query rewriting / splitting | Phase 2 | Casual wording, multi-law questions |
| Cross-encoder reranking (latency-budgeted) | Phase 3 | Noisy top-k results |
| Small-to-big (parent) retrieval | Phase 4 | Precise matching but full context for the LLM |
| Citation-enforced generation + verification | Phase 5 | Invented answers |
| Corrective RAG loop | Phase 6 | Weak first retrieval |
| Golden set (dev/test) + RAG Triad + ablations | Phase 7 | Proving each technique helps, without overfitting |
| LangSmith tracing | Phase 8 | Debugging and observing every step |
| Queue + workers, S3/SQS/Fargate/DynamoDB/Pinecone | Phase 9 | Scaling ingestion beyond one machine |

---

## 7. Possible extensions
- Amendments and consolidated versions of the laws
- Application dates (e.g. the AI Act takes effect in stages)
- Questions in other EU languages (bge-m3 is multilingual)
