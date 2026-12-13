# eu-reg-rag

A **distributed document-ingestion and advanced RAG** (retrieval-augmented generation) pipeline for question answering over EU digital regulation, with answers grounded in, and citing, the exact Article / Paragraph / Annex they come from. It runs fully locally today; the ingestion is designed to scale out to AWS later.

- **LLM:** `qwen3:8b` via [Ollama](https://ollama.com)
- **Embeddings:** `bge-m3` via Ollama
- **Vector DB:** Qdrant (local mode, stored on disk in `data/qdrant`)
- **PDF parsing:** [Docling](https://github.com/docling-project/docling)
- **Python:** 3.12, managed with `uv`
- **Planned:** LangSmith tracing; distributed ingestion on AWS (S3, SQS, ECS Fargate, DynamoDB, Pinecone)

The full roadmap and the techniques that make this "advanced" are in **[docs/PLAN.md](docs/PLAN.md)**.

---

## Corpus

Eight EU laws, downloaded as PDFs from EUR-Lex by CELEX id:

| Name | Law | CELEX |
|---|---|---|
| `ai_act` | AI Act | 32024R1689 |
| `gdpr` | General Data Protection Regulation | 32016R0679 |
| `dsa` | Digital Services Act | 32022R2065 |
| `dma` | Digital Markets Act | 32022R1925 |
| `data_act` | Data Act | 32023R2854 |
| `data_governance_act` | Data Governance Act | 32022R0868 |
| `nis2` | NIS2 Directive | 32022L2555 |
| `cyber_resilience_act` | Cyber Resilience Act | 32024R2847 |

---

## Status

| Step | Module | Status |
|---|---|---|
| 1. Download | `ingest/download.py` | ✅ Done |
| 2. Parse | `ingest/parse.py` | ✅ Done |
| 3. Chunk | `ingest/chunk.py` | ✅ Done |
| 3b. Cross-reference graph | `ingest/xrefs.py` | ✅ Done |
| 3c. Definitions glossary | `ingest/definitions.py` | ✅ Done |
| 4. Embed + index in Qdrant (dense + BM25) | `index/` | ✅ Done |
| 5. Retrieval (hybrid + rerank + expansion) | `retrieve/` | ⬜ Planned |
| 6. Grounded generation + citation check | `generate/` | ⬜ Planned |
| 7a. Golden set + retrieval eval (P@k / R@k / MRR) | `eval/` | ✅ Done (baseline) |
| 7b. Generation eval (RAG Triad, refusals, ablations) | `eval/` | ⬜ Planned |
| 8. API + UI + LangSmith tracing | `app/` | ⬜ Planned |
| 9. Distributed ingestion (local workers → AWS) | `workers/`, `infra/` | ⬜ Planned |

---

## Pipeline so far

### 1. Download: `ingest/download.py`
Fetches each law's PDF from EUR-Lex.
- **Idempotent:** files already downloaded are skipped
- **Validated:** the response must start with `%PDF`
- **Atomic writes:** written to `.part` first, then renamed
- **Retries** with exponential backoff (2s, 4s, 8s)
- Writes `data/raw/manifest.json` (name, CELEX, path, SHA-256, status)

### 2. Parse: `ingest/parse.py`
Converts each PDF into a structured `DoclingDocument` (OCR off, table structure on).
- Outputs per law in `data/processed/docling/`: `<name>.json` (full structure), `<name>.md`, `<name>.meta.json`
- **Change detection:** re-parses only if the PDF's SHA-256 changed
- **Validation:** conversion status, page count, minimum 1,000 characters
- The meta file is written **last**, so its presence means the parse finished

### 3. Chunk: `ingest/chunk.py`
**Structure-aware chunking.** It reads the document top to bottom, tracking the current Chapter → Section → Article/Annex, and splits along the law's own structure rather than every N tokens.

- **Unit types:** `recital` (everything before Article 1), `article`, `annex`
- **Recital numbering** comes from the printed `(N)` marker (or an inline `(N)` that is exactly the next number), so recitals broken across pages are joined back together. Every law has recitals numbered 1…N with no gaps.
- **Noise filtering:** page furniture and Official Journal header text (`EN`, publication dates, `L 119/1`, journal name) are dropped.
- **Heading detection:** Docling labels plus exact regexes (`CHAPTER IV`, `SECTION 2`, `Article 6`, `Article 6 Title…`, `ANNEX III`). Headings Docling wrongly put in the page-furniture layer are rescued.
- **Chunking rules** (`MAX_CHARS = 2500`):
  1. A unit of 2,500 characters or less becomes **one chunk**
  2. A longer article or annex becomes **one chunk per paragraph or point**. Sub-points `(a)`, `(b)`, `(iv)` stay inside their paragraph, and short intro lines ending in `:` are joined to the next paragraph.
  3. A long recital is cut into **parts**
  4. **Safety net (`split_long`):** cut at line breaks → sentence ends → semicolons → spaces, so no chunk exceeds the limit
- **Metadata on every chunk:** `chunk_id`, `regulation`, `celex`, `doc_type`, `number`, `title`, `chapter`, `section`, `paragraph`, `page`, `parent_id`, `context_header`, `text`
- **`context_header`** is a breadcrumb, e.g.
  `AI Act > Chapter III: HIGH-RISK AI SYSTEMS > Section 1: … > Article 6: Classification rules … > Paragraph 2`
- **`parent_id`** (e.g. `ai_act_art6`) links every chunk to its full article, for small-to-big retrieval later
- **Paragraph / point numbering** also comes from Docling's printed markers (`1.`, `(12)`), so chunk `gdpr_art4_p11` really is GDPR Article 4, point (11). Marker-less fragments (a point broken by a page) are joined back; nested numbered lists stay inside their paragraph; plain-text paragraphs with an inline `3.` are recognised.
- **Reading-order repair:** a Docling error that put the `CHAPTER I / Article 1` heading block *after* body text (after Article 2 in the Cyber Resilience Act; after Article 1's own paragraphs in the Data Governance Act) is detected and put back.
- **Built-in validation:** every run checks that recitals and articles run 1…N, sections run 1…N within each chapter, and numbered paragraphs run 1…N within each article, with no gaps or duplicates; and that no article or annex is left empty (text attached somewhere else).
- **Chunk IDs** are stable and readable: `ai_act_art6_p2`, `gdpr_rec51`, `nis2_annexI_part3`, `data_governance_act_rec3_part2`

**Current output:** `data/processed/chunks.jsonl`, with **3,375 chunks** (max 2,500 characters each).

| Law | Articles | Recitals | Annexes | Chunks |
|---|---|---|---|---|
| AI Act | 113 | 180 | 13 | 768 |
| GDPR | 99 | 173 | 0 | 457 |
| DSA | 93 | 156 | 0 | 412 |
| DMA | 54 | 109 | 1 | 322 |
| Data Act | 50 | 119 | 0 | 350 |
| Data Governance Act | 38 | 63 | 0 | 193 |
| NIS2 | 46 | 144 | 3 | 388 |
| Cyber Resilience Act | 71 | 130 | 8 | 485 |

### 3b. Cross-reference graph: `ingest/xrefs.py`
Finds every reference to an Article or Annex and works out which law it points to → `data/processed/xrefs.jsonl`.
- Handles `Article 6(2)`, `Articles 23 to 31`, `Articles 32 and 33`, `Annex III`, `Article 3, point (49)` (→ links to that exact point's chunk)
- Resolves the act: no act named / "of this Regulation" → same law; "of Regulation (EU) 2016/679" → GDPR (from the CELEX ids); TFEU, TEU, the Charter, Protocols, "thereof" and other acts → kept, marked as outside the corpus
- **2,641 references:** 2,081 within the same law, **129 between laws in the corpus** (e.g. Cyber Resilience Act → NIS2 / AI Act, Data Act → GDPR), 431 to acts outside it
- **Built-in validation:** a resolved target that doesn't exist is reported and dropped
- `load_graph()` gives `parent_id → [referenced parent_ids]`, e.g. `ai_act_art6 → [ai_act_annexI, ai_act_annexIII, ai_act_art7, …]`

### 3c. Definitions glossary: `ingest/definitions.py`
Extracts every legally defined term from each law's "Definitions" article → `data/processed/definitions.jsonl`.
- **307 definitions** (AI Act 68, GDPR 26, DSA 24, DMA 33, Data Act 43, DGA 21, NIS2 41, CRA 51), each with its law, article, point number, chunk and full text
- Handles aliases (`'domain name system' or 'DNS'`) and grouped terms (`'microenterprises', 'small enterprises' and 'medium-sized enterprises' mean …`)
- **Built-in validation:** each law's points must run 1…N (or a, b, c…) without gaps
- `find_terms(text, regulations)` finds defined terms in a question or passage: whole words, longest match first ('high-risk' doesn't trigger 'risk'), per law. 41 terms are defined in more than one law, so always filter by law when you can.

### 4. Index: `index/build_index.py`
Embeds every chunk and stores it in **Qdrant** (local mode, `data/qdrant/`).
- **What is embedded:** `context_header + text`, so each paragraph carries its law, chapter and article context
- **Two named vectors per point:** `dense` (bge-m3, 1,024-dim, cosine) and `bm25` (sparse, fastembed `Qdrant/bm25`, collection created with `Modifier.IDF`, so Qdrant applies IDF at query time)
- **Payload:** all chunk metadata, usable as filters (`regulation`, `doc_type`, …)
- **Incremental:** point IDs are UUIDs derived from `chunk_id`; each point stores a `text_hash` (text + model names). Re-runs embed only new or changed chunks and delete removed ones. `--recreate` rebuilds from scratch.
- **Search** (`index/search.py`): `dense`, `bm25`, or `hybrid` (both, merged with Reciprocal Rank Fusion inside Qdrant)
- The store sits behind one small interface (`index/store.py`) so it can be swapped for Pinecone later

### 5. Evaluation: `eval/`
**Golden set:** 63 hand-written questions, each labelled with the articles/annexes (`parent_id`s) that answer it, plus a short expected answer for later generation scoring. Every label was checked against the chunk text.
- Questions use everyday wording, not the law's wording ("Can I make a company delete everything it holds about me?"), so retrieval can't win by copying words
- **Types:** lookup 28 · definition 10 · cross-reference 8 · multi-law comparison 7 · **unanswerable 10 (16 %)**
- **Split 70/30, stratified by type:** `golden_dev.jsonl` (45) for tuning, `golden_test.jsonl` (18) for final numbers only

**`run_eval.py`** scores retrieval at **article level**: the top 30 chunks are collapsed to distinct parent articles (first-seen order), then compared with the labels → **Precision@k, Recall@k, Hit@k, MRR**, per question type, plus p50 retrieval latency. Unanswerable questions are skipped here (they're for the refusal rate later). Each run is saved to `data/eval/`.

**Baseline (dev, k = 5, no reranker or expansion yet):**

| Mode | P@5 | R@5 | Hit@5 | MRR | p50 latency |
|---|---|---|---|---|---|
| Dense (bge-m3) | 0.216 | **0.855** | **0.921** | **0.739** | 0.09 s |
| BM25 | 0.095 | 0.368 | 0.447 | 0.313 | 0.06 s |
| Hybrid (RRF) | 0.195 | 0.789 | 0.868 | 0.688 | 0.16 s |

What it shows:
- **Plain RRF hybrid is *worse* than dense alone.** BM25 is good on law wording (finds GDPR Art. 17 for "right to erasure") but weak on everyday questions, and equal-weight RRF lets its noise push good dense results down → Phase 3: weighted fusion and a reranker.
- **Cross-reference questions are the weakest (R@5 0.67):** Art. 11 is found but Annex IV isn't, Art. 51 but not Annex XIII → Phase 4: follow the cross-reference graph.
- **Recitals crowd out articles** (the Data Act device-data question got 5 recitals) → parent expansion / article preference.
- **No law named → wrong law** ("algorithm rejects my loan" retrieved AI Act, not GDPR Art. 22) → Phase 2 router.
- P@5 is capped low by design: most questions have 1–2 relevant articles, so the best possible P@5 is 0.2–0.4.

---

## Setup and running

```bash
uv sync                                   # install dependencies
ollama pull qwen3:8b && ollama pull bge-m3

uv run python -m eu_reg_rag.ingest.download   # 1. PDFs  -> data/raw/
uv run python -m eu_reg_rag.ingest.parse      # 2. Docling -> data/processed/docling/
uv run python -m eu_reg_rag.ingest.chunk      # 3. chunks -> data/processed/chunks.jsonl
uv run python -m eu_reg_rag.ingest.xrefs      # 3b. cross-references -> data/processed/xrefs.jsonl
uv run python -m eu_reg_rag.ingest.definitions  # 3c. glossary -> data/processed/definitions.jsonl
uv run python -m eu_reg_rag.index.build_index  # 4. embeddings -> Qdrant (data/qdrant/)

# try a search: --mode dense | bm25 | hybrid, optional --law gdpr, --type article
uv run python -m eu_reg_rag.index.search "When is an AI system high-risk?" --mode hybrid

# 5. retrieval eval on the dev split (all modes); --split test only for final numbers
uv run python -m eu_reg_rag.eval.run_eval -k 5
```

Every step is idempotent, so re-running only redoes what changed. (The first full index build embeds ~3,400 chunks; on CPU that takes about an hour. Later runs re-embed only changed chunks.)

> **Windows:** the scripts print emoji. On a console that isn't UTF-8, set `PYTHONIOENCODING=utf-8` (or use Windows Terminal).

### Configuration
All settings live in `src/eu_reg_rag/config.py` and can be overridden in `.env` with the `RAG_` prefix:

| Setting | Default | Env var |
|---|---|---|
| Data folder | `data` | `RAG_DATA_DIR` |
| Ollama host | `http://localhost:11434` | `RAG_OLLAMA_HOST` |
| LLM | `qwen3:8b` | `RAG_LLM_MODEL` |
| Embedding model | `bge-m3` | `RAG_EMBED_MODEL` |
| Qdrant path | `data/qdrant` | `RAG_QDRANT_PATH` |
| Collection | `eu_regs` | `RAG_COLLECTION` |

---

## Project layout

```
eu-reg-rag/
├── src/eu_reg_rag/
│   ├── config.py           settings (pydantic-settings, .env)
│   ├── ingest/
│   │   ├── download.py     step 1: EUR-Lex -> PDFs
│   │   ├── parse.py        step 2: PDFs -> DoclingDocument
│   │   ├── chunk.py        step 3: structure-aware chunks
│   │   ├── xrefs.py        step 3b: cross-reference graph
│   │   └── definitions.py  step 3c: definitions glossary + term lookup
│   ├── index/
│   │   ├── embed.py        dense (bge-m3 via Ollama) + BM25 (fastembed) vectors
│   │   ├── store.py        Qdrant: collection, upsert, dense / bm25 / hybrid search
│   │   ├── build_index.py  step 4: chunks -> Qdrant (incremental)
│   │   └── search.py       command-line search for testing
│   └── eval/
│       ├── golden_dev.jsonl    45 questions for tuning
│       ├── golden_test.jsonl   18 held-out questions
│       └── run_eval.py     step 5: P@k / R@k / Hit@k / MRR per mode and type
├── docs/PLAN.md            advanced-RAG roadmap
└── data/                   git-ignored: raw PDFs, parsed docs, chunks, Qdrant
```
