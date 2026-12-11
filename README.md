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
| 4. Embed + index in Qdrant (dense + BM25) | `index/` | ✅ Done (cross-refs + definitions next) |
| 5. Retrieval (hybrid + rerank + expansion) | `retrieve/` | ⬜ Planned |
| 6. Grounded generation + citation check | `generate/` | ⬜ Planned |
| 7. Evaluation (golden dev/test set, P@k / R@k / MRR, RAG Triad, ablations) | `eval/` | ⬜ Planned |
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
- **Built-in validation:** every run checks that recitals and articles run 1…N, and that sections run 1…N within each chapter, with no gaps or duplicates.
- **Chunk IDs** are stable and readable: `ai_act_art6_p2`, `gdpr_rec51`, `nis2_annexI_part3`, `data_governance_act_rec3_part2`

**Current output:** `data/processed/chunks.jsonl`, with **3,374 chunks** (max 2,500 characters each).

| Law | Articles | Recitals | Annexes | Chunks |
|---|---|---|---|---|
| AI Act | 113 | 180 | 13 | 769 |
| GDPR | 99 | 173 | 0 | 459 |
| DSA | 93 | 156 | 0 | 413 |
| DMA | 54 | 109 | 1 | 322 |
| Data Act | 50 | 119 | 0 | 348 |
| Data Governance Act | 38 | 63 | 0 | 191 |
| NIS2 | 46 | 144 | 3 | 388 |
| Cyber Resilience Act | 71 | 130 | 8 | 484 |

### 4. Index: `index/build_index.py`
Embeds every chunk and stores it in **Qdrant** (local mode, `data/qdrant/`).
- **What is embedded:** `context_header + text`, so each paragraph carries its law, chapter and article context
- **Two named vectors per point:** `dense` (bge-m3, 1,024-dim, cosine) and `bm25` (sparse, fastembed `Qdrant/bm25`, collection created with `Modifier.IDF`, so Qdrant applies IDF at query time)
- **Payload:** all chunk metadata, usable as filters (`regulation`, `doc_type`, …)
- **Incremental:** point IDs are UUIDs derived from `chunk_id`; each point stores a `text_hash` (text + model names). Re-runs embed only new or changed chunks and delete removed ones. `--recreate` rebuilds from scratch.
- **Search** (`index/search.py`): `dense`, `bm25`, or `hybrid` (both, merged with Reciprocal Rank Fusion inside Qdrant)
- The store sits behind one small interface (`index/store.py`) so it can be swapped for Pinecone later

---

## Setup and running

```bash
uv sync                                   # install dependencies
ollama pull qwen3:8b && ollama pull bge-m3

uv run python -m eu_reg_rag.ingest.download   # 1. PDFs  -> data/raw/
uv run python -m eu_reg_rag.ingest.parse      # 2. Docling -> data/processed/docling/
uv run python -m eu_reg_rag.ingest.chunk      # 3. chunks -> data/processed/chunks.jsonl
uv run python -m eu_reg_rag.index.build_index  # 4. embeddings -> Qdrant (data/qdrant/)

# try a search: --mode dense | bm25 | hybrid, optional --law gdpr, --type article
uv run python -m eu_reg_rag.index.search "When is an AI system high-risk?" --mode hybrid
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
│   └── ingest/
│       ├── download.py     step 1: EUR-Lex -> PDFs
│       ├── parse.py        step 2: PDFs -> DoclingDocument
│       └── chunk.py        step 3: structure-aware chunks
│   └── index/
│       ├── embed.py        dense (bge-m3 via Ollama) + BM25 (fastembed) vectors
│       ├── store.py        Qdrant: collection, upsert, dense / bm25 / hybrid search
│       ├── build_index.py  step 4: chunks -> Qdrant (incremental)
│       └── search.py       command-line search for testing
├── scratch/                debugging scripts for exploring Docling output
├── tests/                  (empty for now)
├── docs/PLAN.md            advanced-RAG roadmap
└── data/                   git-ignored: raw PDFs, parsed docs, chunks, Qdrant
```
