# Financial Document Intelligence Multi-Agent System

A multi-agent document QA system that answers natural language questions
against financial PDFs using visual page retrieval - no text extraction needed.

Built with ColQwen2 (visual encoder), LangGraph (agent orchestration),
MaxSim reranking (ColBERT-style late interaction), and GPT-4o vision.

---

## Why visual retrieval?

Traditional RAG extracts text from PDFs and embeds it. This breaks on
financial documents - merged table cells, rotated headers, embedded charts,
and footnote markers all get mangled by text extractors. The system ends up
embedding garbage and retrieving garbage.

This system embeds each **page image** directly using ColQwen2. No OCR, no
text extraction - the visual layout, table structure, and charts are preserved
exactly as a human would see them.

---

## Architecture

```
Offline ingestion:
  PDF -> pymupdf (render pages as PNG) -> ColQwen2 (encode page images)
  -> ChromaDB (mean-pooled vector) + disk (.npy patch matrix)

Online query (LangGraph StateGraph):
  Question
    -> Document scope detection (quarterly vs annual signal)
    -> ColQwen2 encodes query
    -> Stage 1: ChromaDB mean-pool retrieval (top-50 candidates)
    -> Stage 2: MaxSim rerank on patch matrices (top-8 pages)
    -> LLM router (gpt-4o-mini) classifies: table | text | visual
    -> Specialist agent (GPT-4o vision) reads page images
    -> Synthesizer LLM writes final answer
    -> Citation builder attaches page references
```

**MaxSim scoring (ColBERT-style):**
```
score(query, page) = Σ over query tokens: max over page patches: cosine_sim(token, patch)
```
Each query token finds its best-matching page patch. Summing across all
query tokens rewards pages where every part of the query finds something
relevant - not just the "most average" page.

---

## Eval results

Tested on a 15-question QA dataset from the Alphabet Q1 2026 earnings release.

| Metric | Baseline | Optimized | Delta |
|---|---|---|---|
| Answer accuracy | 5/13 (38%) | 10/13 (77%) | +39pp |
| Table accuracy | 4/9 (44%) | 8/9 (89%) | +45pp |
| Retrieval precision@3 | 13/13 (100%) | 13/13 (100%) | - |
| Negative handling | 2/2 (100%) | 2/2 (100%) | - |
| Avg response time | 10.2s | 11.6s | +1.4s |

Key improvement: two prompt changes (top_k 3->8, visual agent read-not-compute
instruction) moved answer accuracy from 38% to 77% with no architecture changes.

---

## Project structure

```
.
├── ingestion/
│   ├── pdf_renderer.py     # PDF -> PNG pages (pymupdf)
│   ├── embedder.py         # ColQwen2 visual encoder
│   └── vector_store.py     # ChromaDB + MaxSim reranking
├── query/
│   ├── state.py            # LangGraph QueryState TypedDict
│   ├── nodes.py            # All pipeline nodes
│   └── graph.py            # LangGraph StateGraph assembly
├── eval/
│   └── qa_dataset.json     # 15-question labeled QA dataset
├── api/
│   ├── models.py           # Pydantic request/response schemas
│   └── routes.py           # FastAPI route handlers
├── data/
│   └── pdfs/               # Drop PDFs here (gitignored)
├── main.py                 # FastAPI app entry point
├── ingest.py               # Ingestion pipeline CLI
├── query_pipeline.py       # Interactive query CLI
├── eval.py                 # Evaluation harness
├── colab_ingest.ipynb      # GPU ingestion on Google Colab
├── recover_index.py        # Rebuild ChromaDB from .npy files
├── DEVLOG.md               # Technical decision log
└── requirements.txt
```

---

## Setup

**1. Install dependencies**
```bash
# With GPU (recommended for ingestion)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt

# CPU only
pip install -r requirements.txt
```

**2. Set API key**
```bash
cp .env.example .env
# Add your OpenAI API key to .env
```

**3. Add PDFs**
```
data/pdfs/your_document.pdf
```

**4. Ingest**
```bash
python ingest.py
```
First run downloads ColQwen2 (~4GB). CPU ingestion: ~75s/page.
For large documents (100+ pages) use the Colab notebook for GPU speed.

---

## Usage

**Interactive query CLI**
```bash
python query_pipeline.py
```
```
Question: What was total revenue in Q1 2026?
[scope] Quarterly signal detected -> earnings release
[classify] Query type -> table
Answer: Alphabet's total revenue in Q1 2026 was $109,896 million.
Sources: [2026q1-alphabet-earnings-release] Page 2, 7, 9
```

**REST API**
```bash
uvicorn main:app --reload --port 8000
# Docs: http://localhost:8000/docs
```

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What was Google Cloud revenue?"}'
```

**Run evaluation**
```bash
python eval.py --save
```

---

## Multi-document support

The system handles multiple documents with automatic scope detection.
Temporal signals in the query restrict retrieval to the relevant document:

| Signal | Routes to |
|---|---|
| "Q1 2026", "quarterly", "earnings" | earnings release |
| "full year", "annual", "10-K" | annual report |
| no signal | all documents |

Add new documents: ingest the PDF, then add the mapping in `query/nodes.py`
under `QUARTERLY_DOCS` or `ANNUAL_DOCS`.

---

## Google Colab ingestion (for large PDFs)

Open `colab_ingest.ipynb` in Google Colab, set runtime to T4 GPU, and run all
cells. Downloads `ingest_output.zip` with the ChromaDB and embeddings to merge
into your local project. Reduces 104-page 10-K from ~2 hours (CPU) to ~12
minutes (T4).

---

## Tech stack

| Component | Technology |
|---|---|
| PDF rendering | pymupdf |
| Visual encoder | ColQwen2 v1.0 (vidore) |
| Vector store | ChromaDB |
| Patch storage | NumPy .npy |
| Agent framework | LangGraph |
| Router LLM | GPT-4o-mini |
| Synthesizer LLM | GPT-4o (multimodal) |
| Backend API | FastAPI + uvicorn |
| Language | Python 3.11 |

---

## Technical decisions

See [DEVLOG.md](DEVLOG.md) for detailed reasoning behind every architectural
decision: why visual retrieval over text extraction, mean pooling vs MaxSim,
multi-agent over single LLM, LLM router vs keyword classifier, and analysis
of eval failures with root causes.
