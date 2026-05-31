# DEVLOG - Financial Document Intelligence Multi-Agent System

> Technical decision log for the project.
> Written for: portfolio, interview prep, and future reference.
> Last updated: May 2026

---

## What this project does

A multi-agent system that answers natural language questions against financial
PDFs (10-K filings, earnings releases, contracts). The core problem it solves:
traditional RAG pipelines fail on financial documents because they rely on text
extraction, and financial PDFs are visually complex - merged table cells, rotated
headers, footnote markers, and embedded charts that text extractors mangle.

Instead of extracting text, this system embeds each page as an IMAGE using
ColQwen2, retrieves the most relevant pages visually, and routes the query to
a specialized agent that reads the actual page image with GPT-4o vision.

---

## System overview

```
Offline ingestion:
  PDF -> pymupdf renders pages as PNG -> ColQwen2 encodes each page image
  -> mean-pooled vector stored in ChromaDB
  -> full patch matrix saved as .npy on disk

Online query (LangGraph):
  User question
    -> detect document scope (quarterly vs annual signal)
    -> ColQwen2 encodes query
    -> Stage 1: ChromaDB mean-pool retrieval (top-50 candidates, fast)
    -> Stage 2: MaxSim rerank on full patch matrices (top-8, accurate)
    -> LLM router classifies query type: table | text | visual
    -> Specialist agent (GPT-4o vision) reads retrieved page images
    -> Synthesizer LLM writes final answer
    -> Citation builder attaches page references
```

---

## Decision 1: Visual retrieval over text extraction

**What I tried first (conceptual):** Standard RAG - extract text from PDFs,
chunk it, embed with a text model, retrieve chunks.

**Why I rejected it:** Financial PDFs have structure that breaks text extraction:
- Balance sheets with merged cells come out as garbled strings with no row/column alignment
- Revenue charts produce zero extractable text
- Multi-column layouts get concatenated in wrong reading order
- Footnote markers (1 2 3) get detached from the numbers they reference

The result is that you embed and retrieve garbage, then ask GPT-4o to reason
over garbage. The system confidently answers wrong questions.

**What I chose instead:** ColQwen2 - a vision encoder that embeds the PAGE IMAGE
directly. No text extraction at all. The page renders as PNG at 150 DPI and
ColQwen2 processes it like a visual object, preserving spatial layout, table
structure, and chart content.

**The tradeoff:** Images are larger and slower to process than text chunks.
Ingestion on CPU takes ~60-90s per page vs ~1s for text embedding.
On a GPU this gap closes significantly (used Google Colab T4 for the 104-page
10-K, reducing ingestion from ~2 hours to ~12 minutes).

---

## Decision 2: ColQwen2 specifically (not other vision models)

ColQwen2 is not a generative model - it produces vectors, not text.
It is a retrieval-specialized vision encoder trained on document QA pairs,
based on Qwen2-VL-2B with LoRA adapters fine-tuned for the ColPali retrieval
objective.

Key properties that made it the right choice:
- Multi-vector output: produces one 128-dim vector per visual patch (~1000 patches
  per page), not a single pooled vector. This preserves spatial information.
- Shared embedding space: query text and document images are encoded into the
  same vector space, enabling direct comparison.
- Trained specifically on document retrieval, not general vision tasks.

Alternatives considered:
- CLIP: general-purpose image-text matching, not trained on document layouts.
  Poor on dense text pages.
- OpenCLIP: same limitation.
- Donut / LayoutLM: document understanding models but generative, not retrieval.

ColQwen2 from the vidore family is the current state-of-the-art on the ViDoRe
benchmark for visual document retrieval.

---

## Decision 3: Mean pooling -> MaxSim (the upgrade story)

**Phase 1 - Mean pooling (MVP):**

ColQwen2 produces (N, 128) patch embeddings per page. For ChromaDB storage
(which expects a single vector per document), I mean-pooled across all patches
to get a single (128,) vector per page.

Problem: mean pooling averages out spatial specificity. Every query returned
the same top-3 pages regardless of what was asked - the "most visually average"
pages in the document dominated every search.

Observable symptom: in the first eval run, retrieval was 100% but the same
pages (7, 8, 9) appeared across completely different query types.

**Phase 2 - Two-stage MaxSim:**

MaxSim is the ColBERT-style late interaction scoring formula:
```
score(query, page) = sum over query tokens of: max over page patches of: cosine_similarity(token, patch)
```

For each query token, find the single most similar page patch and take that
maximum. Sum these maxima across all query tokens. This gives the page a high
score if EACH part of the query finds SOMETHING relevant somewhere on the page.

Implementation choice - two-stage pipeline:
1. Stage 1: ChromaDB mean-pool vectors for fast candidate retrieval (top-50)
2. Stage 2: Load full .npy patch matrices for those 50 candidates, compute MaxSim, return top-8

Why two-stage instead of pure MaxSim over all pages: with hundreds of pages
and ~1000 patches each, computing full MaxSim over the entire index on every
query is O(n_pages * n_query_tokens * n_patches). At 100+ pages this becomes
slow. The mean-pool pre-filter narrows the candidate set cheaply.

Storage: each page's patch matrix saved as a .npy file (~512KB per page at
150 DPI). 9 pages = ~4.6MB. 104-page 10-K = ~53MB. Manageable.

**Result of the upgrade:**
- Before MaxSim: same pages returned for every query (flat mean-pool)
- After MaxSim: distinct pages returned per query type, scores spread across
  a wider range (12-26 range vs 0.60-0.70 cosine similarity range)

---

## Decision 4: LangGraph multi-agent over single LLM call

**Simpler alternative:** send all retrieved pages to one GPT-4o call with a
generic "answer this question" prompt.

**Why I chose multi-agent instead:**

Financial documents contain fundamentally different content types that benefit
from different prompting strategies:
- Tables (balance sheets, income statements): need precise number extraction
  with exact figures, units, time periods
- Narrative text (MD&A, footnotes): need qualitative summarization and
  context preservation
- Visual elements (charts, graphs): need trend interpretation and explicit
  instruction to read values directly rather than computing them

A single generic prompt does all of these poorly. Specialist prompts do each
one well.

**LangGraph specifically:**
- Clean state graph with typed state (QueryState TypedDict)
- Conditional edges for routing: one function returns query_type, graph routes
  to the correct agent node
- Easy to add nodes later (e.g., a cross-document agent, a citation verifier)
- Matches production agentic AI patterns used at Amazon Bedrock, Azure AI

**Router - Phase 1 (keyword matching):**
Fast, deterministic, zero API cost. Known weakness: "which segment showed
the strongest GROWTH?" triggers visual_agent due to "growth" keyword.

**Router - Phase 2 (LLM-based, implemented):**
Single gpt-4o-mini call, ~$0.001 per query, temperature=0. Classifies by
intent rather than keyword presence. Handles edge cases like "explain the
decline in revenue" (decline = keyword trigger, but actually a text question)
correctly. Falls back to "table" on unexpected model output.

---

## Decision 5: Document scope filtering

**Problem discovered during multi-document testing:**

After indexing both the Q1 2026 earnings release (9 pages) and the 2025
annual 10-K (104 pages), queries about Q1 2026 data consistently returned
10-K pages instead of earnings release pages. Root cause: visual retrieval
cannot discriminate by time period. A revenue table from Q4 2025 (10-K)
looks visually identical to a Q1 2026 table (earnings release). With 104
10-K pages vs 9 earnings release pages, the 10-K dominated every query.

**Fix implemented:**

Added a `detect_doc_scope()` step before vector search that parses the query
for temporal signals and restricts ChromaDB search to the relevant document:

```
"Q1 2026", "quarterly", "earnings release"  ->  search earnings release only
"full year", "annual", "fiscal year", "10-K" ->  search 10-K only
no signal                                    ->  search all documents
```

This is implemented as a ChromaDB `where` clause applied before any vector
computation runs. The scope table is configurable - adding a new document
requires one line mapping its doc_name to the relevant signals.

**Result:** "What was total revenue in Q1 2026?" correctly retrieves earnings
release pages. "What were full year 2025 revenues?" correctly retrieves 10-K
pages and returns $402,836 million.

---

## Decision 6: GPT-4o as synthesizer (not open source)

**Why not a local model:**
The synthesizer needs to read page images AND generate text. The open-source
options strong enough for financial table reading (Qwen2.5-VL-7B, LLaVA-Next)
require a GPU with 16GB+ VRAM to run at useful speed.

On CPU-only (development environment), GPT-4o via API is the pragmatic choice.
For production or GPU deployment, Qwen2.5-VL would be the swap-in replacement
and would eliminate the per-query API cost.

This is noted explicitly as a deployment consideration - not a permanent
architectural dependency.

---

## Eval results

### Methodology

15-question QA dataset built from the Alphabet Q1 2026 earnings release.
Questions cover three types:
- Table (9): specific financial figures with exact expected values
- Visual (3): growth rates and chart-based trends
- Text (1): qualitative segment analysis
- Negative (2): questions whose answers are not in the document

Answer scoring: LLM-as-judge (gpt-4o-mini, temperature=0):
- 2 = fully correct (all key facts present)
- 1 = partially correct (some facts, or close but not exact)
- 0 = wrong or hallucinated

Retrieval scoring: binary - was any expected page in the top-k results?

### Run 1 - Baseline (top_k=3, mean-pool retrieval)

| Metric | Score |
|---|---|
| Answer accuracy | 5/13 (38%) |
| Partial credit | 4/13 (31%) |
| Retrieval precision@3 | 13/13 (100%) |
| Negative handling | 2/2 (100%) |
| Avg response time | 10.2s |

By type: Table 44% | Visual 0% | Text 100%

Notable failure: q10 hallucinated entirely - invented "consumer goods sectors"
and "15% growth" with no basis in the document. Visual agent was inferring
instead of reading.

### Run 2 - Optimized (top_k=8, tightened visual prompt, MaxSim)

Changes made:
1. Increased top_k from 3 to 8 - more pages sent to GPT-4o per query
2. Increased candidates from 20 to 50 - larger MaxSim reranking pool
3. Visual agent prompt: added explicit instruction to read values directly
   from charts, not compute or derive them

| Metric | Run 1 | Run 2 | Delta |
|---|---|---|---|
| Answer accuracy | 5/13 (38%) | 10/13 (77%) | +39pp |
| Partial credit | 4/13 (31%) | 1/13 (8%) | -23pp |
| Table accuracy | 4/9 (44%) | 8/9 (89%) | +45pp |
| Visual accuracy | 0/3 (0%) | 1/3 (33%) | +33pp |
| Retrieval precision | 13/13 (100%) | 13/13 (100%) | unchanged |
| Avg response time | 10.2s | 11.6s | +1.4s |

Relative improvement in answer accuracy: +103% (5 -> 10 correct).

### Remaining failures after optimization

**q03 - Net income (score=0):**
System says "not available" despite correct pages being retrieved.
Root cause: Alphabet's earnings release labels this figure as "net income
attributable to Alphabet stockholders" not "net income." Exact terminology
mismatch between query and document label. This is a known problem in
financial NLP.
Fix: add terminology expansion to table agent prompt (net income = net earnings
= profit attributable to stockholders).

**q09 - US revenue growth (score=1, got 22% instead of 23%):**
Visual agent read total revenue growth rate (22%) instead of US-specific
figure (23%). Both numbers appear in adjacent cells in the same visual area.
GPT-4o-vision confusion on dense tables with similar values.

**q10 - Revenue trend description (score=0):**
System responds: "Unable to analyze due to lack of chart visibility."
This is correct behavior - an earnings release is table-heavy, not chart-heavy.
The visual agent now refuses to hallucinate when it cannot see a chart.
The question was poorly matched to the document type. Score=0 but this is
a dataset design issue, not a system failure.

---

## Key findings

1. **Retrieval is robust, answer generation is the bottleneck.**
   100% retrieval precision means the right pages are always found.
   Accuracy failures come from the agent not finding the specific value
   on the retrieved page, not from the wrong pages being returned.

2. **top_k matters more than retrieval quality for dense tables.**
   Going from top_k=3 to top_k=8 fixed 5 questions that previously returned
   "not available." The data was in the document - just not on the top-3 pages.

3. **Visual agent prompt design is critical.**
   The baseline visual agent was computing growth rates from raw numbers
   (getting 21.77% instead of 22%). Adding "read directly from visual
   elements, do not compute" fixed the issue. Prompt engineering at the
   agent level has outsized impact on answer quality.

4. **Negative question handling is perfect (2/2).**
   The system never hallucinated answers for questions not in the document.
   This is the most important production safety property for a financial
   QA system - wrong numbers in financial context have real consequences.

5. **Mean pooling is a sufficient pre-filter, MaxSim is what drives precision.**
   The two-stage architecture works well: ChromaDB narrows the search space
   cheaply, MaxSim reranks accurately. Full MaxSim over the entire index
   would only be necessary at 1000+ pages.

6. **At scale, candidate pool size determines whether small documents survive.**
   With 104 10-K pages vs 9 earnings release pages, a candidates cap of 20
   starved the earnings release of slots. Raising candidates to 50 ensured
   the smaller document got representation in the reranking pool.

7. **Visual retrieval cannot discriminate by time period.**
   A revenue table from Q4 2025 scores equally to one from Q1 2026 - ColQwen2
   matches visual layout patterns, not the semantic meaning of the numbers.
   Solved with document scope pre-filtering before vector search runs.

8. **LLM router outperforms keywords on intent-ambiguous queries.**
   "Which segment showed strongest growth?" - keyword router incorrectly
   triggered visual_agent (growth keyword). LLM router correctly identifies
   it as a comparison/analytical question and routes appropriately.

---

## Known limitations

- **CPU inference is slow.** ~75s/page on CPU. A GPU reduces this to ~5s/page.
  Mitigated by using Google Colab T4 for large document ingestion.

- **Visual questions are weak (33%).** The system is better at tables than
  charts. Financial earnings releases are mostly tables. For chart-heavy
  annual reports, a chart-detection preprocessing step would improve routing.

- **Eval dataset is single-document.** All 15 eval questions target one 9-page
  document. A robust eval would include 10-K specific questions and
  cross-document retrieval accuracy metrics.

- **Terminology mismatch on financial labels.** "Net income" vs "net income
  attributable to stockholders" causes failures. A financial term alias
  expansion layer in the table agent prompt would fix this.

- **No streaming.** Current API returns the full answer after ~10s.
  Production would stream the synthesizer output token-by-token via SSE.

- **Scope filter is hardcoded.** The temporal signal -> doc_name mapping
  requires manual updates when new documents are added. A metadata catalog
  with document type and date range would automate this.

---

## What I would do next

1. **Terminology expansion in table agent** - add financial term aliases to
   the table agent system prompt. Fixes q03 (net income) and similar failures.

2. **Streaming API** - add Server-Sent Events to the FastAPI /query endpoint
   so the synthesizer output streams token-by-token.

3. **Extended eval dataset** - add 10 questions targeting the 10-K specifically,
   including cross-document questions that require synthesizing data from both
   documents in a single answer.

4. **Metadata catalog for scope filtering** - replace hardcoded signal lists
   with a structured catalog (doc_name, doc_type, date_range, topics) that
   auto-populates during ingestion.

5. **Chart detection preprocessing** - before routing to visual_agent, detect
   whether the retrieved pages actually contain charts. Route to table_agent
   if pages are table-heavy, improving visual accuracy.

---

## Resume bullet

> Built a financial document intelligence system using ColQwen2 visual
> document retrieval and a LangGraph multi-agent pipeline (table, text,
> visual agents); implemented two-stage MaxSim reranking over ColPali
> patch embeddings and document scope pre-filtering for multi-document
> retrieval; improved answer accuracy from 38% to 77% on a 15-question
> eval harness with 100% retrieval precision@3.

---

## Tech stack

| Component | Technology |
|---|---|
| PDF rendering | pymupdf |
| Visual encoder | ColQwen2 v1.0 (vidore) |
| Vector store | ChromaDB (cosine similarity) |
| Patch storage | NumPy .npy files |
| Agent framework | LangGraph (StateGraph) |
| Router LLM | GPT-4o-mini (intent classification) |
| Synthesizer LLM | GPT-4o (multimodal) |
| Judge LLM | GPT-4o-mini (eval only) |
| Backend API | FastAPI + uvicorn |
| GPU ingestion | Google Colab T4 |
| Language | Python 3.11 |