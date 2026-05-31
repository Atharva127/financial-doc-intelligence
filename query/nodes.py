"""
query/nodes.py - All LangGraph node functions.

Node execution order:
    retrieve -> classify -> [table|text|visual agent] -> synthesize -> citations
"""

import base64
from pathlib import Path
from openai import OpenAI
from dotenv import load_dotenv

from ingestion.embedder import PageEmbedder
from ingestion.vector_store import DocumentVectorStore
from query.state import QueryState

load_dotenv()

# Singletons
_embedder = None
_store = None

def get_embedder():
    global _embedder
    if _embedder is None:
        _embedder = PageEmbedder(model_name="vidore/colqwen2-v1.0")
    return _embedder

def get_store():
    global _store
    if _store is None:
        _store = DocumentVectorStore(persist_dir="./chroma_db")
    return _store


# ── Document scope detection ──────────────────────────────────────────────────
# Maps temporal signals to specific doc_names in the index.
# Prevents large document collections from drowning out smaller ones.

QUARTERLY_SIGNALS = [
    "q1 2026", "q2 2026", "q3 2026", "q4 2026",
    "first quarter 2026", "quarterly earnings",
    "earnings release", "q1", "quarterly"
]

ANNUAL_SIGNALS = [
    "full year", "annual", "fiscal year", "fy2025",
    "10-k", "yearly", "year ended", "full year 2025"
]

# Update these when you add new documents to the index
QUARTERLY_DOCS = ["2026q1-alphabet-earnings-release"]
ANNUAL_DOCS    = ["alphabet_10k_2025"]


def detect_doc_scope(query: str) -> list | None:
    """
    Returns a list of doc_names to restrict search to, or None for all docs.

    Logic:
      - Query mentions quarterly/Q1/earnings -> search only quarterly docs
      - Query mentions full year/annual/10-K  -> search only annual docs
      - No signal                             -> search all docs
    """
    q = query.lower()

    if any(s in q for s in QUARTERLY_SIGNALS):
        print(f"[scope] Quarterly signal detected -> {QUARTERLY_DOCS}")
        return QUARTERLY_DOCS

    if any(s in q for s in ANNUAL_SIGNALS):
        print(f"[scope] Annual signal detected -> {ANNUAL_DOCS}")
        return ANNUAL_DOCS

    return None   # no filter, search everything


# ── Helpers ───────────────────────────────────────────────────────────────────

def _encode_image(image_path: str) -> str:
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")

def _build_image_messages(pages: list, text_prompt: str) -> list:
    content = [{"type": "text", "text": text_prompt}]
    for page in pages:
        image_path = page.get("image_path", "")
        if not Path(image_path).exists():
            continue
        b64 = _encode_image(image_path)
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{b64}", "detail": "high"}
        })
    return content


# ── Node 1: Retrieve ──────────────────────────────────────────────────────────

def retrieve_pages(state: QueryState) -> dict:
    """
    Two-stage retrieval with optional document scope filtering.

    1. detect_doc_scope() - restrict search to relevant document(s)
    2. ChromaDB mean-pool candidates (fast)
    3. MaxSim rerank (accurate)
    """
    print(f"\n[retrieve] Query: '{state['query']}'")

    embedder = get_embedder()
    store    = get_store()

    query_mean, query_tokens = embedder.embed_query_full(state["query"])

    # Detect which document(s) to search
    doc_scope = detect_doc_scope(state["query"])

    pages = store.query_maxsim(
        query_mean=query_mean,
        query_tokens=query_tokens,
        top_k=8,
        candidates=min(50, store.collection.count()),
        doc_names=doc_scope
    )

    for p in pages:
        score = p.get("maxsim_score", p.get("similarity_score"))
        print(f"  -> {p['doc_name']} page {p['page_num']}  maxsim_score={score}")

    return {"retrieved_pages": pages}


# ── Node 2: Classify ──────────────────────────────────────────────────────────

def classify_query(state: QueryState) -> dict:
    """
    LLM-based query classifier using gpt-4o-mini.
    More reliable than keyword matching - understands intent, not just words.
    Cost: ~$0.001 per query.
    """
    client = OpenAI()

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{
            "role": "user",
            "content": (
                "Classify this financial document question into exactly one category.\n\n"
                "table  = asks for specific numbers, figures, or financial metrics\n"
                "visual = asks about charts, trends, growth rates, or visual patterns\n"
                "text   = asks about narrative, strategy, risks, or qualitative analysis\n\n"
                f"Question: {state['query']}\n\n"
                "Reply with exactly one word: table, visual, or text"
            )
        }],
        max_tokens=5,
        temperature=0
    )

    raw = response.choices[0].message.content.strip().lower()

    # Validate - fall back to table if unexpected response
    query_type = raw if raw in {"table", "visual", "text"} else "table"

    print(f"[classify] Query type -> {query_type}")
    return {"query_type": query_type}


# ── Node 3a: Table Agent ──────────────────────────────────────────────────────

def table_agent(state: QueryState) -> dict:
    print("[table_agent] Extracting financial data from pages...")
    client = OpenAI()

    prompt = (
        f"You are a financial table extraction specialist.\n"
        f"User question: {state['query']}\n\n"
        f"Analyze the document pages. Focus on tables, numbers, and structured "
        f"financial data. Extract the specific figures that answer the question. "
        f"Be precise - include exact numbers, units, and time periods. "
        f"If the data is not present, say so clearly."
    )

    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": _build_image_messages(state["retrieved_pages"], prompt)}],
        max_tokens=1000
    )

    agent_outputs = dict(state.get("agent_outputs") or {})
    agent_outputs["table"] = response.choices[0].message.content
    print("[table_agent] Done.")
    return {"agent_outputs": agent_outputs}


# ── Node 3b: Text Agent ───────────────────────────────────────────────────────

def text_agent(state: QueryState) -> dict:
    print("[text_agent] Reading narrative sections...")
    client = OpenAI()

    prompt = (
        f"You are a financial document analyst specializing in qualitative analysis.\n"
        f"User question: {state['query']}\n\n"
        f"Focus on narrative text: MD&A, footnotes, risk factors, "
        f"forward-looking statements, and business commentary. "
        f"If the answer is not in these pages, say so clearly."
    )

    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": _build_image_messages(state["retrieved_pages"], prompt)}],
        max_tokens=1000
    )

    agent_outputs = dict(state.get("agent_outputs") or {})
    agent_outputs["text"] = response.choices[0].message.content
    print("[text_agent] Done.")
    return {"agent_outputs": agent_outputs}


# ── Node 3c: Visual Agent ─────────────────────────────────────────────────────

def visual_agent(state: QueryState) -> dict:
    print("[visual_agent] Analyzing charts and graphs...")
    client = OpenAI()

    prompt = (
        f"You are a financial chart and visualization analyst.\n"
        f"User question: {state['query']}\n\n"
        f"Focus on charts, bar graphs, line graphs, pie charts, and visual data. "
        f"Read percentage figures and values DIRECTLY from the visual elements. "
        f"Do not compute or derive numbers - only report what is explicitly shown. "
        f"If no relevant charts are present, say so clearly. Do not guess or infer."
    )

    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": _build_image_messages(state["retrieved_pages"], prompt)}],
        max_tokens=1000
    )

    agent_outputs = dict(state.get("agent_outputs") or {})
    agent_outputs["visual"] = response.choices[0].message.content
    print("[visual_agent] Done.")
    return {"agent_outputs": agent_outputs}


# ── Node 4: Synthesize ────────────────────────────────────────────────────────

def synthesize(state: QueryState) -> dict:
    print("[synthesize] Writing final answer...")
    client = OpenAI()

    agent_outputs = state.get("agent_outputs") or {}
    findings = "\n\n".join([
        f"=== {name.upper()} AGENT ===\n{output}"
        for name, output in agent_outputs.items()
    ])

    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a senior financial analyst. Synthesize findings from "
                    "specialized agents into a clear, concise answer. Be direct. "
                    "Use bullet points for multiple data points. Do not repeat facts."
                )
            },
            {
                "role": "user",
                "content": f"Question: {state['query']}\n\nAgent findings:\n{findings}"
            }
        ],
        max_tokens=800
    )

    print("[synthesize] Done.")
    return {"final_answer": response.choices[0].message.content}


# ── Node 5: Citations ─────────────────────────────────────────────────────────

def build_citations(state: QueryState) -> dict:
    citations = []
    for page in state.get("retrieved_pages", []):
        score = page.get("maxsim_score", page.get("similarity_score", 0))
        citations.append({
            "doc_name":   page["doc_name"],
            "page_num":   page["page_num"],
            "score":      score,
            "image_path": page["image_path"]
        })
    return {"citations": citations}