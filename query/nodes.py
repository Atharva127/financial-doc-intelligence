"""
query/nodes.py - All LangGraph node functions.

Table agent uses an agentic loop with tool calling (ReAct pattern).
Text and visual agents use direct GPT-4o calls.
All nodes have structured logging, error handling, and retry.
"""

import base64
import json
from pathlib import Path

from openai import OpenAI, RateLimitError, APIError, APIConnectionError, APITimeoutError
from dotenv import load_dotenv

from ingestion.embedder import PageEmbedder
from ingestion.vector_store import DocumentVectorStore
from query.state import QueryState
from query.tools import OPENAI_TOOL_SPECS, execute_tool
from utils.logging_config import get_logger, with_retry, Timer

load_dotenv()
logger = get_logger(__name__)

OPENAI_RETRYABLE = (RateLimitError, APIError, APIConnectionError, APITimeoutError)
MAX_AGENT_ITERATIONS = 5

_embedder = None
_store    = None

def get_embedder() -> PageEmbedder:
    global _embedder
    if _embedder is None:
        _embedder = PageEmbedder(model_name="vidore/colqwen2-v1.0")
    return _embedder

def get_store() -> DocumentVectorStore:
    global _store
    if _store is None:
        _store = DocumentVectorStore(persist_dir="./chroma_db")
    return _store


# ── Document scope detection ──────────────────────────────────────────────────

QUARTERLY_SIGNALS = [
    "q1 2026", "q2 2026", "q3 2026", "q4 2026",
    "first quarter", "quarterly earnings",
    "earnings release", "quarterly"
]
ANNUAL_SIGNALS = [
    "full year", "annual", "fiscal year", "fy2025",
    "10-k", "yearly", "year ended", "full year 2025"
]
QUARTERLY_DOCS = ["2026q1-alphabet-earnings-release"]
ANNUAL_DOCS    = ["alphabet_10k_2025"]


def detect_doc_scope(query: str) -> list | None:
    q = query.lower()
    if any(s in q for s in QUARTERLY_SIGNALS):
        logger.info(f"Quarterly scope -> {QUARTERLY_DOCS}")
        return QUARTERLY_DOCS
    if any(s in q for s in ANNUAL_SIGNALS):
        logger.info(f"Annual scope -> {ANNUAL_DOCS}")
        return ANNUAL_DOCS
    return None


# ── Helpers ───────────────────────────────────────────────────────────────────

def _encode_image(image_path: str) -> str:
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")

def _build_image_messages(pages: list, text_prompt: str) -> list:
    content = [{"type": "text", "text": text_prompt}]
    missing = 0
    for page in pages:
        image_path = page.get("image_path", "")
        if not Path(image_path).exists():
            missing += 1
            continue
        b64 = _encode_image(image_path)
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{b64}", "detail": "high"}
        })
    if missing:
        logger.warning(f"{missing} page images not found on disk")
    return content

@with_retry(max_attempts=3, base_delay=2.0, retryable_exceptions=OPENAI_RETRYABLE)
def _call_openai(client: OpenAI, **kwargs) -> str:
    """Simple OpenAI call - returns content string."""
    response = client.chat.completions.create(**kwargs)
    return response.choices[0].message.content

@with_retry(max_attempts=3, base_delay=2.0, retryable_exceptions=OPENAI_RETRYABLE)
def _call_openai_agent(client: OpenAI, messages: list, tools: list):
    """
    OpenAI call for the agentic loop.
    Returns the full message object (not just content) so we can
    inspect tool_calls and append to conversation history.
    """
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=messages,
        tools=tools,
        tool_choice="auto",
        max_tokens=1000
    )
    return response.choices[0].message


# ── Node 1: Retrieve ──────────────────────────────────────────────────────────

def retrieve_pages(state: QueryState) -> dict:
    logger.info(f"Query: '{state['query']}'")
    try:
        embedder  = get_embedder()
        store     = get_store()
        doc_scope = detect_doc_scope(state["query"])

        with Timer() as t:
            query_mean, query_tokens = embedder.embed_query_full(state["query"])
        logger.info(f"Query encoded in {t.elapsed}s")

        with Timer() as t:
            pages = store.query_maxsim(
                query_mean=query_mean,
                query_tokens=query_tokens,
                top_k=8,
                candidates=min(50, store.collection.count()),
                doc_names=doc_scope
            )
        logger.info(f"MaxSim done in {t.elapsed}s -> {len(pages)} pages")

        for p in pages:
            score = p.get("maxsim_score", p.get("similarity_score"))
            logger.info(f"  {p['doc_name']} p{p['page_num']} score={score}")

        return {"retrieved_pages": pages}

    except Exception as e:
        logger.error(f"Retrieval failed: {e}")
        raise


# ── Node 2: Classify ──────────────────────────────────────────────────────────

def classify_query(state: QueryState) -> dict:
    logger.info("Classifying query intent")
    client = OpenAI()
    try:
        with Timer() as t:
            raw = _call_openai(
                client,
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": (
                    "Classify this financial document question into exactly one category.\n\n"
                    "table  = asks for specific numbers, figures, or financial metrics\n"
                    "visual = asks about charts, trends, growth rates, or visual patterns\n"
                    "text   = asks about narrative, strategy, risks, or qualitative analysis\n\n"
                    f"Question: {state['query']}\n\n"
                    "Reply with exactly one word: table, visual, or text"
                )}],
                max_tokens=5,
                temperature=0
            )
        query_type = raw.strip().lower()
        query_type = query_type if query_type in {"table", "visual", "text"} else "table"
        logger.info(f"Classified as '{query_type}' in {t.elapsed}s")
        return {"query_type": query_type}

    except Exception as e:
        logger.error(f"Classification failed, defaulting to 'table': {e}")
        return {"query_type": "table"}


# ── Node 3a: Table Agent (agentic loop with tool use) ─────────────────────────

TABLE_AGENT_SYSTEM_PROMPT = """You are a financial table extraction specialist with access to tools.

Follow this process for every question:
1. Call lookup_financial_term_aliases first to find all names the metric might appear under in the document
2. Carefully read the document pages to locate the relevant data using all alias names
3. Extract the exact values - do not estimate or round
4. If the question involves growth rates or comparisons, call calculate_growth_rate or compare_financial_metrics
5. Write a precise, direct answer with exact numbers and units

Important: Always use tools for computation. Never eyeball percentages."""


def table_agent(state: QueryState) -> dict:
    """
    Table agent with ReAct agentic loop.

    GPT-4o can call tools multiple times before writing the final answer.
    Tool calls are logged for per-component evaluation.
    """
    logger.info("Table agent: starting agentic loop")
    client = OpenAI()

    # Build initial message with page images
    initial_content = _build_image_messages(
        state["retrieved_pages"],
        f"Question: {state['query']}\n\nAnalyze these document pages to answer the question. "
        f"Use the available tools to ensure precision."
    )

    messages = [
        {"role": "system", "content": TABLE_AGENT_SYSTEM_PROMPT},
        {"role": "user",   "content": initial_content}
    ]

    tools_called = []   # track for per-component eval
    final_output = None

    try:
        for iteration in range(MAX_AGENT_ITERATIONS):
            logger.info(f"Table agent iteration {iteration + 1}/{MAX_AGENT_ITERATIONS}")

            with Timer() as t:
                msg = _call_openai_agent(client, messages, OPENAI_TOOL_SPECS)
            logger.info(f"GPT-4o responded in {t.elapsed}s")

            # No tool calls = agent is done
            if not msg.tool_calls:
                logger.info(f"Table agent done after {iteration + 1} iteration(s)")
                final_output = msg.content or "No answer found in document."
                break

            # Log and execute each tool call
            logger.info(f"Agent calling {len(msg.tool_calls)} tool(s)")
            messages.append(msg)  # add assistant message (with tool_calls) to history

            for tool_call in msg.tool_calls:
                tool_name = tool_call.function.name
                tools_called.append(tool_name)
                logger.info(f"  Tool: {tool_name}({tool_call.function.arguments})")

                result = execute_tool(tool_call)
                logger.info(f"  Result: {result}")

                # Feed tool result back into conversation
                messages.append({
                    "role":         "tool",
                    "tool_call_id": tool_call.id,
                    "content":      json.dumps(result)
                })

        else:
            # Reached max iterations - use last assistant content
            logger.warning(f"Table agent hit max iterations ({MAX_AGENT_ITERATIONS})")
            final_output = msg.content or "Max iterations reached without final answer."

        logger.info(f"Tools used: {tools_called}")

    except Exception as e:
        logger.error(f"Table agent failed: {e}")
        final_output = f"[table_agent error: {type(e).__name__}]"
        tools_called = []

    agent_outputs = dict(state.get("agent_outputs") or {})
    agent_outputs["table"]        = final_output
    agent_outputs["tools_called"] = tools_called  # stored for eval
    return {"agent_outputs": agent_outputs}


# ── Node 3b: Text Agent ───────────────────────────────────────────────────────

def text_agent(state: QueryState) -> dict:
    logger.info("Text agent: reading narrative sections")
    client = OpenAI()
    prompt = (
        f"You are a financial document analyst specializing in qualitative analysis.\n"
        f"User question: {state['query']}\n\n"
        f"Focus on narrative text: MD&A, footnotes, risk factors, "
        f"forward-looking statements, and business commentary. "
        f"If the answer is not in these pages, say so clearly."
    )
    try:
        with Timer() as t:
            output = _call_openai(
                client,
                model="gpt-4o",
                messages=[{"role": "user",
                           "content": _build_image_messages(state["retrieved_pages"], prompt)}],
                max_tokens=1000
            )
        logger.info(f"Text agent done in {t.elapsed}s")
        agent_outputs = dict(state.get("agent_outputs") or {})
        agent_outputs["text"] = output
        return {"agent_outputs": agent_outputs}

    except Exception as e:
        logger.error(f"Text agent failed: {e}")
        agent_outputs = dict(state.get("agent_outputs") or {})
        agent_outputs["text"] = f"[text_agent error: {type(e).__name__}]"
        return {"agent_outputs": agent_outputs}


# ── Node 3c: Visual Agent ─────────────────────────────────────────────────────

def visual_agent(state: QueryState) -> dict:
    logger.info("Visual agent: analyzing charts and graphs")
    client = OpenAI()
    prompt = (
        f"You are a financial chart and visualization analyst.\n"
        f"User question: {state['query']}\n\n"
        f"Focus on charts, bar graphs, line graphs, pie charts, and visual data. "
        f"Read percentage figures and values DIRECTLY from the visual elements. "
        f"Do not compute or derive numbers - only report what is explicitly shown. "
        f"If no relevant charts are present, say so clearly. Do not guess or infer."
    )
    try:
        with Timer() as t:
            output = _call_openai(
                client,
                model="gpt-4o",
                messages=[{"role": "user",
                           "content": _build_image_messages(state["retrieved_pages"], prompt)}],
                max_tokens=1000
            )
        logger.info(f"Visual agent done in {t.elapsed}s")
        agent_outputs = dict(state.get("agent_outputs") or {})
        agent_outputs["visual"] = output
        return {"agent_outputs": agent_outputs}

    except Exception as e:
        logger.error(f"Visual agent failed: {e}")
        agent_outputs = dict(state.get("agent_outputs") or {})
        agent_outputs["visual"] = f"[visual_agent error: {type(e).__name__}]"
        return {"agent_outputs": agent_outputs}


# ── Node 4: Synthesize ────────────────────────────────────────────────────────

def synthesize(state: QueryState) -> dict:
    logger.info("Synthesizer: writing final answer")
    client = OpenAI()

    agent_outputs = state.get("agent_outputs") or {}
    all_errors = all(
        str(v).startswith("[") and "error" in str(v)
        for k, v in agent_outputs.items()
        if k != "tools_called"
    )
    if all_errors:
        logger.error("All agents returned errors")
        return {"final_answer": "Unable to answer: all agents encountered errors. Please try again."}

    findings = "\n\n".join([
        f"=== {name.upper()} AGENT ===\n{output}"
        for name, output in agent_outputs.items()
        if name != "tools_called" and not str(output).startswith("[")
    ])

    try:
        with Timer() as t:
            answer = _call_openai(
                client,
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
        logger.info(f"Synthesizer done in {t.elapsed}s")
        return {"final_answer": answer}

    except Exception as e:
        logger.error(f"Synthesizer failed: {e}")
        return {"final_answer": f"Synthesis failed: {type(e).__name__}. Please try again."}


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
    logger.info(f"Built {len(citations)} citations")
    return {"citations": citations}