"""
query/graph.py

Assembles the LangGraph StateGraph from individual nodes.

Flow:
  retrieve → classify → [table_agent | text_agent | visual_agent]
                                        ↓
                                   synthesize → build_citations → END
"""

from langgraph.graph import StateGraph, END

from query.state import QueryState
from query.nodes import (
    retrieve_pages,
    classify_query,
    table_agent,
    text_agent,
    visual_agent,
    synthesize,
    build_citations,
)


def _route_to_agent(state: QueryState) -> str:
    """
    Conditional edge function: decides which agent node to run next
    based on the query type set by the classify node.
    Must return a key that matches the conditional_edges mapping below.
    """
    return state["query_type"]


def build_graph():
    """Build and compile the LangGraph query pipeline."""

    graph = StateGraph(QueryState)

    # ── Register nodes ────────────────────────────────────────────────────────
    graph.add_node("retrieve",       retrieve_pages)
    graph.add_node("classify",       classify_query)
    graph.add_node("table_agent",    table_agent)
    graph.add_node("text_agent",     text_agent)
    graph.add_node("visual_agent",   visual_agent)
    graph.add_node("synthesize",     synthesize)
    graph.add_node("build_citations", build_citations)

    # ── Define edges ──────────────────────────────────────────────────────────
    graph.set_entry_point("retrieve")

    graph.add_edge("retrieve", "classify")

    # Conditional: classify → one of three agents based on query_type
    graph.add_conditional_edges(
        "classify",
        _route_to_agent,
        {
            "table":  "table_agent",
            "text":   "text_agent",
            "visual": "visual_agent",
        }
    )

    # All three agents converge at synthesize
    graph.add_edge("table_agent",  "synthesize")
    graph.add_edge("text_agent",   "synthesize")
    graph.add_edge("visual_agent", "synthesize")

    graph.add_edge("synthesize",      "build_citations")
    graph.add_edge("build_citations", END)

    return graph.compile()
